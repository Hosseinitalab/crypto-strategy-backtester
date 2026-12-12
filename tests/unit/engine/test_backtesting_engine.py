from datetime import datetime, timezone
from unittest.mock import Mock
import pytest
from backtester.core.exceptions import InvalidStateError
from backtester.engine.engine import BacktestingEngine
from backtester.engine.config import BacktestConfig
from backtester.execution.simulator import ExecutionSimulator
from backtester.indicators.engine import IndicatorEngine
from backtester.portfolio.base import BasePositionSizer
from backtester.portfolio.portfolio import Portfolio
from backtester.risk.base import BaseStopLossProvider
from backtester.strategies.base import BaseStrategy
from backtester.core.signals import PositionSide, Signal, SignalType
from backtester.execution.models import Order, OrderSide, OrderType
from datetime import timedelta
from backtester.core.exceptions import DataSequenceError
from backtester.data.models import Bar, MarketDataInfo
from backtester.execution.models import OrderStatus
from backtester.portfolio.models import EquityPoint
from backtester.portfolio.position import Position
from backtester.portfolio.sizing import RiskBasedPositionSizer
from backtester.portfolio.account_margin_engine import AccountMarginEngine
from backtester.portfolio.withdrawal_policy_factory import WithdrawalPolicyFactory
from backtester.engine.models import (
    LiquidationStatus,
    OrderAction,
    PendingOrder,
)
from backtester.portfolio.models import (
    ExitReason,
    MarginMode,
    TradeCloseContext,
)


@pytest.fixture
def config():
    return BacktestConfig(group_id="BTCUSDT_1h")


@pytest.fixture
def dependencies(config):
    strategy = Mock(spec=BaseStrategy)
    strategy.name = "MockStrategy"
    strategy.parameters = {}

    indicator_engine = Mock(spec=IndicatorEngine)
    indicator_engine.configurations = {}

    return {
        "strategy": strategy,
        "indicator_engine": indicator_engine,
        "execution_simulator": ExecutionSimulator(
            commission_rate=config.commission_rate,
            slippage_rate=config.slippage_rate,
        ),
        "portfolio": Portfolio(config.initial_balance),
        "position_sizer": Mock(spec=BasePositionSizer),
        "stop_loss_provider": Mock(spec=BaseStopLossProvider),
        "config": config,
        "market_data": MarketDataInfo(
            symbol="BTCUSDT",
            exchange="Binance",
            timeframe="1h",
        ),
    }


class TestBacktestingEngineInitialization:

    def test_initialization_with_valid_dependencies(self, dependencies):
        engine = BacktestingEngine(**dependencies)

        assert engine._strategy is dependencies["strategy"]
        assert engine._indicator_engine is dependencies["indicator_engine"]
        assert engine._execution_simulator is dependencies["execution_simulator"]
        assert engine._portfolio is dependencies["portfolio"]
        assert engine._position_sizer is dependencies["position_sizer"]
        assert engine._stop_loss_provider is dependencies["stop_loss_provider"]
        assert engine._config is dependencies["config"]
        assert engine._has_run is False
        assert engine._market_data is dependencies["market_data"]

    def test_cross_margin_mode_requires_cross_portfolio_services(
        self, dependencies
    ):
        dependencies["config"] = BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=MarginMode.CROSS,
        )

        with pytest.raises(
            InvalidStateError,
            match="Cross Margin mode requires Cross Margin Portfolio services",
        ):
            BacktestingEngine(**dependencies)

    def test_validate_initial_cross_margin_portfolio(self, dependencies):
        config = BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=MarginMode.CROSS,
            initial_cross_margin_allocation=3_000.0,
        )

        dependencies["config"] = config

        dependencies["execution_simulator"] = ExecutionSimulator(
            commission_rate=config.commission_rate,
            slippage_rate=config.slippage_rate,
        )

        dependencies["portfolio"] = Portfolio(
            initial_balance=config.initial_balance,
            initial_cross_margin_allocation=(
                config.initial_cross_margin_allocation
            ),
            account_margin_engine=AccountMarginEngine(
                maintenance_margin_rate=config.maintenance_margin_rate,
                liquidation_fee_rate=config.liquidation_fee_rate,
            ),
            withdrawal_policy=WithdrawalPolicyFactory.create(
                config.withdrawal_policy
            ),
            withdrawal_safety_buffer_mode=(
                config.withdrawal_safety_buffer_mode
            ),
            withdrawal_safety_buffer_value=(
                config.withdrawal_safety_buffer_value
            ),
        )

        engine = object.__new__(BacktestingEngine)
        engine._portfolio = dependencies["portfolio"]
        engine._config = dependencies["config"]

        engine._validate_initial_portfolio()

        assert engine._portfolio.balance == 10_000.0
        assert engine._portfolio.collateral_pool.balance == 3_000.0
        assert engine._portfolio.unallocated_balance == 7_000.0

    @pytest.mark.parametrize(
        "dependency",
        [
            "strategy",
            "indicator_engine",
            "execution_simulator",
            "portfolio",
            "position_sizer",
            "stop_loss_provider",
            "config",
            "market_data"
        ],
    )
    def test_invalid_dependency_type_raises_type_error(
        self, dependencies, dependency
    ):
        dependencies[dependency] = object()

        with pytest.raises(TypeError, match=dependency):
            BacktestingEngine(**dependencies)

    def test_mismatched_commission_rate_raises_value_error(
        self, dependencies
    ):
        dependencies["execution_simulator"] = ExecutionSimulator(
            commission_rate=0.002,
            slippage_rate=dependencies["config"].slippage_rate,
        )

        with pytest.raises(ValueError, match="commission_rate"):
            BacktestingEngine(**dependencies)

    def test_mismatched_slippage_rate_raises_value_error(
        self, dependencies
    ):
        dependencies["execution_simulator"] = ExecutionSimulator(
            commission_rate=dependencies["config"].commission_rate,
            slippage_rate=0.002,
        )

        with pytest.raises(ValueError, match="slippage_rate"):
            BacktestingEngine(**dependencies)

    def test_mismatched_initial_balance_raises_value_error(
        self, dependencies
    ):
        dependencies["portfolio"] = Portfolio(5000)

        with pytest.raises(ValueError, match="initial_balance"):
            BacktestingEngine(**dependencies)

    def test_portfolio_with_existing_equity_curve_raises_invalid_state(
        self, dependencies
    ):
        portfolio = dependencies["portfolio"]

        portfolio.record_equity(
            timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
            current_price=100,
        )

        with pytest.raises(InvalidStateError, match="equity curve"):
            BacktestingEngine(**dependencies)

    def test_portfolio_with_open_position_raises_invalid_state(
        self, dependencies
    ):
        simulator = dependencies["execution_simulator"]

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
            stop_loss=90,
        )

        execution_result = simulator.execute(
            Order(OrderSide.BUY, OrderType.MARKET, 1),
            market_price=100,
        )

        dependencies["portfolio"].open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=1,
            entry_timestamp=datetime(
                2025, 1, 1, 1, tzinfo=timezone.utc
            ),
            entry_signal_timestamp=signal.timestamp,
        )

        with pytest.raises(InvalidStateError, match="open position"):
            BacktestingEngine(**dependencies)

    def test_portfolio_with_previous_trade_raises_invalid_state(
        self, dependencies
    ):
        simulator = dependencies["execution_simulator"]
        portfolio = dependencies["portfolio"]

        entry_signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=datetime(2025, 1, 1, tzinfo=timezone.utc),
            stop_loss=90,
        )

        entry_result = simulator.execute(
            Order(OrderSide.BUY, OrderType.MARKET, 1),
            market_price=100,
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_result,
            leverage=1,
            entry_timestamp=datetime(
                2025, 1, 1, 1, tzinfo=timezone.utc
            ),
            entry_signal_timestamp=entry_signal.timestamp,
        )

        exit_result = simulator.execute(
            Order(OrderSide.SELL, OrderType.MARKET, 1),
            market_price=110,
        )

        portfolio.close_position(
            execution_result=exit_result,
            exit_timestamp=datetime(
                2025, 1, 1, 2, tzinfo=timezone.utc
            ),
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=datetime(
                    2025, 1, 1, 1, 30, tzinfo=timezone.utc
                ),
                mae=0.0,
                mfe=0.0,
            ),
        )

        with pytest.raises(InvalidStateError, match="previous trades"):
            BacktestingEngine(**dependencies)

    def test_portfolio_with_changed_balance_raises_invalid_state(
        self, dependencies
    ):
        portfolio = dependencies["portfolio"]

        # Change the balance without leaving an open position.
        portfolio._balance -= 10.0

        with pytest.raises(
            InvalidStateError,
            match="Portfolio balance is not in its initial state",
        ):
            BacktestingEngine(
                strategy=dependencies["strategy"],
                indicator_engine=dependencies["indicator_engine"],
                execution_simulator=dependencies["execution_simulator"],
                portfolio=portfolio,
                position_sizer=dependencies["position_sizer"],
                stop_loss_provider=dependencies["stop_loss_provider"],
                config=dependencies["config"],
                market_data=dependencies["market_data"],
            )

    @pytest.mark.parametrize(
        ("attribute", "value", "error_message"),
        [
            (
                "_equity",
                9_990.0,
                "Portfolio equity is not in its initial state",
            ),
            (
                "_free_margin",
                9_990.0,
                "Portfolio free margin is not in its initial state",
            ),
            (
                "_used_margin",
                10.0,
                "Portfolio used margin must be zero",
            ),
            (
                "_unrealized_pnl",
                10.0,
                "Portfolio unrealized PnL must be zero",
            ),
        ],
    )
    def test_portfolio_with_invalid_initial_metrics_raises_invalid_state(
        self,
        dependencies,
        attribute,
        value,
        error_message,
    ):
        portfolio = dependencies["portfolio"]
        setattr(portfolio, attribute, value)

        with pytest.raises(InvalidStateError, match=error_message):
            BacktestingEngine(**dependencies)

    def test_cross_config_with_isolated_portfolio_raises_invalid_state(
        self, dependencies
    ):
        dependencies["config"] = BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=MarginMode.CROSS,
        )

        engine = object.__new__(BacktestingEngine)
        engine._portfolio = dependencies["portfolio"]
        engine._config = dependencies["config"]

        with pytest.raises(
            InvalidStateError,
            match="Cross Margin mode requires Cross Margin Portfolio services",
        ):
            engine._validate_initial_portfolio()

    def test_isolated_config_with_cross_portfolio_raises_invalid_state(
        self, dependencies
    ):
        config = dependencies["config"]

        dependencies["portfolio"] = Portfolio(
            initial_balance=config.initial_balance,
            initial_cross_margin_allocation=3_000.0,
            account_margin_engine=AccountMarginEngine(
                maintenance_margin_rate=config.maintenance_margin_rate,
                liquidation_fee_rate=config.liquidation_fee_rate,
            ),
            withdrawal_policy=WithdrawalPolicyFactory.create(
                config.withdrawal_policy
            ),
            withdrawal_safety_buffer_mode=(
                config.withdrawal_safety_buffer_mode
            ),
            withdrawal_safety_buffer_value=(
                config.withdrawal_safety_buffer_value
            ),
        )

        engine = object.__new__(BacktestingEngine)
        engine._portfolio = dependencies["portfolio"]
        engine._config = config

        with pytest.raises(
            InvalidStateError,
            match="Isolated Margin mode cannot use Cross Margin Portfolio services",
        ):
            engine._validate_initial_portfolio()

    def test_cross_margin_pool_with_changed_balance_raises_invalid_state(
        self, dependencies
    ):
        config = BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=MarginMode.CROSS,
            initial_cross_margin_allocation=3_000.0,
        )

        dependencies["config"] = config
        dependencies["portfolio"] = Portfolio(
            initial_balance=config.initial_balance,
            initial_cross_margin_allocation=(
                config.initial_cross_margin_allocation
            ),
            account_margin_engine=AccountMarginEngine(
                maintenance_margin_rate=config.maintenance_margin_rate,
                liquidation_fee_rate=config.liquidation_fee_rate,
            ),
            withdrawal_policy=WithdrawalPolicyFactory.create(
                config.withdrawal_policy
            ),
            withdrawal_safety_buffer_mode=(
                config.withdrawal_safety_buffer_mode
            ),
            withdrawal_safety_buffer_value=(
                config.withdrawal_safety_buffer_value
            ),
        )

        dependencies["portfolio"].collateral_pool._balance -= 10.0

        engine = object.__new__(BacktestingEngine)
        engine._portfolio = dependencies["portfolio"]
        engine._config = config

        with pytest.raises(
            InvalidStateError,
            match="Cross Margin account balance is not in its initial state",
        ):
            engine._validate_initial_portfolio()

    @pytest.mark.parametrize(
        ("snapshot_changes", "error_message"),
        [
            (
                {"equity": 2_990.0},
                "Cross Margin account equity is not in its initial state",
            ),
            (
                {"free_margin": 2_990.0},
                "Cross Margin account free margin is not in its initial state",
            ),
            (
                {"unrealized_pnl": 10.0},
                "Cross Margin account metrics are not in their initial state",
            ),
        ],
    )
    def test_cross_margin_with_invalid_initial_snapshot_raises_invalid_state(
        self,
        dependencies,
        monkeypatch,
        snapshot_changes,
        error_message,
    ):
        config = BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=MarginMode.CROSS,
            initial_cross_margin_allocation=3_000.0,
        )

        portfolio = Portfolio(
            initial_balance=config.initial_balance,
            initial_cross_margin_allocation=(
                config.initial_cross_margin_allocation
            ),
            account_margin_engine=AccountMarginEngine(
                maintenance_margin_rate=config.maintenance_margin_rate,
                liquidation_fee_rate=config.liquidation_fee_rate,
            ),
            withdrawal_policy=WithdrawalPolicyFactory.create(
                config.withdrawal_policy
            ),
            withdrawal_safety_buffer_mode=(
                config.withdrawal_safety_buffer_mode
            ),
            withdrawal_safety_buffer_value=(
                config.withdrawal_safety_buffer_value
            ),
        )

        snapshot = Mock(
            equity=3_000.0,
            free_margin=3_000.0,
            unrealized_pnl=0.0,
            used_margin=0.0,
            maintenance_margin=0.0,
            liquidation_fee_reserve=0.0,
            liquidation_price=None,
            market_price=None,
        )

        for attribute, value in snapshot_changes.items():
            setattr(snapshot, attribute, value)

        monkeypatch.setattr(
            portfolio.account_margin_engine,
            "calculate_snapshot",
            Mock(return_value=snapshot),
        )

        engine = object.__new__(BacktestingEngine)
        engine._portfolio = portfolio
        engine._config = config

        with pytest.raises(InvalidStateError, match=error_message):
            engine._validate_initial_portfolio()


class TestBacktestingEngineBarValidation:

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.fixture
    def bars(self):
        start = datetime(2025, 1, 1, tzinfo=timezone.utc)

        return [
            Bar(
                timestamp=start,
                open=100,
                high=105,
                low=95,
                close=102,
                volume=10,
            ),
            Bar(
                timestamp=start + timedelta(hours=1),
                open=102,
                high=108,
                low=100,
                close=106,
                volume=12,
            ),
            Bar(
                timestamp=start + timedelta(hours=2),
                open=106,
                high=110,
                low=103,
                close=108,
                volume=15,
            ),
        ]

    def test_valid_bars_pass_validation(self, engine, bars):
        validated_bars = list(engine._iter_validated_bars(bars))

        assert validated_bars == bars

    def test_empty_bars_raise_value_error(self, engine):
        with pytest.raises(ValueError, match="cannot be empty"):
            list(engine._iter_validated_bars([]))

    def test_non_iterable_raises_type_error(self, engine):
        with pytest.raises(TypeError, match="iterable"):
            list(engine._iter_validated_bars(123))

    def test_invalid_bar_type_raises_type_error(self, engine):
        with pytest.raises(TypeError, match="Bar"):
            list(engine._iter_validated_bars([object()]))

    def test_duplicate_timestamps_raise_data_sequence_error(
        self, engine, bars
    ):
        invalid_bars = [bars[0], bars[0]]

        with pytest.raises(DataSequenceError, match="strictly increasing"):
            list(engine._iter_validated_bars(invalid_bars))

    def test_out_of_order_bars_raise_data_sequence_error(
        self, engine, bars
    ):
        invalid_bars = [bars[1], bars[0]]

        with pytest.raises(DataSequenceError, match="strictly increasing"):
            list(engine._iter_validated_bars(invalid_bars))

    def test_missing_bar_raises_data_sequence_error(
        self, engine, bars
    ):
        invalid_bars = [bars[0], bars[2]]

        with pytest.raises(DataSequenceError, match="without gaps"):
            list(engine._iter_validated_bars(invalid_bars))

    def test_generator_input_is_supported(self, engine, bars):
        generator = (bar for bar in bars)

        validated_bars = list(engine._iter_validated_bars(generator))

        assert validated_bars == bars

    def test_generator_is_processed_lazily(self, engine, bars):
        processed = []

        def bar_generator():
            for bar in bars:
                processed.append(bar)
                yield bar

        validated_bars = engine._iter_validated_bars(bar_generator())

        assert processed == []

        first_bar = next(validated_bars)

        assert first_bar == bars[0]
        assert processed == [bars[0]]


class TestBacktestingEngineOpenOrder:

    @pytest.fixture
    def engine(self, dependencies):
        engine = BacktestingEngine(**dependencies)

        engine._position_sizer.calculate_quantity.return_value = 1.0

        return engine

    @pytest.fixture
    def cross_engine(self, engine):
        config = BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=MarginMode.CROSS,
            initial_cross_margin_allocation=3_000.0,
        )

        portfolio = Portfolio(
            initial_balance=config.initial_balance,
            initial_cross_margin_allocation=(
                config.initial_cross_margin_allocation
            ),
            account_margin_engine=AccountMarginEngine(
                maintenance_margin_rate=config.maintenance_margin_rate,
                liquidation_fee_rate=config.liquidation_fee_rate,
            ),
            withdrawal_policy=WithdrawalPolicyFactory.create(
                config.withdrawal_policy
            ),
            withdrawal_safety_buffer_mode=(
                config.withdrawal_safety_buffer_mode
            ),
            withdrawal_safety_buffer_value=(
                config.withdrawal_safety_buffer_value
            ),
        )

        engine._config = config
        engine._portfolio = portfolio

        return engine

    @pytest.fixture
    def timestamp(self):
        return datetime(2025, 1, 1, 1, tzinfo=timezone.utc)

    @pytest.fixture
    def long_signal(self, timestamp):
        return Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=95,
            take_profit=110,
        )

    @pytest.fixture
    def short_signal(self, timestamp):
        return Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.SHORT,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=105,
            take_profit=90,
        )

    def test_open_long_position(self, engine, long_signal, timestamp):
        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        result = engine._execute_open_order(
            pending_order=pending_order,
            market_price=100,
            timestamp=timestamp,
        )

        position = engine._portfolio.position

        assert result.status == OrderStatus.FILLED
        assert result.order.side == OrderSide.BUY
        assert position is not None
        assert position.side == PositionSide.LONG
        assert position.entry_price == result.executed_price
        assert position.stop_loss == 95
        assert position.take_profit == 110

    def test_open_short_position(self, engine, short_signal, timestamp):
        pending_order = PendingOrder(
            signal=short_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        result = engine._execute_open_order(
            pending_order=pending_order,
            market_price=100,
            timestamp=timestamp,
        )

        position = engine._portfolio.position

        assert result.status == OrderStatus.FILLED
        assert result.order.side == OrderSide.SELL
        assert position is not None
        assert position.side == PositionSide.SHORT
        assert position.entry_price == result.executed_price
        assert position.stop_loss == 105
        assert position.take_profit == 90

    def test_rejected_open_order_does_not_open_position(
        self,
        engine,
        long_signal,
        timestamp,
        monkeypatch,
    ):
        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        rejected_result = Mock(status=OrderStatus.REJECTED)

        execute = Mock(return_value=rejected_result)
        monkeypatch.setattr(
            engine._execution_simulator,
            "execute",
            execute,
        )

        result = engine._execute_open_order(
            pending_order=pending_order,
            market_price=100,
            timestamp=timestamp,
        )

        assert result is rejected_result
        assert engine._portfolio.position is None
        assert engine._portfolio.trades == ()
        assert engine._rejected_orders == [rejected_result]

        execute.assert_called_once()

    def test_open_order_requires_open_action(
        self, engine, long_signal, timestamp
    ):
        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.CLOSE,
        )

        with pytest.raises(ValueError, match="must be OPEN"):
            engine._execute_open_order(
                pending_order, 100, timestamp
            )

    def test_open_order_rejects_non_entry_signal(
        self, engine, timestamp
    ):
        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        with pytest.raises(ValueError, match="ENTRY signal"):
            engine._execute_open_order(
                pending_order, 100, timestamp
            )

    def test_open_order_rejects_existing_position(
        self, engine, long_signal, timestamp
    ):
        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._portfolio._position = Mock()

        with pytest.raises(InvalidStateError, match="another position"):
            engine._execute_open_order(
                pending_order, 100, timestamp
            )

    def test_execution_timestamp_must_match_created_at(
        self, engine, long_signal, timestamp
    ):
        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        wrong_timestamp = timestamp + timedelta(hours=1)

        with pytest.raises(InvalidStateError, match="timestamp"):
            engine._execute_open_order(
                pending_order, 100, wrong_timestamp
            )

    def test_calculates_stop_loss_when_signal_has_none(
        self, engine, timestamp
    ):
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
            take_profit=110,
        )

        engine._stop_loss_provider.calculate.return_value = 95.0

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100,
            timestamp=timestamp,
        )

        position = engine._portfolio.position

        assert position is not None
        assert position.stop_loss == 95.0

        engine._stop_loss_provider.calculate.assert_called_once_with(
            side=PositionSide.LONG,
            reference_entry_price=100.1,
            indicators=engine._indicator_engine.get_all(),
        )

    def test_position_sizer_receives_correct_arguments(
        self, engine, long_signal, timestamp
    ):
        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100,
            timestamp=timestamp,
        )

        engine._position_sizer.calculate_quantity.assert_called_once_with(
            equity=10_000.0,
            risk_percentage=0.01,
            entry_price=100.1,
            stop_loss=95,
            commission_rate=0.001,
        )

    def test_cross_position_sizer_uses_cross_account_equity(
        self, cross_engine, long_signal, timestamp
    ):
        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        cross_engine._execute_open_order(
            pending_order=pending_order,
            market_price=100,
            timestamp=timestamp,
        )

        cross_engine._position_sizer.calculate_quantity.assert_called_once_with(
            equity=3_000.0,
            risk_percentage=cross_engine._config.risk_percentage,
            entry_price=100.1,
            stop_loss=95,
            commission_rate=cross_engine._config.commission_rate,
        )

    def test_cross_max_quantity_uses_free_margin(
        self, cross_engine, long_signal, timestamp
    ):
        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        # Preserve the real snapshot calculation for position opening.
        original_calculate_snapshot = (
            cross_engine._portfolio.account_margin_engine.calculate_snapshot
        )

        # Simulate an account with different equity and free margin.
        cross_engine._portfolio.account_margin_engine.calculate_snapshot = Mock(
            side_effect=lambda **kwargs: (
                Mock(equity=3_000.0, free_margin=1_500.0)
                if kwargs["position"] is None
                else original_calculate_snapshot(**kwargs)
            )
        )

        # Ensure risk-based quantity does not become the limiting factor.
        cross_engine._position_sizer.calculate_quantity.return_value = 1_000_000.0

        cross_engine._execute_open_order(
            pending_order=pending_order,
            market_price=100,
            timestamp=timestamp,
        )

        estimated_entry_price = 100.1
        leverage = cross_engine._config.long_leverage
        commission_rate = cross_engine._config.commission_rate
        margin_safety_factor = 0.99

        cost_per_unit = (
            estimated_entry_price / leverage
            + estimated_entry_price * commission_rate
        )

        expected_quantity = (
            1_500.0 * margin_safety_factor
        ) / cost_per_unit

        assert cross_engine._portfolio.position is not None
        assert cross_engine._portfolio.position.quantity == pytest.approx(
            expected_quantity
        )

    def test_cross_position_sizing_uses_pool_equity_not_total_balance(
        self, dependencies, long_signal, timestamp
    ):
        def execute_open_order(total_balance, pool_allocation):
            config = BacktestConfig(
                group_id="BTCUSDT_1h",
                margin_mode=MarginMode.CROSS,
                initial_balance=total_balance,
                initial_cross_margin_allocation=pool_allocation,
            )

            portfolio = Portfolio(
                initial_balance=config.initial_balance,
                initial_cross_margin_allocation=(
                    config.initial_cross_margin_allocation
                ),
                account_margin_engine=AccountMarginEngine(
                    maintenance_margin_rate=config.maintenance_margin_rate,
                    liquidation_fee_rate=config.liquidation_fee_rate,
                ),
                withdrawal_policy=WithdrawalPolicyFactory.create(
                    config.withdrawal_policy
                ),
                withdrawal_safety_buffer_mode=(
                    config.withdrawal_safety_buffer_mode
                ),
                withdrawal_safety_buffer_value=(
                    config.withdrawal_safety_buffer_value
                ),
            )

            engine_dependencies = dependencies.copy()
            engine_dependencies.update({
                "config": config,
                "portfolio": portfolio,
                "position_sizer": RiskBasedPositionSizer(),
            })

            engine = BacktestingEngine(**engine_dependencies)

            pending_order = PendingOrder(
                signal=long_signal,
                created_at=timestamp,
                action=OrderAction.OPEN,
            )

            engine._execute_open_order(
                pending_order=pending_order,
                market_price=100,
                timestamp=timestamp,
            )

            return engine._portfolio.position.quantity

        baseline_quantity = execute_open_order(
            total_balance=10_000.0,
            pool_allocation=3_000.0,
        )

        increased_unallocated_quantity = execute_open_order(
            total_balance=11_000.0,
            pool_allocation=3_000.0,
        )

        increased_pool_quantity = execute_open_order(
            total_balance=10_000.0,
            pool_allocation=4_000.0,
        )

        assert increased_unallocated_quantity == pytest.approx(
            baseline_quantity
        )

        assert increased_pool_quantity > baseline_quantity

    @pytest.mark.parametrize("invalid_quantity", [0, -1, float("nan"), float("inf")])
    def test_invalid_position_quantity_does_not_open_position(
        self, engine, long_signal, timestamp, invalid_quantity
    ):
        engine._position_sizer.calculate_quantity.return_value = (
            invalid_quantity
        )

        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        with pytest.raises((TypeError, ValueError)):
            engine._execute_open_order(
                pending_order=pending_order,
                market_price=100,
                timestamp=timestamp,
            )

        assert engine._portfolio.position is None
        assert engine._portfolio.trades == ()

    def test_boolean_quantity_is_rejected(
        self, engine, long_signal, timestamp
    ):
        engine._position_sizer.calculate_quantity.return_value = True

        pending_order = PendingOrder(
            signal=long_signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        with pytest.raises(TypeError, match="numeric"):
            engine._execute_open_order(
                pending_order=pending_order,
                market_price=100,
                timestamp=timestamp,
            )

        assert engine._portfolio.position is None

    def test_open_order_rejects_invalid_pending_order_type(
        self, engine, timestamp
    ):
        with pytest.raises(
            TypeError,
            match="pending_order must be a PendingOrder",
        ):
            engine._execute_open_order(
                pending_order=object(),
                market_price=100,
                timestamp=timestamp,
            )


class TestBacktestingEngineCloseOrder:

    @pytest.fixture
    def engine(self, dependencies):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 1.0
        return engine

    @pytest.fixture
    def timestamp(self):
        return datetime(2025, 1, 1, 1, tzinfo=timezone.utc)

    def create_close_context(self, signal):
        return TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=signal.timestamp,
            mae=0.0,
            mfe=0.0,
        )

    def test_close_order_rejects_invalid_pending_order_type(
        self, engine, timestamp
    ):
        with pytest.raises(
            TypeError,
            match="pending_order must be a PendingOrder",
        ):
            engine._execute_close_order(
                pending_order=object(),
                market_price=110,
                timestamp=timestamp,
                context=object(),
            )

    def test_close_order_rejects_mismatched_timestamp(
        self, engine, timestamp
    ):
        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=timestamp,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.CLOSE,
        )

        with pytest.raises(
            InvalidStateError,
            match="Order execution timestamp must match created_at",
        ):
            engine._execute_close_order(
                pending_order=pending_order,
                market_price=110,
                timestamp=timestamp + timedelta(hours=1),
                context=self.create_close_context(signal),
            )

    def test_close_order_rejects_invalid_context(
        self, engine, timestamp
    ):
        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=timestamp,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.CLOSE,
        )

        with pytest.raises(
            TypeError,
            match="context must be a TradeCloseContext",
        ):
            engine._execute_close_order(
                pending_order=pending_order,
                market_price=110,
                timestamp=timestamp,
                context=object(),
            )

    def open_position(self, engine, side, timestamp):
        if side == PositionSide.LONG:
            stop_loss = 95
            take_profit = 110
        else:
            stop_loss = 105
            take_profit = 90

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=side,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=stop_loss,
            take_profit=take_profit,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100,
            timestamp=timestamp,
        )

    def test_close_long_position(self, engine, timestamp):
        self.open_position(engine, PositionSide.LONG, timestamp)

        exit_timestamp = timestamp + timedelta(hours=1)

        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=exit_timestamp - timedelta(hours=1),
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=exit_timestamp,
            action=OrderAction.CLOSE,
        )

        trade = engine._execute_close_order(
            pending_order=pending_order,
            market_price=110,
            timestamp=exit_timestamp,
            context=self.create_close_context(signal),
        )

        assert trade.side == PositionSide.LONG
        assert trade.exit_price == pytest.approx(109.89)
        assert engine._portfolio.position is None
        assert len(engine._portfolio.trades) == 1

    def test_close_short_position(self, engine, timestamp):
        self.open_position(engine, PositionSide.SHORT, timestamp)

        exit_timestamp = timestamp + timedelta(hours=1)

        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.SHORT,
            timestamp=exit_timestamp - timedelta(hours=1),
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=exit_timestamp,
            action=OrderAction.CLOSE,
        )

        trade = engine._execute_close_order(
            pending_order=pending_order,
            market_price=90,
            timestamp=exit_timestamp,
            context=self.create_close_context(signal),
        )

        assert trade.side == PositionSide.SHORT
        assert trade.exit_price == pytest.approx(90.09)
        assert engine._portfolio.position is None
        assert len(engine._portfolio.trades) == 1

    def test_rejected_close_order_keeps_position_open(
        self,
        engine,
        timestamp,
        monkeypatch,
    ):

        self.open_position(
            engine,
            PositionSide.LONG,
            timestamp,
        )

        position = engine._portfolio.position

        highest_price = 115.0
        lowest_price = 95.0

        engine._position_highest_price = highest_price
        engine._position_lowest_price = lowest_price

        exit_timestamp = timestamp + timedelta(hours=1)

        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=timestamp,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=exit_timestamp,
            action=OrderAction.CLOSE,
        )

        rejected_result = Mock(status=OrderStatus.REJECTED)

        execute = Mock(return_value=rejected_result)
        monkeypatch.setattr(
            engine._execution_simulator,
            "execute",
            execute,
        )

        close_position = Mock()
        monkeypatch.setattr(
            engine._portfolio,
            "close_position",
            close_position,
        )

        result = engine._execute_close_order(
            pending_order=pending_order,
            market_price=110,
            timestamp=exit_timestamp,
            context=self.create_close_context(signal),
        )

        assert result is None
        assert engine._portfolio.position is position
        assert engine._portfolio.trades == ()
        assert engine._rejected_orders == [rejected_result]

        assert engine._position_highest_price == highest_price
        assert engine._position_lowest_price == lowest_price

        execute.assert_called_once()
        close_position.assert_not_called()

    def test_close_requires_close_action(self, engine, timestamp):
        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=timestamp,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        with pytest.raises(ValueError, match="must be CLOSE"):
            engine._execute_close_order(
                pending_order, 100, timestamp, context=self.create_close_context(signal),

            )

    def test_close_requires_exit_signal(self, engine, timestamp):
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp,
            stop_loss=95,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.CLOSE,
        )

        with pytest.raises(ValueError, match="EXIT signal"):
            engine._execute_close_order(
                pending_order, 100, timestamp, context=self.create_close_context(signal),
            )

    def test_close_requires_existing_position(self, engine, timestamp):
        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=timestamp,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.CLOSE,
        )

        with pytest.raises(InvalidStateError, match="no position"):
            engine._execute_close_order(
                pending_order, 100, timestamp, context=self.create_close_context(signal),
            )

    def test_close_rejects_mismatched_position_side(
        self, engine, timestamp
    ):
        self.open_position(engine, PositionSide.LONG, timestamp)

        exit_timestamp = timestamp + timedelta(hours=1)

        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.SHORT,
            timestamp=exit_timestamp - timedelta(hours=1),
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=exit_timestamp,
            action=OrderAction.CLOSE,
        )

        with pytest.raises(InvalidStateError, match="does not match"):
            engine._execute_close_order(
                pending_order,
                100,
                exit_timestamp,
                context=self.create_close_context(signal),
            )

        assert engine._portfolio.position is not None
        assert engine._portfolio.trades == ()


class TestBacktestingEngineStopConditions:

    @pytest.fixture
    def engine(self, dependencies):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 1.0
        return engine

    @pytest.fixture
    def timestamp(self):
        return datetime(2025, 1, 1, 1, tzinfo=timezone.utc)

    def open_position(self, engine, side, timestamp):
        if side == PositionSide.LONG:
            stop_loss = 95
            take_profit = 110
        else:
            stop_loss = 105
            take_profit = 90

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=side,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=stop_loss,
            take_profit=take_profit,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order,
            100,
            timestamp,
        )

    def make_bar(self, timestamp, open_, high, low, close):
        return Bar(
            timestamp=timestamp,
            open=open_,
            high=high,
            low=low,
            close=close,
            volume=10,
        )

    @pytest.mark.parametrize(
        "open_, high, low, expected",
        [
            (94, 98, 93, (94, ExitReason.STOP_LOSS, True)),
            (111, 113, 109, (111, ExitReason.TAKE_PROFIT, True)),
            (100, 105, 94, (95, ExitReason.STOP_LOSS, False)),
            (100, 111, 98, (110, ExitReason.TAKE_PROFIT, False)),
            (100, 111, 94, (95, ExitReason.STOP_LOSS, False)),
            (111, 113, 94, (95, ExitReason.STOP_LOSS, False)),
            (100, 108, 96, None),
        ],
    )
    def test_long_stop_conditions(
        self, engine, timestamp, open_, high, low, expected
    ):
        self.open_position(engine, PositionSide.LONG, timestamp)

        close = min(max(100, low), high)

        bar = self.make_bar(
            timestamp, open_, high, low, close
        )

        assert engine._check_stop_conditions(bar) == expected

    @pytest.mark.parametrize(
        "open_, high, low, expected",
        [
            (106, 108, 103, (106, ExitReason.STOP_LOSS, True)),
            (89, 92, 87, (89, ExitReason.TAKE_PROFIT, True)),
            (100, 106, 98, (105, ExitReason.STOP_LOSS, False)),
            (100, 102, 89, (90, ExitReason.TAKE_PROFIT, False)),
            (100, 106, 89, (105, ExitReason.STOP_LOSS, False)),
            (89, 106, 87, (105, ExitReason.STOP_LOSS, False)),
            (100, 104, 91, None),
        ],
    )
    def test_short_stop_conditions(
        self, engine, timestamp, open_, high, low, expected
    ):
        self.open_position(engine, PositionSide.SHORT, timestamp)

        close = min(max(100, low), high)

        bar = self.make_bar(
            timestamp, open_, high, low, close
        )

        assert engine._check_stop_conditions(bar) == expected

    def test_no_position_returns_none(self, engine, timestamp):
        bar = self.make_bar(timestamp, 100, 105, 95, 102)

        assert engine._check_stop_conditions(bar) is None

    def test_rejects_invalid_bar_type(self, engine):
        with pytest.raises(
            TypeError,
            match="bar must be a Bar instance",
        ):
            engine._check_stop_conditions(object())

    def test_process_stop_conditions_rejects_invalid_bar_type(
        self, engine
    ):
        with pytest.raises(
            TypeError,
            match="bar must be a Bar instance",
        ):
            engine._process_stop_conditions(object())


class TestBacktestingEngineRun:

    @pytest.fixture
    def timestamp(self):
        return datetime(2025, 1, 1, tzinfo=timezone.utc)

    @pytest.fixture
    def sample_bars(self, timestamp):
        return [
            Bar(
                timestamp=timestamp,
                open=100,
                high=105,
                low=95,
                close=102,
                volume=10,
            ),
            Bar(
                timestamp=timestamp + timedelta(hours=1),
                open=102,
                high=108,
                low=100,
                close=106,
                volume=12,
            ),
        ]

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    def test_run_resets_strategy_and_indicator_engine(
        self, engine, sample_bars
    ):
        engine._strategy.on_bar.return_value = None
        engine._indicator_engine.update.return_value = {}

        engine.run(sample_bars)

        engine._strategy.reset.assert_called_once()
        engine._indicator_engine.reset.assert_called_once()

    def test_run_cannot_be_called_twice(
        self, engine, sample_bars
    ):

        engine._strategy.on_bar.return_value = None
        engine._indicator_engine.update.return_value = {}
        
        engine.run(sample_bars)

        with pytest.raises(
            InvalidStateError,
            match="already been run",
        ):
            engine.run(sample_bars)

    def test_run_raises_interrupted_error_when_cancelled(
        self, engine, sample_bars
    ):
        from threading import Event
        from unittest.mock import Mock

        cancel_event = Event()
        cancel_event.set()

        process_liquidation = Mock()
        engine._process_liquidation = process_liquidation

        with pytest.raises(
            InterruptedError,
            match="Backtest cancelled by user",
        ):
            engine.run(
                sample_bars,
                cancel_event=cancel_event,
            )

        process_liquidation.assert_not_called()

    def test_run_processes_bar_in_correct_order(
        self,
        engine,
        sample_bars,
    ):
        from unittest.mock import Mock, call, patch

        manager = Mock()

        with (
            patch.object(
                engine,
                "_process_liquidation",
                wraps=engine._process_liquidation,
            ) as process_liquidation,
            patch.object(
                engine,
                "_process_pending_order",
                wraps=engine._process_pending_order,
            ) as process_pending_order,
            patch.object(
                engine,
                "_process_stop_conditions",
                wraps=engine._process_stop_conditions,
            ) as process_stop_conditions,
            patch.object(
                engine,
                "_update_indicators",
                wraps=engine._update_indicators,
            ) as update_indicators,
            patch.object(
                engine,
                "_record_equity",
                wraps=engine._record_equity,
            ) as record_equity,
            patch.object(
                engine,
                "_generate_signal",
                wraps=engine._generate_signal,
            ) as generate_signal,
            patch.object(
                engine,
                "_create_pending_order",
                wraps=engine._create_pending_order,
            ) as create_pending_order,
        ):
            manager.attach_mock(process_liquidation, "process_liquidation")
            manager.attach_mock(process_pending_order, "process_pending_order")
            manager.attach_mock(process_stop_conditions, "process_stop_conditions")
            manager.attach_mock(update_indicators, "update_indicators")
            manager.attach_mock(record_equity, "record_equity")
            manager.attach_mock(generate_signal, "generate_signal")
            manager.attach_mock(create_pending_order, "create_pending_order")

            engine._indicator_engine.update.return_value = {}
            engine._strategy.on_bar.return_value = None

            engine.run(sample_bars)

        expected_calls = []

        for bar in sample_bars:
            expected_calls.extend([
                call.process_liquidation(bar),
                call.process_pending_order(
                    pending_order=None,
                    bar=bar,
                ),
                call.process_stop_conditions(bar),
                call.update_indicators(bar),
                call.record_equity(bar),
                call.generate_signal(
                    bar=bar,
                    indicators={},
                ),
                call.create_pending_order(
                    signal=None,
                    bar=bar,
                ),
            ])

        assert manager.mock_calls == expected_calls

    def test_successful_liquidation_skips_pending_order_and_stop_processing(
        self, engine, sample_bars
    ):
        from unittest.mock import Mock, call

        third_bar = Bar(
            timestamp=sample_bars[-1].timestamp + timedelta(hours=1),
            open=106,
            high=110,
            low=104,
            close=108,
            volume=15,
        )

        bars = [*sample_bars, third_bar]

        # First bar: no liquidation.
        # Second bar: successful liquidation.
        # Third bar: no liquidation.
        engine._process_liquidation = Mock(
            side_effect=[
                LiquidationStatus.NOT_TRIGGERED,
                LiquidationStatus.EXECUTED,
                LiquidationStatus.NOT_TRIGGERED,
            ]
        )

        process_pending_order = Mock()
        engine._process_pending_order = process_pending_order

        process_stop_conditions = Mock()
        engine._process_stop_conditions = process_stop_conditions

        pending_order = Mock()

        engine._create_pending_order = Mock(
            side_effect=[pending_order, None, None]
        )

        engine._indicator_engine.update.return_value = {}
        engine._strategy.on_bar.return_value = None

        engine.run(bars)

        # Pending orders are processed on the first and third bars,
        # but skipped on the liquidation bar.
        assert process_pending_order.call_args_list == [
            call(pending_order=None, bar=sample_bars[0]),
            call(pending_order=None, bar=third_bar),
        ]

        # Stop conditions are also skipped on the liquidation bar.
        assert process_stop_conditions.call_args_list == [
            call(sample_bars[0]),
            call(third_bar),
        ]

    def test_rejected_liquidation_skips_pending_order_and_stop_processing(
        self, engine, sample_bars
    ):
        from unittest.mock import Mock, call

        third_bar = Bar(
            timestamp=sample_bars[-1].timestamp + timedelta(hours=1),
            open=106,
            high=110,
            low=104,
            close=108,
            volume=15,
        )

        bars = [*sample_bars, third_bar]

        # First bar: no liquidation.
        # Second bar: liquidation triggered but rejected.
        # Third bar: no liquidation.
        engine._process_liquidation = Mock(
            side_effect=[
                LiquidationStatus.NOT_TRIGGERED,
                LiquidationStatus.REJECTED,
                LiquidationStatus.NOT_TRIGGERED,
            ]
        )

        process_pending_order = Mock()
        engine._process_pending_order = process_pending_order

        process_stop_conditions = Mock()
        engine._process_stop_conditions = process_stop_conditions

        pending_order = Mock()

        engine._create_pending_order = Mock(
            side_effect=[pending_order, None, None]
        )

        engine._indicator_engine.update.return_value = {}
        engine._strategy.on_bar.return_value = None

        engine.run(bars)

        # Pending orders must be skipped on the rejected
        # liquidation bar.
        assert process_pending_order.call_args_list == [
            call(pending_order=None, bar=sample_bars[0]),
            call(pending_order=None, bar=third_bar),
        ]

        # Stop conditions must also be skipped on that bar.
        assert process_stop_conditions.call_args_list == [
            call(sample_bars[0]),
            call(third_bar),
        ]

    def test_rejected_close_order_still_processes_stop_conditions(
        self,
        engine,
        sample_bars,
    ):
        from unittest.mock import Mock, call

        second_bar = sample_bars[1]

        engine._process_liquidation = Mock(
            return_value=LiquidationStatus.NOT_TRIGGERED
        )

        process_pending_order = Mock()
        engine._process_pending_order = process_pending_order

        process_stop_conditions = Mock()
        engine._process_stop_conditions = process_stop_conditions

        pending_order = Mock()

        engine._create_pending_order = Mock(
            side_effect=[pending_order, None]
        )

        # Simulate a rejected close execution.
        engine._execute_close_order = Mock(return_value=None)

        engine._indicator_engine.update.return_value = {}
        engine._strategy.on_bar.return_value = None

        engine.run(sample_bars)

        assert process_pending_order.call_args_list == [
            call(pending_order=None, bar=sample_bars[0]),
            call(pending_order=pending_order, bar=second_bar),
        ]

        assert process_stop_conditions.call_args_list == [
            call(sample_bars[0]),
            call(second_bar),
        ]

        engine._execute_close_order.assert_not_called()

    def test_rejected_liquidation_after_new_entry_skips_stop_processing(
        self,
        engine,
        sample_bars,
    ):
        from unittest.mock import Mock, call

        first_bar, second_bar = sample_bars

        engine._position_sizer.calculate_quantity.return_value = 1.0
        engine._indicator_engine.update.return_value = {}

        entry_signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=first_bar.timestamp,
            price=first_bar.close,
            stop_loss=90,
        )

        engine._strategy.on_bar.side_effect = [
            entry_signal,
            None,
        ]

        engine._process_liquidation = Mock(
            side_effect=[
                LiquidationStatus.NOT_TRIGGERED,
                LiquidationStatus.NOT_TRIGGERED,
                LiquidationStatus.REJECTED,
            ]
        )

        process_stop_conditions = Mock()
        engine._process_stop_conditions = process_stop_conditions

        result = engine.run(sample_bars)

        # The entry order must have opened a real position.
        assert result.final_position is not None
        assert result.final_position.side == PositionSide.LONG

        # Liquidation must be checked again after the new entry.
        assert engine._process_liquidation.call_args_list == [
            call(first_bar),
            call(second_bar),
            call(second_bar),
        ]

        # Stop conditions must be skipped on the bar where
        # the post-entry liquidation attempt was rejected.
        assert process_stop_conditions.call_args_list == [
            call(first_bar),
        ]

    def test_run_returns_correct_backtest_result(
        self,
        engine,
        sample_bars,
    ):
        engine._indicator_engine.update.return_value = {}
        engine._strategy.on_bar.return_value = None

        result = engine.run(sample_bars)

        assert result.initial_balance == engine._portfolio.initial_balance
        assert result.final_balance == engine._portfolio.balance
        assert result.final_equity == engine._portfolio.equity
        assert result.trades == engine._portfolio.trades
        assert result.equity_curve == engine._portfolio.equity_curve
        assert result.unfilled_orders == ()
    
    def test_run_returns_last_pending_order_as_unfilled(
        self,
        engine,
        sample_bars,
    ):
        entry_signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=sample_bars[-1].timestamp,
            price=sample_bars[-1].close,
            stop_loss=sample_bars[-1].close - 5,
        )

        engine._indicator_engine.update.return_value = {}
        engine._strategy.on_bar.side_effect = (
            [None] * (len(sample_bars) - 1) + [entry_signal]
        )
        result = engine.run(sample_bars)

        assert len(result.unfilled_orders) == 1

        pending_order = result.unfilled_orders[0]

        assert pending_order.signal == entry_signal
        assert pending_order.created_at == (entry_signal.timestamp + engine._config.bar_duration)
        assert pending_order.action == OrderAction.OPEN

    def test_run_processes_signal_on_next_bar(
        self,
        engine,
        sample_bars,
        monkeypatch,
    ):
        first_bar, second_bar = sample_bars

        entry_signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=first_bar.timestamp,
            price=first_bar.close,
            stop_loss=first_bar.close - 5,
        )

        engine._indicator_engine.update.return_value = {}

        engine._strategy.on_bar.side_effect = [
            entry_signal,
            None,
        ]

        process_pending_order = Mock(
            wraps=engine._process_pending_order
        )

        monkeypatch.setattr(
            engine,
            "_process_pending_order",
            process_pending_order,
        )

        execute_open_order = Mock()

        monkeypatch.setattr(
            engine,
            "_execute_open_order",
            execute_open_order,
        )

        engine.run(sample_bars)

        assert process_pending_order.call_count == 2

        first_call = process_pending_order.call_args_list[0]
        second_call = process_pending_order.call_args_list[1]

        assert first_call.kwargs["pending_order"] is None
        assert first_call.kwargs["bar"] == first_bar

        pending_order = second_call.kwargs["pending_order"]

        assert isinstance(pending_order, PendingOrder)
        assert pending_order.signal == entry_signal
        assert pending_order.action == OrderAction.OPEN
        assert pending_order.created_at == second_bar.timestamp
        assert second_call.kwargs["bar"] == second_bar

        execute_open_order.assert_called_once_with(
            pending_order=pending_order,
            market_price=second_bar.open,
            timestamp=second_bar.timestamp,
        )

    def test_run_does_not_force_close_open_position(
        self,
        engine,
        sample_bars,
    ):
        first_bar, last_bar = sample_bars

        engine._position_sizer.calculate_quantity.return_value = 1.0
        engine._indicator_engine.update.return_value = {}

        entry_signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=first_bar.timestamp,
            price=first_bar.close,
            stop_loss=90,
        )

        engine._strategy.on_bar.side_effect = [
            entry_signal,
            None,
        ]

        result = engine.run(sample_bars)

        position = engine._portfolio.position

        # The position must remain open.
        assert position is not None
        assert position.side == PositionSide.LONG

        # No completed trade should be recorded.
        assert result.trades == ()

        # The final balance must not include unrealized PnL.
        assert result.final_balance == engine._portfolio.balance

        # Final equity must reflect the last candle's closing price.
        expected_unrealized_pnl = position.calculate_unrealized_pnl(
            last_bar.close
        )

        expected_final_equity = (
            result.final_balance + expected_unrealized_pnl
        )

        assert result.final_equity == pytest.approx(
            expected_final_equity
        )

        # The final equity point must also use the last candle's close.
        assert result.equity_curve[-1].equity == pytest.approx(
            expected_final_equity
        )

    def test_run_keeps_last_pending_order_unfilled(
        self,
        engine,
        sample_bars,
    ):
        first_bar, last_bar = sample_bars

        engine._indicator_engine.update.return_value = {}

        entry_signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=last_bar.timestamp,
            price=last_bar.close,
            stop_loss=90,
        )

        engine._strategy.on_bar.side_effect = [
            None,
            entry_signal,
        ]

        result = engine.run(sample_bars)

        assert len(result.unfilled_orders) == 1

        pending_order = result.unfilled_orders[0]

        assert isinstance(pending_order, PendingOrder)
        assert pending_order.signal == entry_signal
        assert pending_order.action == OrderAction.OPEN
        assert pending_order.created_at == (
            last_bar.timestamp + engine._config.bar_duration
        )

        # No position should have been opened.
        assert engine._portfolio.position is None

        # No trade should have been recorded.
        assert result.trades == ()

    def test_run_rejects_empty_bars(self, engine):
        with pytest.raises(ValueError, match="bars cannot be empty"):
            engine.run([])

        assert engine._portfolio.trades == ()
        assert engine._portfolio.position is None

    def test_run_allows_retry_after_empty_bars(self, engine, sample_bars):
        with pytest.raises(ValueError, match="bars cannot be empty"):
            engine.run([])

        engine._strategy.on_bar.return_value = None

        result = engine.run(sample_bars)

        assert result is not None

    def test_run_allows_retry_after_invalid_first_bar(
        self,
        engine,
        sample_bars,
    ):
        invalid_bars = ["invalid_bar", *sample_bars]

        with pytest.raises(TypeError):
            engine.run(invalid_bars)

        engine._strategy.on_bar.return_value = None

        result = engine.run(sample_bars)

        assert result is not None

    def test_run_rejects_retry_after_mid_run_failure(
        self,
        engine,
        sample_bars,
    ):
        engine._strategy.on_bar.side_effect = [
            None,
            RuntimeError("Strategy failure"),
        ]

        with pytest.raises(RuntimeError, match="Strategy failure"):
            engine.run(sample_bars)

        with pytest.raises(
            InvalidStateError,
            match="already been run",
        ):
            engine.run(sample_bars)


class TestBacktestingEnginePendingOrder:

    @pytest.fixture
    def open_pending_order(self, engine, bar):
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=bar.timestamp,
            stop_loss=95,
        )

        return PendingOrder(
            signal=signal,
            created_at=bar.timestamp + engine._config.bar_duration,
            action=OrderAction.OPEN,
        )

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.fixture
    def timestamp(self):
        return datetime(2025, 1, 1, tzinfo=timezone.utc)

    @pytest.fixture
    def bar(self, timestamp):
        return Bar(
            timestamp=timestamp,
            open=100,
            high=105,
            low=95,
            close=102,
            volume=10,
        )

    def test_rejects_invalid_pending_order_type(
        self, engine, bar
    ):
        with pytest.raises(
            TypeError,
            match="pending_order must be a PendingOrder or None",
        ):
            engine._process_pending_order(
                pending_order=object(),
                bar=bar,
            )

    def test_rejects_invalid_bar_type(
        self, engine, open_pending_order
    ):
        with pytest.raises(
            TypeError,
            match="bar must be a Bar instance",
        ):
            engine._process_pending_order(
                pending_order=open_pending_order,
                bar=object(),
            )

    def test_none_pending_order_does_nothing(
        self, engine, bar, monkeypatch
    ):
        execute = Mock()

        monkeypatch.setattr(
            engine._execution_simulator,
            "execute",
            execute,
        )

        engine._process_pending_order(None, bar)

        execute.assert_not_called()

    def test_open_pending_order(
        self, engine, bar, monkeypatch
    ):

        signal_timestamp = bar.timestamp
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=signal_timestamp,
            stop_loss=95,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=signal_timestamp,
            action=OrderAction.OPEN,
        )

        execute_open = Mock()
        monkeypatch.setattr(
            engine,
            "_execute_open_order",
            execute_open,
        )

        engine._process_pending_order(pending_order, bar)

        execute_open.assert_called_once_with(
            pending_order=pending_order,
            market_price=bar.open,
            timestamp=bar.timestamp,
        )

    def test_close_pending_order(
        self, engine, bar, monkeypatch
    ):
        signal_timestamp = bar.timestamp
        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=signal_timestamp,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=signal_timestamp,
            action=OrderAction.CLOSE,
        )

        engine._portfolio._position = Mock(
            side=PositionSide.LONG,
            entry_price=100.0,
            quantity=1.0,
        )

        execute_close = Mock()
        monkeypatch.setattr(
            engine,
            "_execute_close_order",
            execute_close,
        )

        engine._process_pending_order(pending_order, bar)

        execute_close.assert_called_once_with(
            pending_order=pending_order,
            market_price=bar.open,
            timestamp=bar.timestamp,
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=signal.timestamp,
                mae=max(0.0, 100.0 - bar.open),
                mfe=max(0.0, bar.open - 100.0),
            ),
        )

    def test_open_order_without_existing_position(
        self, engine, bar, open_pending_order, monkeypatch
    ):
        pending_order = open_pending_order

        monkeypatch.setattr(engine._portfolio, "_position", None)

        execute_open = Mock()
        process_reversal = Mock()

        monkeypatch.setattr(engine, "_execute_open_order", execute_open)
        monkeypatch.setattr(engine, "_process_reversal", process_reversal)
        monkeypatch.setattr(engine, "_is_reversal", Mock(return_value=False))

        engine._process_pending_order(pending_order, bar)

        execute_open.assert_called_once_with(
            pending_order=pending_order,
            market_price=bar.open,
            timestamp=bar.timestamp,
        )
        process_reversal.assert_not_called()

    def test_ignores_same_direction_open_order(
        self, engine, bar, open_pending_order, monkeypatch
    ):
        pending_order = open_pending_order

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            Mock(side=PositionSide.LONG),
        )
        monkeypatch.setattr(
            engine,
            "_is_reversal",
            Mock(return_value=False),
        )

        execute_open = Mock()
        process_reversal = Mock()

        monkeypatch.setattr(engine, "_execute_open_order", execute_open)
        monkeypatch.setattr(engine, "_process_reversal", process_reversal)

        engine._process_pending_order(pending_order, bar)

        execute_open.assert_not_called()
        process_reversal.assert_not_called()

    def test_processes_reversal_order(
        self, engine, bar, open_pending_order, monkeypatch
    ):
        pending_order = open_pending_order

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            Mock(side=PositionSide.LONG),
        )
        monkeypatch.setattr(
            engine,
            "_is_reversal",
            Mock(return_value=True),
        )

        process_reversal = Mock()
        execute_open = Mock()

        monkeypatch.setattr(engine, "_process_reversal", process_reversal)
        monkeypatch.setattr(engine, "_execute_open_order", execute_open)

        engine._process_pending_order(pending_order, bar)

        process_reversal.assert_called_once_with(
            pending_order=pending_order,
            bar=bar,
        )
        execute_open.assert_not_called()

    def test_ignores_exit_order_when_no_position_is_open(
        self,
        engine,
        bar,
        monkeypatch,
    ):
        exit_signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=bar.timestamp,
            price=bar.open,
        )

        pending_order = PendingOrder(
            signal=exit_signal,
            created_at=bar.timestamp,
            action=OrderAction.CLOSE,
        )

        execute_close = Mock()
        monkeypatch.setattr(
            engine,
            "_execute_close_order",
            execute_close,
        )

        engine._process_pending_order(
            pending_order=pending_order,
            bar=bar,
        )

        execute_close.assert_not_called()

    def test_ignores_exit_order_when_position_side_mismatches(
        self,
        engine,
        bar,
        monkeypatch,
    ):

        engine._portfolio._position = Mock(side=PositionSide.SHORT)

        exit_signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=bar.timestamp,
            price=bar.open,
        )

        pending_order = PendingOrder(
            signal=exit_signal,
            created_at=bar.timestamp,
            action=OrderAction.CLOSE,
        )

        execute_close = Mock()
        monkeypatch.setattr(
            engine,
            "_execute_close_order",
            execute_close,
        )

        engine._process_pending_order(
            pending_order=pending_order,
            bar=bar,
        )

        execute_close.assert_not_called()

    def test_rejects_unsupported_pending_order_action(
        self, engine, bar, open_pending_order
    ):
        pending_order = open_pending_order

        object.__setattr__(pending_order, "action", object())

        with pytest.raises(
            ValueError,
            match="Unsupported pending order action",
        ):
            engine._process_pending_order(
                pending_order=pending_order,
                bar=bar,
            )


class TestBacktestingEngineStopProcessing:

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.fixture
    def timestamp(self):
        return datetime(2025, 1, 1, tzinfo=timezone.utc)

    @pytest.fixture
    def bar(self, timestamp):
        return Bar(
            timestamp=timestamp,
            open=100,
            high=105,
            low=95,
            close=102,
            volume=10,
        )

    def test_no_position_does_nothing(
        self, engine, bar, monkeypatch
    ):
        check_stops = Mock()
        execute_close = Mock()

        monkeypatch.setattr(
            engine,
            "_check_stop_conditions",
            check_stops,
        )
        monkeypatch.setattr(
            engine,
            "_execute_close_order",
            execute_close,
        )

        engine._process_stop_conditions(bar)

        check_stops.assert_not_called()
        execute_close.assert_not_called()

    def test_no_stop_condition_does_nothing(
        self, engine, bar, monkeypatch
    ):
        position = Mock()
        position.side = PositionSide.LONG

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        execute_close = Mock()
        monkeypatch.setattr(
            engine,
            "_execute_close_order",
            execute_close,
        )

        monkeypatch.setattr(
            engine,
            "_check_stop_conditions",
            Mock(return_value=None),
        )

        engine._process_stop_conditions(bar)

        execute_close.assert_not_called()

    def test_stop_condition_executes_close_order(
        self, engine, bar, timestamp, monkeypatch
    ):
        
        position = Mock(
            side=PositionSide.LONG,
            entry_price=100.0,
            quantity=1.0,
        )

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        monkeypatch.setattr(
            engine,
            "_check_stop_conditions",
            Mock(return_value=(95, ExitReason.STOP_LOSS, False)),
        )

        execute_close = Mock()
        monkeypatch.setattr(
            engine,
            "_execute_close_order",
            execute_close,
        )

        engine._process_stop_conditions(bar)

        execute_close.assert_called_once()

        pending_order = execute_close.call_args.kwargs[
            "pending_order"
        ]

        assert pending_order.action == OrderAction.CLOSE
        assert pending_order.signal.signal_type == SignalType.EXIT
        assert pending_order.signal.side == PositionSide.LONG
        assert pending_order.signal.price == 95
        assert pending_order.created_at == (
            timestamp + engine._config.bar_duration
        )

        assert execute_close.call_args.kwargs["market_price"] == 95
        assert execute_close.call_args.kwargs["timestamp"] == (
            timestamp + engine._config.bar_duration
        )

        context = execute_close.call_args.kwargs["context"]
        assert context.exit_reason == ExitReason.STOP_LOSS
        assert context.exit_signal_timestamp is None
        assert context.mae == pytest.approx(5.0)
        assert context.mfe == pytest.approx(5.0)


class TestBacktestingEngineLiquidationProcessing:

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.fixture
    def cross_engine(self, engine):
        config = BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=MarginMode.CROSS,
            initial_cross_margin_allocation=3_000.0,
        )

        portfolio = Portfolio(
            initial_balance=config.initial_balance,
            initial_cross_margin_allocation=(
                config.initial_cross_margin_allocation
            ),
            account_margin_engine=AccountMarginEngine(
                maintenance_margin_rate=config.maintenance_margin_rate,
                liquidation_fee_rate=config.liquidation_fee_rate,
            ),
            withdrawal_policy=WithdrawalPolicyFactory.create(
                config.withdrawal_policy
            ),
            withdrawal_safety_buffer_mode=(
                config.withdrawal_safety_buffer_mode
            ),
            withdrawal_safety_buffer_value=(
                config.withdrawal_safety_buffer_value
            ),
        )

        engine._config = config
        engine._portfolio = portfolio

        return engine

    @pytest.fixture
    def timestamp(self):
        return datetime(2025, 1, 1, tzinfo=timezone.utc)

    @pytest.fixture
    def bar(self, timestamp):
        return Bar(
            timestamp=timestamp,
            open=100,
            high=105,
            low=95,
            close=102,
            volume=10,
        )

    def test_rejects_invalid_bar_type(self, engine):
        with pytest.raises(
            TypeError,
            match="bar must be a Bar instance",
        ):
            engine._process_liquidation(object())

    def test_no_position_does_nothing(
        self, engine, bar, monkeypatch
    ):
        calculate_liquidation_price = Mock()
        liquidate_position = Mock()

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            None,
        )

        monkeypatch.setattr(
            Position,
            "calculate_liquidation_price",
            calculate_liquidation_price,
        )

        monkeypatch.setattr(
            engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        engine._process_liquidation(bar)

        calculate_liquidation_price.assert_not_called()
        liquidate_position.assert_not_called()

    def test_cross_mode_uses_account_margin_engine(
        self, cross_engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG

        monkeypatch.setattr(
            cross_engine._portfolio,
            "_position",
            position,
        )

        calculate_liquidation_price = Mock(
            side_effect=AssertionError(
                "Isolated liquidation formula must not be used"
            )
        )

        monkeypatch.setattr(
            Position,
            "calculate_liquidation_price",
            calculate_liquidation_price,
        )

        calculate_snapshot = Mock(
            return_value=Mock(liquidation_price=None)
        )

        monkeypatch.setattr(
            cross_engine._portfolio.account_margin_engine,
            "calculate_snapshot",
            calculate_snapshot,
        )

        cross_engine._process_liquidation(bar)

        calculate_snapshot.assert_called_once_with(
            pool_balance=(
                cross_engine._portfolio.collateral_pool.balance
            ),
            position=position,
            market_price=bar.open,
        )

        calculate_liquidation_price.assert_not_called()

    def test_cross_long_intrabar_liquidation_uses_snapshot_price(
        self, cross_engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.entry_price = 100.0
        position.quantity = 1.0

        intrabar = Bar(
            timestamp=bar.timestamp,
            open=100.0,
            high=105.0,
            low=85.0,
            close=95.0,
            volume=10.0,
        )

        monkeypatch.setattr(
            cross_engine._portfolio,
            "_position",
            position,
        )

        cross_engine._position_highest_price = 100.0
        cross_engine._position_lowest_price = 100.0

        snapshot = Mock(liquidation_price=90.0)

        calculate_snapshot = Mock(return_value=snapshot)

        monkeypatch.setattr(
            cross_engine._portfolio.account_margin_engine,
            "calculate_snapshot",
            calculate_snapshot,
        )

        execution_result = Mock(status=OrderStatus.FILLED)

        execute = Mock(return_value=execution_result)

        monkeypatch.setattr(
            cross_engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()

        monkeypatch.setattr(
            cross_engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        result = cross_engine._process_liquidation(intrabar)

        assert result is LiquidationStatus.EXECUTED

        calculate_snapshot.assert_called_once_with(
            pool_balance=(
                cross_engine._portfolio.collateral_pool.balance
            ),
            position=position,
            market_price=intrabar.open,
        )

        execute.assert_called_once()

        execution_call = execute.call_args.kwargs

        assert execution_call["market_price"] == 90.0
        assert execution_call["order"].side == OrderSide.SELL
        assert execution_call["order"].quantity == 1.0

        liquidate_position.assert_called_once()

        liquidation_call = liquidate_position.call_args.kwargs

        assert liquidation_call["execution_result"] is execution_result

        context = liquidation_call["context"]

        assert context.exit_reason == ExitReason.LIQUIDATION
        assert context.mae == pytest.approx(15.0)
        assert context.mfe == pytest.approx(5.0)

    def test_cross_short_intrabar_liquidation_uses_snapshot_price(
        self, cross_engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.SHORT
        position.entry_price = 100.0
        position.quantity = 1.0

        intrabar = Bar(
            timestamp=bar.timestamp,
            open=100.0,
            high=115.0,
            low=95.0,
            close=105.0,
            volume=10.0,
        )

        monkeypatch.setattr(
            cross_engine._portfolio,
            "_position",
            position,
        )

        cross_engine._position_highest_price = 100.0
        cross_engine._position_lowest_price = 100.0

        snapshot = Mock(liquidation_price=110.0)

        calculate_snapshot = Mock(return_value=snapshot)

        monkeypatch.setattr(
            cross_engine._portfolio.account_margin_engine,
            "calculate_snapshot",
            calculate_snapshot,
        )

        execution_result = Mock(status=OrderStatus.FILLED)

        execute = Mock(return_value=execution_result)

        monkeypatch.setattr(
            cross_engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()

        monkeypatch.setattr(
            cross_engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        result = cross_engine._process_liquidation(intrabar)

        assert result is LiquidationStatus.EXECUTED

        calculate_snapshot.assert_called_once_with(
            pool_balance=(
                cross_engine._portfolio.collateral_pool.balance
            ),
            position=position,
            market_price=intrabar.open,
        )

        execute.assert_called_once()

        execution_call = execute.call_args.kwargs

        assert execution_call["market_price"] == 110.0
        assert execution_call["order"].side == OrderSide.BUY
        assert execution_call["order"].quantity == 1.0

        liquidate_position.assert_called_once()

        liquidation_call = liquidate_position.call_args.kwargs

        assert liquidation_call["execution_result"] is execution_result

        context = liquidation_call["context"]

        assert context.exit_reason == ExitReason.LIQUIDATION
        assert context.mae == pytest.approx(15.0)
        assert context.mfe == pytest.approx(5.0)

    def test_cross_long_gap_liquidation_uses_bar_open(
        self, cross_engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.entry_price = 100.0
        position.quantity = 1.0

        gap_bar = Bar(
            timestamp=bar.timestamp,
            open=85.0,
            high=90.0,
            low=80.0,
            close=88.0,
            volume=10.0,
        )

        monkeypatch.setattr(
            cross_engine._portfolio,
            "_position",
            position,
        )

        cross_engine._position_highest_price = 100.0
        cross_engine._position_lowest_price = 100.0

        calculate_snapshot = Mock(
            return_value=Mock(liquidation_price=90.0)
        )

        monkeypatch.setattr(
            cross_engine._portfolio.account_margin_engine,
            "calculate_snapshot",
            calculate_snapshot,
        )

        execution_result = Mock(status=OrderStatus.FILLED)

        execute = Mock(return_value=execution_result)

        monkeypatch.setattr(
            cross_engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()

        monkeypatch.setattr(
            cross_engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        result = cross_engine._process_liquidation(gap_bar)

        assert result is LiquidationStatus.EXECUTED

        calculate_snapshot.assert_called_once_with(
            pool_balance=(
                cross_engine._portfolio.collateral_pool.balance
            ),
            position=position,
            market_price=85.0,
        )

        execute.assert_called_once()

        execution_call = execute.call_args.kwargs

        assert execution_call["market_price"] == 85.0
        assert execution_call["order"].side == OrderSide.SELL
        assert execution_call["order"].quantity == 1.0

        liquidate_position.assert_called_once()

        context = liquidate_position.call_args.kwargs["context"]

        assert context.exit_reason == ExitReason.LIQUIDATION
        assert context.mae == pytest.approx(15.0)
        assert context.mfe == pytest.approx(0.0)

    def test_cross_short_gap_liquidation_uses_bar_open(
        self, cross_engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.SHORT
        position.entry_price = 100.0
        position.quantity = 1.0

        gap_bar = Bar(
            timestamp=bar.timestamp,
            open=115.0,
            high=120.0,
            low=110.0,
            close=118.0,
            volume=10.0,
        )

        monkeypatch.setattr(
            cross_engine._portfolio,
            "_position",
            position,
        )

        cross_engine._position_highest_price = 100.0
        cross_engine._position_lowest_price = 100.0

        calculate_snapshot = Mock(
            return_value=Mock(liquidation_price=110.0)
        )

        monkeypatch.setattr(
            cross_engine._portfolio.account_margin_engine,
            "calculate_snapshot",
            calculate_snapshot,
        )

        execution_result = Mock(status=OrderStatus.FILLED)

        execute = Mock(return_value=execution_result)

        monkeypatch.setattr(
            cross_engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()

        monkeypatch.setattr(
            cross_engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        result = cross_engine._process_liquidation(gap_bar)

        assert result is LiquidationStatus.EXECUTED

        calculate_snapshot.assert_called_once_with(
            pool_balance=(
                cross_engine._portfolio.collateral_pool.balance
            ),
            position=position,
            market_price=115.0,
        )

        execute.assert_called_once()

        execution_call = execute.call_args.kwargs

        assert execution_call["market_price"] == 115.0
        assert execution_call["order"].side == OrderSide.BUY
        assert execution_call["order"].quantity == 1.0

        liquidate_position.assert_called_once()

        context = liquidate_position.call_args.kwargs["context"]

        assert context.exit_reason == ExitReason.LIQUIDATION
        assert context.mae == pytest.approx(15.0)
        assert context.mfe == pytest.approx(0.0)

    def test_no_liquidation_price_does_nothing(
        self, engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.calculate_liquidation_price.return_value = None

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        liquidate_position = Mock()
        monkeypatch.setattr(
            engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        engine._process_liquidation(bar)

        position.calculate_liquidation_price.assert_called_once_with(
            maintenance_margin_rate=(
                engine._config.maintenance_margin_rate
            ),
            liquidation_fee_rate=(
                engine._config.liquidation_fee_rate
            ),
        )
        liquidate_position.assert_not_called()

    def test_no_liquidation_trigger_does_nothing(
        self, engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.calculate_liquidation_price.return_value = 90.0

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        liquidate_position = Mock()
        monkeypatch.setattr(
            engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        engine._process_liquidation(bar)

        position.calculate_liquidation_price.assert_called_once()
        liquidate_position.assert_not_called()

    def test_long_gap_liquidation_uses_bar_open(
        self, engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.entry_price = 100.0
        position.quantity = 1.0
        position.calculate_liquidation_price.return_value = 90.0

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        engine._position_highest_price = 100.0
        engine._position_lowest_price = 100.0

        gap_bar = Bar(
            timestamp=bar.timestamp,
            open=85.0,
            high=90.0,
            low=80.0,
            close=88.0,
            volume=10.0,
        )

        execution_result = Mock(status=OrderStatus.FILLED)

        execute = Mock(return_value=execution_result)
        monkeypatch.setattr(
            engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()
        monkeypatch.setattr(
            engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        engine._process_liquidation(gap_bar)

        execute.assert_called_once()

        execution_call = execute.call_args.kwargs

        assert execution_call["market_price"] == 85.0

        order = execution_call["order"]
        assert order.side == OrderSide.SELL
        assert order.quantity == 1.0

        liquidate_position.assert_called_once()

        liquidation_call = liquidate_position.call_args.kwargs

        assert liquidation_call["execution_result"] is execution_result
        assert liquidation_call["exit_timestamp"] == (
            bar.timestamp + engine._config.bar_duration
        )
        assert liquidation_call["liquidation_fee_rate"] == (
            engine._config.liquidation_fee_rate
        )

        context = liquidation_call["context"]

        assert context.exit_reason == ExitReason.LIQUIDATION
        assert context.exit_signal_timestamp is None
        assert context.mae == pytest.approx(15.0)
        assert context.mfe == pytest.approx(0.0)

    def test_rejected_liquidation_keeps_position_open(
        self, engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.entry_price = 100.0
        position.quantity = 1.0
        position.calculate_liquidation_price.return_value = 90.0

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        engine._position_highest_price = 100.0
        engine._position_lowest_price = 100.0

        gap_bar = Bar(
            timestamp=bar.timestamp,
            open=85.0,
            high=90.0,
            low=80.0,
            close=88.0,
            volume=10.0,
        )

        rejected_result = Mock(status=OrderStatus.REJECTED)

        execute = Mock(return_value=rejected_result)
        monkeypatch.setattr(
            engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()
        monkeypatch.setattr(
            engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        result = engine._process_liquidation(gap_bar)

        assert result is LiquidationStatus.REJECTED

        execute.assert_called_once()

        assert engine._portfolio.position is position

        assert rejected_result in engine._rejected_orders

        liquidate_position.assert_not_called()

    def test_long_intrabar_liquidation_uses_liquidation_price(
        self, engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.entry_price = 100.0
        position.quantity = 1.0
        position.calculate_liquidation_price.return_value = 90.0

        intrabar = Bar(
            timestamp=bar.timestamp,
            open=100.0,
            high=105.0,
            low=85.0,
            close=95.0,
            volume=10.0,
        )

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        engine._position_highest_price = 100.0
        engine._position_lowest_price = 100.0

        execution_result = Mock(status=OrderStatus.FILLED)

        execute = Mock(return_value=execution_result)
        monkeypatch.setattr(
            engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()
        monkeypatch.setattr(
            engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        engine._process_liquidation(intrabar)

        execute.assert_called_once()

        assert execute.call_args.kwargs["market_price"] == 90.0

        liquidate_position.assert_called_once()

        context = liquidate_position.call_args.kwargs["context"]

        assert context.exit_reason == ExitReason.LIQUIDATION
        assert context.mae == pytest.approx(15.0)
        assert context.mfe == pytest.approx(5.0)

    def test_short_intrabar_liquidation_uses_liquidation_price(
        self, engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.SHORT
        position.entry_price = 100.0
        position.quantity = 1.0
        position.calculate_liquidation_price.return_value = 110.0

        intrabar = Bar(
            timestamp=bar.timestamp,
            open=100.0,
            high=115.0,
            low=95.0,
            close=105.0,
            volume=10.0,
        )

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        engine._position_highest_price = 100.0
        engine._position_lowest_price = 100.0

        execution_result = Mock(status=OrderStatus.FILLED)

        execute = Mock(return_value=execution_result)
        monkeypatch.setattr(
            engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()
        monkeypatch.setattr(
            engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        engine._process_liquidation(intrabar)

        execute.assert_called_once()

        execution_call = execute.call_args.kwargs

        assert execution_call["market_price"] == 110.0
        assert execution_call["order"].side == OrderSide.BUY
        assert execution_call["order"].quantity == 1.0

        liquidate_position.assert_called_once()

        context = liquidate_position.call_args.kwargs["context"]

        assert context.exit_reason == ExitReason.LIQUIDATION
        assert context.mae == pytest.approx(15.0)
        assert context.mfe == pytest.approx(5.0)

    def test_liquidation_has_priority_over_stop_conditions(
        self, engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.entry_price = 100.0
        position.quantity = 1.0
        position.stop_loss = 95.0
        position.take_profit = 105.0
        position.calculate_liquidation_price.return_value = 90.0

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        engine._position_highest_price = 100.0
        engine._position_lowest_price = 100.0

        liquidate_position = Mock()
        monkeypatch.setattr(
            engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        process_stops = Mock()
        monkeypatch.setattr(
            engine,
            "_process_stop_conditions",
            process_stops,
        )

        engine._process_liquidation(
            Bar(
                timestamp=bar.timestamp,
                open=100.0,
                high=105.0,
                low=85.0,
                close=95.0,
                volume=10.0,
            )
        )

        liquidate_position.assert_called_once()
        process_stops.assert_not_called()

    def test_new_position_is_checked_for_liquidation_after_entry(
        self, engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.entry_price = 100.0
        position.quantity = 1.0
        position.calculate_liquidation_price.return_value = 90.0

        pending_order = Mock(spec=PendingOrder)

        process_pending = Mock(
            side_effect=lambda pending_order, bar: setattr(
                engine._portfolio,
                "_position",
                position,
            )
        )

        process_liquidation = Mock(
            side_effect=[
                LiquidationStatus.NOT_TRIGGERED,
                LiquidationStatus.EXECUTED,
            ]
        )

        process_stops = Mock()

        monkeypatch.setattr(
            engine,
            "_process_pending_order",
            process_pending,
        )

        monkeypatch.setattr(
            engine,
            "_process_liquidation",
            process_liquidation,
        )

        monkeypatch.setattr(
            engine,
            "_process_stop_conditions",
            process_stops,
        )

        engine._portfolio._position = None

        position_before_pending = engine._portfolio.position

        liquidated = engine._process_liquidation(bar)

        assert liquidated is LiquidationStatus.NOT_TRIGGERED

        engine._process_pending_order(
            pending_order=pending_order,
            bar=bar,
        )

        position_after_pending = engine._portfolio.position

        if (
            position_after_pending is not None
            and position_after_pending is not position_before_pending
        ):
            liquidated = engine._process_liquidation(bar)

        if liquidated is LiquidationStatus.NOT_TRIGGERED:
            engine._process_stop_conditions(bar)

        assert process_liquidation.call_count == 2
        process_pending.assert_called_once_with(
            pending_order=pending_order,
            bar=bar,
        )
        process_stops.assert_not_called()

    def test_rejected_liquidation_preserves_price_trackers(
        self, engine, timestamp, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.quantity = 1.0
        position.entry_price = 100.0
        position.calculate_liquidation_price.return_value = 90.0

        engine._portfolio._position = position

        engine._position_highest_price = 110.0
        engine._position_lowest_price = 95.0

        bar = Bar(
            timestamp=timestamp,
            open=85.0,
            high=115.0,
            low=80.0,
            close=90.0,
            volume=10.0,
        )

        rejected_result = Mock()
        rejected_result.status = OrderStatus.REJECTED

        monkeypatch.setattr(
            engine._execution_simulator,
            "execute",
            Mock(return_value=rejected_result),
        )

        assert engine._process_liquidation(bar) is LiquidationStatus.REJECTED

        assert engine._position_highest_price == 110.0
        assert engine._position_lowest_price == 85.0

        assert engine._portfolio.position is position

    def test_cross_no_liquidation_trigger_keeps_position_open(
        self, cross_engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.entry_price = 100.0
        position.quantity = 1.0

        monkeypatch.setattr(
            cross_engine._portfolio,
            "_position",
            position,
        )

        calculate_snapshot = Mock(
            return_value=Mock(liquidation_price=90.0)
        )

        monkeypatch.setattr(
            cross_engine._portfolio.account_margin_engine,
            "calculate_snapshot",
            calculate_snapshot,
        )

        execute = Mock()

        monkeypatch.setattr(
            cross_engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()

        monkeypatch.setattr(
            cross_engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        result = cross_engine._process_liquidation(bar)

        assert result is LiquidationStatus.NOT_TRIGGERED

        calculate_snapshot.assert_called_once_with(
            pool_balance=(
                cross_engine._portfolio.collateral_pool.balance
            ),
            position=position,
            market_price=bar.open,
        )

        execute.assert_not_called()
        liquidate_position.assert_not_called()

        assert cross_engine._portfolio.position is position

    def test_cross_no_liquidation_price_does_nothing(
        self, cross_engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG

        monkeypatch.setattr(
            cross_engine._portfolio,
            "_position",
            position,
        )

        calculate_snapshot = Mock(
            return_value=Mock(liquidation_price=None)
        )

        monkeypatch.setattr(
            cross_engine._portfolio.account_margin_engine,
            "calculate_snapshot",
            calculate_snapshot,
        )

        execute = Mock()

        monkeypatch.setattr(
            cross_engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()

        monkeypatch.setattr(
            cross_engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        result = cross_engine._process_liquidation(bar)

        assert result is LiquidationStatus.NOT_TRIGGERED

        calculate_snapshot.assert_called_once_with(
            pool_balance=(
                cross_engine._portfolio.collateral_pool.balance
            ),
            position=position,
            market_price=bar.open,
        )

        execute.assert_not_called()
        liquidate_position.assert_not_called()

        assert cross_engine._portfolio.position is position

    def test_cross_rejected_liquidation_keeps_position_open(
        self, cross_engine, bar, monkeypatch
    ):
        position = Mock(spec=Position)
        position.side = PositionSide.LONG
        position.entry_price = 100.0
        position.quantity = 1.0

        monkeypatch.setattr(
            cross_engine._portfolio,
            "_position",
            position,
        )

        cross_engine._position_highest_price = 100.0
        cross_engine._position_lowest_price = 100.0

        calculate_snapshot = Mock(
            return_value=Mock(liquidation_price=90.0)
        )

        monkeypatch.setattr(
            cross_engine._portfolio.account_margin_engine,
            "calculate_snapshot",
            calculate_snapshot,
        )

        rejected_result = Mock(status=OrderStatus.REJECTED)

        execute = Mock(return_value=rejected_result)

        monkeypatch.setattr(
            cross_engine._execution_simulator,
            "execute",
            execute,
        )

        liquidate_position = Mock()

        monkeypatch.setattr(
            cross_engine._portfolio,
            "liquidate_position",
            liquidate_position,
        )

        gap_bar = Bar(
            timestamp=bar.timestamp,
            open=85.0,
            high=90.0,
            low=80.0,
            close=88.0,
            volume=10.0,
        )

        result = cross_engine._process_liquidation(gap_bar)

        assert result is LiquidationStatus.REJECTED

        calculate_snapshot.assert_called_once()

        execute.assert_called_once()

        assert execute.call_args.kwargs["market_price"] == 85.0
        assert execute.call_args.kwargs["order"].side == OrderSide.SELL

        assert cross_engine._portfolio.position is position
        assert rejected_result in cross_engine._rejected_orders

        liquidate_position.assert_not_called()


class TestBacktestingEngineIndicatorUpdate:

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.fixture
    def bar(self):
        return Bar(
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=100,
            high=105,
            low=95,
            close=102,
            volume=10,
        )

    def test_updates_indicators_with_correct_arguments(
        self, engine, bar, monkeypatch
    ):
        expected_output = {"atr": Mock()}

        update = Mock(return_value=expected_output)
        monkeypatch.setattr(
            engine._indicator_engine,
            "update",
            update,
        )

        result = engine._update_indicators(bar)

        update.assert_called_once_with(
            bar=bar,
            group_id=engine._config.group_id,
        )

        assert result == expected_output

    def test_returns_empty_dictionary_when_no_indicators(
        self, engine, bar, monkeypatch
    ):
        update = Mock(return_value={})
        monkeypatch.setattr(
            engine._indicator_engine,
            "update",
            update,
        )

        result = engine._update_indicators(bar)

        assert result == {}


class TestBacktestingEngineSignalGeneration:

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.fixture
    def bar(self):
        return Bar(
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=100,
            high=105,
            low=95,
            close=102,
            volume=10,
        )

    def test_generates_signal_with_correct_arguments(
        self, engine, bar, monkeypatch
    ):
        indicators = {"atr": Mock()}
        expected_signal = Mock(spec=Signal)

        on_bar = Mock(return_value=expected_signal)
        monkeypatch.setattr(
            engine._strategy,
            "on_bar",
            on_bar,
        )

        result = engine._generate_signal(bar, indicators)

        on_bar.assert_called_once_with(
            bar=bar,
            indicators=indicators,
        )
        assert result is expected_signal

    def test_returns_none_when_strategy_has_no_signal(
        self, engine, bar, monkeypatch
    ):
        on_bar = Mock(return_value=None)
        monkeypatch.setattr(
            engine._strategy,
            "on_bar",
            on_bar,
        )

        result = engine._generate_signal(bar, {})

        assert result is None

    def test_rejects_invalid_strategy_output(
        self, engine, bar, monkeypatch
    ):
        on_bar = Mock(return_value="BUY")
        monkeypatch.setattr(
            engine._strategy,
            "on_bar",
            on_bar,
        )

        with pytest.raises(
            TypeError,
            match="Strategy must return Signal or None",
        ):
            engine._generate_signal(bar, {})


class TestBacktestingEnginePendingOrderCreation:

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.fixture
    def bar(self):
        return Bar(
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=100,
            high=105,
            low=95,
            close=102,
            volume=10,
        )

    def test_returns_none_when_signal_is_none(self, engine, bar):
        result = engine._create_pending_order(None, bar)

        assert result is None

    @pytest.mark.parametrize(
        ("signal_type", "expected_action"),
        [
            (SignalType.ENTRY, OrderAction.OPEN),
            (SignalType.EXIT, OrderAction.CLOSE),
        ],
    )
    def test_creates_pending_order_with_correct_action(
        self, engine, bar, signal_type, expected_action
    ):
        signal = Signal(
            signal_type=signal_type,
            side=PositionSide.LONG,
            timestamp=bar.timestamp,
            price=bar.close,
            stop_loss=95 if signal_type == SignalType.ENTRY else None,
        )

        result = engine._create_pending_order(signal, bar)

        assert isinstance(result, PendingOrder)
        assert result.signal is signal
        assert result.action == expected_action
        assert result.created_at == (
            bar.timestamp + engine._config.bar_duration
        )

    def test_rejects_invalid_signal_type(self, engine, bar):
        with pytest.raises(
            TypeError,
            match="signal must be a Signal or None",
        ):
            engine._create_pending_order("BUY", bar)

    def test_rejects_invalid_bar_type(self, engine):
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=datetime(2024, 1, 1, 1, tzinfo=timezone.utc),
            stop_loss=95,
        )

        with pytest.raises(
            TypeError,
            match="bar must be a Bar",
        ):
            engine._create_pending_order(signal, "invalid")

    def test_rejects_signal_with_incorrect_timestamp(
        self, engine, bar
    ):

        timestamp=bar.timestamp + engine._config.bar_duration

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp,
            stop_loss=95,
        )

        with pytest.raises(
            ValueError,
            match="Signal timestamp must match the source bar timestamp",
        ):
            engine._create_pending_order(signal, bar)

    def test_rejects_unsupported_signal_type(self, engine, bar):
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=bar.timestamp,
        )

        object.__setattr__(signal, "signal_type", object())

        with pytest.raises(
            ValueError,
            match="Unsupported signal type",
        ):
            engine._create_pending_order(signal, bar)


class TestBacktestingEngineEquityRecording:

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.fixture
    def bar(self):
        return Bar(
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=100,
            high=105,
            low=95,
            close=102,
            volume=10,
        )

    def test_records_equity_with_correct_arguments(
        self, engine, bar, monkeypatch
    ):
        expected_point = Mock(spec=EquityPoint)

        record_equity = Mock(return_value=expected_point)
        monkeypatch.setattr(
            engine._portfolio,
            "record_equity",
            record_equity,
        )

        result = engine._record_equity(bar)

        record_equity.assert_called_once_with(
            timestamp=bar.timestamp + engine._config.bar_duration,
            current_price=bar.close,
        )

        assert result is expected_point

    def test_returns_equity_point(self, engine, bar, monkeypatch):
        expected_point = Mock(spec=EquityPoint)

        monkeypatch.setattr(
            engine._portfolio,
            "record_equity",
            Mock(return_value=expected_point),
        )

        result = engine._record_equity(bar)

        assert isinstance(result, EquityPoint)
        assert result is expected_point


class TestBacktestingEngineReversalDetection:

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.mark.parametrize(
        ("position_side", "signal_type", "signal_side", "expected"),
        [
            (None, SignalType.ENTRY, PositionSide.LONG, False),
            (PositionSide.LONG, SignalType.ENTRY, PositionSide.LONG, False),
            (PositionSide.LONG, SignalType.ENTRY, PositionSide.SHORT, True),
            (PositionSide.SHORT, SignalType.ENTRY, PositionSide.LONG, True),
            (PositionSide.SHORT, SignalType.ENTRY, PositionSide.SHORT, False),
            (PositionSide.LONG, SignalType.EXIT, PositionSide.LONG, False),
            (PositionSide.SHORT, SignalType.EXIT, PositionSide.SHORT, False),
        ],
    )
    def test_detects_reversal_correctly(
        self,
        engine,
        position_side,
        signal_type,
        signal_side,
        expected,
        monkeypatch,
    ):
        position = (
            None
            if position_side is None
            else Mock(side=position_side)
        )

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        signal = Signal(
            signal_type=signal_type,
            side=signal_side,
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            stop_loss=95 if signal_type == SignalType.ENTRY else None,
        )

        assert engine._is_reversal(signal) is expected


class TestBacktestingEngineReversalProcessing:

    @pytest.fixture
    def engine(self, dependencies):
        return BacktestingEngine(**dependencies)

    @pytest.fixture
    def bar(self):
        return Bar(
            timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
            open=100,
            high=105,
            low=95,
            close=102,
            volume=10,
        )

    @pytest.fixture
    def reversal_order(self, bar, engine):
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.SHORT,
            timestamp=bar.timestamp + engine._config.bar_duration,
            stop_loss=105,
        )

        return PendingOrder(
            signal=signal,
            created_at=bar.timestamp + engine._config.bar_duration,
            action=OrderAction.OPEN,
        )

    def test_closes_existing_position_before_opening_new_one(
        self, engine, bar, reversal_order, monkeypatch
    ):
        position = Mock(
            side=PositionSide.LONG,
            entry_price=100.0,
            quantity=1.0,
        )

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        calls = []

        def close_order(**kwargs):
            calls.append(("close", kwargs))
            return Mock()

        def open_order(**kwargs):
            calls.append(("open", kwargs))

        monkeypatch.setattr(
            engine,
            "_execute_close_order",
            close_order,
        )
        monkeypatch.setattr(
            engine,
            "_execute_open_order",
            open_order,
        )

        engine._process_reversal(reversal_order, bar)

        assert [call[0] for call in calls] == ["close", "open"]

        close_kwargs = calls[0][1]
        assert close_kwargs["market_price"] == bar.open
        assert close_kwargs["timestamp"] == bar.timestamp

        context = close_kwargs["context"]

        assert context.exit_reason == ExitReason.REVERSAL
        assert context.exit_signal_timestamp == reversal_order.signal.timestamp
        assert context.mae == pytest.approx(
            max(0.0, 100.0 - bar.open)
        )
        assert context.mfe == pytest.approx(
            max(0.0, bar.open - 100.0)
        )


        open_kwargs = calls[1][1]
        assert open_kwargs["pending_order"] is reversal_order
        assert open_kwargs["market_price"] == bar.open
        assert open_kwargs["timestamp"] == bar.timestamp

    def test_rejects_non_reversal_order(
        self, engine, bar, monkeypatch
    ):

        position = Mock(
            side=PositionSide.LONG,
            entry_price=100.0,
            quantity=1.0,
        )

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=bar.timestamp + engine._config.bar_duration,
            stop_loss=95,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=signal.timestamp,
            action=OrderAction.OPEN,
        )

        with pytest.raises(
            ValueError,
            match="Pending order is not a reversal",
        ):
            engine._process_reversal(pending_order, bar)

    def test_keeps_old_position_closed_if_new_entry_fails(
        self, engine, bar, reversal_order, monkeypatch
    ):
        close_order = Mock()
        open_order = Mock(
            side_effect=ValueError("Insufficient margin")
        )

        monkeypatch.setattr(
            engine,
            "_execute_close_order",
            close_order,
        )
        monkeypatch.setattr(
            engine,
            "_execute_open_order",
            open_order,
        )

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            Mock(
                side=PositionSide.LONG,
                entry_price=100.0,
                quantity=1.0,
            )
        )

        with pytest.raises(
            ValueError,
            match="Insufficient margin",
        ):
            engine._process_reversal(reversal_order, bar)

        close_order.assert_called_once()
        open_order.assert_called_once()

    def test_does_not_open_reversal_position_if_close_is_rejected(
        self,
        engine,
        bar,
        reversal_order,
        monkeypatch,
    ):
        position = Mock(
            side=PositionSide.LONG,
            entry_price=100.0,
            quantity=1.0,
        )

        monkeypatch.setattr(
            engine._portfolio,
            "_position",
            position,
        )

        rejected_trade = None

        close_order = Mock(return_value=rejected_trade)
        open_order = Mock()

        monkeypatch.setattr(
            engine,
            "_execute_close_order",
            close_order,
        )
        monkeypatch.setattr(
            engine,
            "_execute_open_order",
            open_order,
        )

        engine._process_reversal(reversal_order, bar)

        close_order.assert_called_once()
        open_order.assert_not_called()

        assert engine._portfolio.position is position


class TestBacktestingEngineMAEMFE:

    @pytest.mark.parametrize(
        "side, stop_loss, take_profit",
        [
            (PositionSide.LONG, 90.0, 120.0),
            (PositionSide.SHORT, 110.0, 80.0),
        ],
    )
    def test_calculates_mae_and_mfe(
        self,
        dependencies,
        side,
        stop_loss,
        take_profit,
    ):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 2.0

        timestamp = datetime(
            2025, 1, 1, 1, tzinfo=timezone.utc
        )

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=side,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=stop_loss,
            take_profit=take_profit,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100.0,
            timestamp=timestamp,
        )

        entry_price = engine._portfolio.position.entry_price

        bar = Bar(
            timestamp=timestamp,
            open=100.0,
            high=110.0,
            low=95.0,
            close=105.0,
            volume=10.0,
        )

        engine._update_position_extremes(bar)

        mae, mfe = engine._calculate_mae_mfe()

        if side == PositionSide.LONG:
            expected_mae = max(
                0.0,
                (entry_price - 95.0) * 2.0,
            )
            expected_mfe = max(
                0.0,
                (110.0 - entry_price) * 2.0,
            )
        else:
            expected_mae = max(
                0.0,
                (110.0 - entry_price) * 2.0,
            )
            expected_mfe = max(
                0.0,
                (entry_price - 95.0) * 2.0,
            )

        assert mae == pytest.approx(expected_mae)
        assert mfe == pytest.approx(expected_mfe)

    def test_tracks_extremes_across_multiple_bars(self, dependencies):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 2.0

        timestamp = datetime(
            2025, 1, 1, 1, tzinfo=timezone.utc
        )

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=90.0,
            take_profit=120.0,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100.0,
            timestamp=timestamp,
        )

        entry_price = engine._portfolio.position.entry_price

        bars = [
            Bar(
                timestamp=timestamp,
                open=100.0,
                high=108.0,
                low=97.0,
                close=105.0,
                volume=10.0,
            ),
            Bar(
                timestamp=timestamp + timedelta(hours=1),
                open=105.0,
                high=112.0,
                low=96.0,
                close=108.0,
                volume=10.0,
            ),
            Bar(
                timestamp=timestamp + timedelta(hours=2),
                open=108.0,
                high=109.0,
                low=99.0,
                close=105.0,
                volume=10.0,
            ),
        ]

        for bar in bars:
            engine._update_position_extremes(bar)

        mae, mfe = engine._calculate_mae_mfe()

        expected_mae = max(
            0.0,
            (entry_price - 96.0) * 2.0,
        )

        expected_mfe = max(
            0.0,
            (112.0 - entry_price) * 2.0,
        )

        assert mae == pytest.approx(expected_mae)
        assert mfe == pytest.approx(expected_mfe)

    def test_resets_extremes_when_new_position_is_opened(self, dependencies):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 2.0

        timestamp = datetime(2025, 1, 1, 1, tzinfo=timezone.utc)

        def open_long_position(entry_timestamp, signal_timestamp):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.LONG,
                timestamp=signal_timestamp,
                stop_loss=90.0,
                take_profit=120.0,
            )

            pending_order = PendingOrder(
                signal=signal,
                created_at=entry_timestamp,
                action=OrderAction.OPEN,
            )

            engine._execute_open_order(
                pending_order=pending_order,
                market_price=100.0,
                timestamp=entry_timestamp,
            )

        open_long_position(
            timestamp,
            timestamp - timedelta(hours=1),
        )

        first_bar = Bar(
            timestamp=timestamp,
            open=100.0,
            high=115.0,
            low=95.0,
            close=110.0,
            volume=10.0,
        )

        engine._update_position_extremes(first_bar)

        # Close the first position through the Engine.
        exit_timestamp = timestamp + timedelta(minutes=30)

        exit_signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=exit_timestamp,
        )

        close_order = PendingOrder(
            signal=exit_signal,
            created_at=exit_timestamp,
            action=OrderAction.CLOSE,
        )

        engine._execute_close_order(
            pending_order=close_order,
            market_price=110.0,
            timestamp=exit_timestamp,
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=exit_timestamp,
                mae=10.0,
                mfe=30.0,
            ),
        )



        # Open a new position.
        second_timestamp = timestamp + timedelta(hours=1)

        open_long_position(
            second_timestamp,
            timestamp,
        )

        assert engine._position_highest_price == pytest.approx(
            engine._portfolio.position.entry_price
        )
        assert engine._position_lowest_price == pytest.approx(
            engine._portfolio.position.entry_price
        )

    def test_gap_exit_excludes_candle_high_and_low(self, dependencies):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 2.0

        timestamp = datetime(2025, 1, 1, 1, tzinfo=timezone.utc)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=90.0,
            take_profit=120.0,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100.0,
            timestamp=timestamp,
        )

        bar = Bar(
            timestamp=timestamp,
            open=85.0,
            high=110.0,
            low=80.0,
            close=105.0,
            volume=10.0,
        )

        engine._update_position_extremes(
            bar,
            include_bar_range=False,
        )

        mae, mfe = engine._calculate_mae_mfe()

        entry_price = engine._portfolio.position.entry_price

        expected_mae = max(
            0.0,
            (entry_price - bar.open) * 2.0,
        )

        expected_mfe = 0.0

        assert mae == pytest.approx(expected_mae)
        assert mfe == pytest.approx(expected_mfe)

    def test_process_stop_conditions_handles_gap_stop_loss(self, dependencies):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 2.0

        timestamp = datetime(2025, 1, 1, 1, tzinfo=timezone.utc)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=90.0,
            take_profit=120.0,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100.0,
            timestamp=timestamp,
        )

        entry_price = engine._portfolio.position.entry_price

        bar = Bar(
            timestamp=timestamp + timedelta(hours=1),
            open=85.0,
            high=110.0,
            low=80.0,
            close=105.0,
            volume=10.0,
        )

        engine._process_stop_conditions(bar)

        assert engine._portfolio.position is None
        assert len(engine._portfolio.trades) == 1

        trade = engine._portfolio.trades[0]

        expected_mae = max(
            0.0,
            (entry_price - 85.0) * 2.0,
        )

        expected_mfe = 0.0

        assert trade.exit_reason == ExitReason.STOP_LOSS
        assert trade.exit_requested_price == pytest.approx(85.0)
        assert trade.mae == pytest.approx(expected_mae)
        assert trade.mfe == pytest.approx(expected_mfe)

        assert engine._position_highest_price is None
        assert engine._position_lowest_price is None

    def test_process_stop_conditions_includes_candle_range_for_intrabar_stop(
        self,
        dependencies,
    ):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 2.0

        timestamp = datetime(2025, 1, 1, 1, tzinfo=timezone.utc)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=90.0,
            take_profit=120.0,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100.0,
            timestamp=timestamp,
        )

        entry_price = engine._portfolio.position.entry_price

        bar = Bar(
            timestamp=timestamp + timedelta(hours=1),
            open=100.0,
            high=110.0,
            low=90.0,
            close=95.0,
            volume=10.0,
        )

        engine._process_stop_conditions(bar)

        assert engine._portfolio.position is None
        assert len(engine._portfolio.trades) == 1

        trade = engine._portfolio.trades[0]

        expected_mae = max(
            0.0,
            (entry_price - 90.0) * 2.0,
        )

        expected_mfe = max(
            0.0,
            (110.0 - entry_price) * 2.0,
        )

        assert trade.exit_reason == ExitReason.STOP_LOSS
        assert trade.exit_requested_price == pytest.approx(90.0)
        assert trade.mae == pytest.approx(expected_mae)
        assert trade.mfe == pytest.approx(expected_mfe)

    def test_strategy_exit_excludes_candle_high_and_low(
        self,
        dependencies,
    ):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 2.0

        timestamp = datetime(2025, 1, 1, 1, tzinfo=timezone.utc)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=90.0,
            take_profit=120.0,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100.0,
            timestamp=timestamp,
        )

        entry_price = engine._portfolio.position.entry_price

        exit_timestamp = timestamp + timedelta(hours=1)

        exit_signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=exit_timestamp,
        )

        close_order = PendingOrder(
            signal=exit_signal,
            created_at=exit_timestamp,
            action=OrderAction.CLOSE,
        )

        bar = Bar(
            timestamp=exit_timestamp,
            open=95.0,
            high=115.0,
            low=85.0,
            close=105.0,
            volume=10.0,
        )

        engine._process_pending_order(
            pending_order=close_order,
            bar=bar,
        )

        assert engine._portfolio.position is None
        assert len(engine._portfolio.trades) == 1

        trade = engine._portfolio.trades[0]

        expected_mae = max(
            0.0,
            (entry_price - 95.0) * 2.0,
        )

        expected_mfe = 0.0

        assert trade.exit_reason == ExitReason.STRATEGY_SIGNAL
        assert trade.exit_signal_timestamp == exit_timestamp
        assert trade.exit_requested_price == pytest.approx(95.0)
        assert trade.mae == pytest.approx(expected_mae)
        assert trade.mfe == pytest.approx(expected_mfe)

    def test_reversal_excludes_candle_high_and_low_from_old_trade(
        self,
        dependencies,
    ):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 2.0

        timestamp = datetime(2025, 1, 1, 1, tzinfo=timezone.utc)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=90.0,
            take_profit=120.0,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100.0,
            timestamp=timestamp,
        )

        old_entry_price = engine._portfolio.position.entry_price

        reversal_timestamp = timestamp + timedelta(hours=1)

        reversal_signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.SHORT,
            timestamp=reversal_timestamp,
            stop_loss=110.0,
            take_profit=80.0,
        )

        reversal_order = PendingOrder(
            signal=reversal_signal,
            created_at=reversal_timestamp,
            action=OrderAction.OPEN,
        )

        bar = Bar(
            timestamp=reversal_timestamp,
            open=95.0,
            high=115.0,
            low=85.0,
            close=100.0,
            volume=10.0,
        )

        engine._process_reversal(
            pending_order=reversal_order,
            bar=bar,
        )

        assert len(engine._portfolio.trades) == 1

        old_trade = engine._portfolio.trades[0]

        expected_mae = max(
            0.0,
            (old_entry_price - 95.0) * 2.0,
        )

        expected_mfe = 0.0

        assert old_trade.exit_reason == ExitReason.REVERSAL
        assert old_trade.exit_signal_timestamp == reversal_timestamp
        assert old_trade.exit_requested_price == pytest.approx(95.0)
        assert old_trade.mae == pytest.approx(expected_mae)
        assert old_trade.mfe == pytest.approx(expected_mfe)

        # The opposite position must now be open.
        assert engine._portfolio.position is not None
        assert engine._portfolio.position.side == PositionSide.SHORT

        # Trackers must belong to the newly opened position.
        assert engine._position_highest_price == pytest.approx(
            engine._portfolio.position.entry_price
        )
        assert engine._position_lowest_price == pytest.approx(
            engine._portfolio.position.entry_price
        )

    def test_rejects_invalid_bar_type(self, dependencies):
        engine = BacktestingEngine(**dependencies)

        with pytest.raises(
            TypeError,
            match="bar must be a Bar instance",
        ):
            engine._update_position_extremes(object())

    @pytest.mark.parametrize(
        "include_bar_range",
        [None, 1, 0, "True"],
    )
    def test_rejects_invalid_include_bar_range(
        self, dependencies, include_bar_range
    ):
        engine = BacktestingEngine(**dependencies)

        timestamp = datetime(
            2025, 1, 1, 1, tzinfo=timezone.utc
        )

        bar = Bar(
            timestamp=timestamp,
            open=100.0,
            high=110.0,
            low=95.0,
            close=105.0,
            volume=10.0,
        )

        with pytest.raises(
            TypeError,
            match="include_bar_range must be a bool",
        ):
            engine._update_position_extremes(
                bar,
                include_bar_range=include_bar_range,
            )

    def test_clears_price_extremes_when_no_position(
        self, dependencies
    ):
        engine = BacktestingEngine(**dependencies)

        engine._position_highest_price = 120.0
        engine._position_lowest_price = 90.0

        timestamp = datetime(
            2025, 1, 1, 1, tzinfo=timezone.utc
        )

        bar = Bar(
            timestamp=timestamp,
            open=100.0,
            high=110.0,
            low=95.0,
            close=105.0,
            volume=10.0,
        )

        engine._update_position_extremes(bar)

        assert engine._position_highest_price is None
        assert engine._position_lowest_price is None

    def test_raises_when_no_position_is_open(self, dependencies):
        engine = BacktestingEngine(**dependencies)

        with pytest.raises(
            InvalidStateError,
            match="Cannot calculate MAE/MFE without an open position",
        ):
            engine._calculate_mae_mfe()

    def test_raises_when_position_extremes_are_not_initialized(
        self, dependencies
    ):
        engine = BacktestingEngine(**dependencies)
        engine._position_sizer.calculate_quantity.return_value = 2.0

        timestamp = datetime(
            2025, 1, 1, 1, tzinfo=timezone.utc
        )

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp - timedelta(hours=1),
            stop_loss=90.0,
            take_profit=120.0,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=timestamp,
            action=OrderAction.OPEN,
        )

        engine._execute_open_order(
            pending_order=pending_order,
            market_price=100.0,
            timestamp=timestamp,
        )

        engine._position_highest_price = None
        engine._position_lowest_price = None

        with pytest.raises(
            InvalidStateError,
            match="Position price extremes have not been initialized",
        ):
            engine._calculate_mae_mfe()


class TestBacktestingEngineQuantityValidation:

    def test_rejects_overflowing_real_quantity(self):
        with pytest.raises(
            ValueError,
            match="Position quantity must be finite and positive",
        ):
            BacktestingEngine._validate_quantity(
                10 ** 10000
            )


