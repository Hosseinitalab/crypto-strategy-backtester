import pytest
from datetime import datetime, timezone

from backtester.core.exceptions import (
    InvalidParameterError,
    InvalidStateError,
)
from backtester.core.signals import (
    PositionSide,
    Signal,
    SignalType,
)
from backtester.execution.models import (
    ExecutionResult,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
)
from backtester.portfolio.models import (
    EquityPoint,
    ExitReason,
    MarginMode,
    TradeCloseContext,
)

from backtester.portfolio.withdrawal_policy_factory import (
    WithdrawalPolicyFactory,
)

from backtester.portfolio.withdrawal_policy import (
    MaintenanceOnlyWithdrawalPolicy,
)

from backtester.portfolio.account_margin_engine import AccountMarginEngine
from backtester.portfolio.portfolio import Portfolio
from backtester.portfolio.position import Position



class TestPortfolioInitialization:

    def test_initialization(self):
        portfolio = Portfolio(initial_balance=1000)

        assert portfolio.initial_balance == 1000
        assert portfolio.balance == 1000
        assert portfolio.equity == 1000
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == 1000
        assert portfolio.unrealized_pnl == 0

        assert portfolio.position is None
        assert portfolio.trades == ()
        assert portfolio.equity_curve == ()

    @pytest.mark.parametrize("value", [0, -100, -0.01])
    def test_invalid_initial_balance_raises_value_error(self, value):
        with pytest.raises(ValueError):
            Portfolio(initial_balance=value)

    @pytest.mark.parametrize("value", ["1000", None, [], {}])
    def test_non_numeric_initial_balance_raises_type_error(self, value):
        with pytest.raises(TypeError):
            Portfolio(initial_balance=value)

    def test_boolean_initial_balance_raises_type_error(self):
        with pytest.raises(TypeError):
            Portfolio(initial_balance=True)

    def test_initial_balance_too_large_raises_value_error(self):
        with pytest.raises(ValueError):
            Portfolio(initial_balance=10**1000)

    @pytest.mark.parametrize("value", [-100, -0.01])
    def test_invalid_initial_cross_margin_allocation_raises_value_error(
        self, value
    ):
        with pytest.raises(ValueError):
            Portfolio(
                initial_balance=1000,
                initial_cross_margin_allocation=value,
            )

    @pytest.mark.parametrize("value", ["100", None, [], {}])
    def test_non_numeric_initial_cross_margin_allocation_raises_type_error(
        self, value
    ):
        with pytest.raises(TypeError):
            Portfolio(
                initial_balance=1000,
                initial_cross_margin_allocation=value,
            )

    def test_boolean_initial_cross_margin_allocation_raises_type_error(self):
        with pytest.raises(TypeError):
            Portfolio(
                initial_balance=1000,
                initial_cross_margin_allocation=True,
            )

    def test_initial_cross_margin_allocation_exceeding_balance_raises_value_error(
        self,
    ):
        with pytest.raises(ValueError):
            Portfolio(
                initial_balance=1000,
                initial_cross_margin_allocation=1000.01,
            )

    @pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
    def test_non_finite_initial_cross_margin_allocation_raises_value_error(
        self, value
    ):
        with pytest.raises(ValueError):
            Portfolio(
                initial_balance=1000,
                initial_cross_margin_allocation=value,
            )

    def test_invalid_withdrawal_safety_buffer_mode_type_raises_type_error(
        self,
    ):
        with pytest.raises(TypeError):
            Portfolio(
                initial_balance=1000,
                withdrawal_safety_buffer_mode=123,
            )

    def test_invalid_withdrawal_safety_buffer_mode_raises_error(self):
        with pytest.raises(InvalidParameterError):
            Portfolio(
                initial_balance=1000,
                withdrawal_safety_buffer_mode="dynamic",
            )

    @pytest.mark.parametrize("value", ["100", None, [], {}])
    def test_non_numeric_withdrawal_safety_buffer_value_raises_type_error(
        self, value
    ):
        with pytest.raises(TypeError):
            Portfolio(
                initial_balance=1000,
                withdrawal_safety_buffer_value=value,
            )

    def test_boolean_withdrawal_safety_buffer_value_raises_type_error(self):
        with pytest.raises(TypeError):
            Portfolio(
                initial_balance=1000,
                withdrawal_safety_buffer_value=True,
            )

    @pytest.mark.parametrize("value", [-1, -0.01, float("inf"), float("-inf"), float("nan")])
    def test_invalid_withdrawal_safety_buffer_value_raises_error(self, value):
        with pytest.raises(InvalidParameterError):
            Portfolio(
                initial_balance=1000,
                withdrawal_safety_buffer_value=value,
            )

    @pytest.mark.parametrize("value", [1, 1.1, 2, 100])
    def test_percentage_safety_buffer_must_be_less_than_one(self, value):
        with pytest.raises(InvalidParameterError):
            Portfolio(
                initial_balance=1000,
                withdrawal_safety_buffer_mode="percentage",
                withdrawal_safety_buffer_value=value,
            )

    def test_zero_initial_cross_margin_allocation_is_valid(self):
        portfolio = Portfolio(
            initial_balance=1000,
            initial_cross_margin_allocation=0,
        )

        assert portfolio.balance == 1000
        assert portfolio.collateral_pool.balance == 0
        assert portfolio.unallocated_balance == 1000

    @pytest.mark.parametrize(
        "engine",
        [
            "invalid",
            123,
            object(),
        ],
    )
    def test_invalid_account_margin_engine_type_raises_type_error(
        self, engine
    ):
        with pytest.raises(TypeError):
            Portfolio(
                initial_balance=1000,
                account_margin_engine=engine,
                withdrawal_policy=object(),
            )

    @pytest.mark.parametrize(
        "policy",
        ["invalid", 123, object()],
    )
    def test_invalid_withdrawal_policy_type_raises_type_error(
        self, policy
    ):
        engine = AccountMarginEngine(
            maintenance_margin_rate=0.005,
            liquidation_fee_rate=0.001,
        )

        with pytest.raises(TypeError):
            Portfolio(
                initial_balance=1000,
                account_margin_engine=engine,
                withdrawal_policy=policy,
            )

    def test_account_margin_engine_without_withdrawal_policy_raises_error(
        self,
    ):
        engine = AccountMarginEngine(
            maintenance_margin_rate=0.005,
            liquidation_fee_rate=0.001,
        )

        with pytest.raises(InvalidParameterError):
            Portfolio(
                initial_balance=1000,
                account_margin_engine=engine,
            )

    def test_withdrawal_policy_without_account_margin_engine_raises_error(
        self,
    ):
        policy = MaintenanceOnlyWithdrawalPolicy()

        with pytest.raises(InvalidParameterError):
            Portfolio(
                initial_balance=1000,
                withdrawal_policy=policy,
        )


class TestPortfolioProperties:

    def test_trades_property_returns_immutable_tuple(self):
        portfolio = Portfolio(initial_balance=1000)

        assert isinstance(portfolio.trades, tuple)

        with pytest.raises(AttributeError):
            portfolio.trades.append(None)

    def test_equity_curve_property_returns_immutable_tuple(self):
        portfolio = Portfolio(initial_balance=1000)

        assert isinstance(portfolio.equity_curve, tuple)

        with pytest.raises(AttributeError):
            portfolio.equity_curve.append(None)

    def test_properties_are_read_only(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(AttributeError):
            portfolio.balance = 2000

        with pytest.raises(AttributeError):
            portfolio.equity = 2000

        with pytest.raises(AttributeError):
            portfolio.position = None


class TestPortfolioUpdateEquity:

    @staticmethod
    def create_position(side=PositionSide.LONG):
        if side == PositionSide.LONG:
            stop_loss = 49000
        else:
            stop_loss = 51000

        return Position(
            side=side,
            quantity=0.01,
            entry_price=50000,
            entry_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            entry_signal_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            entry_requested_price=50000,
            entry_slippage=0.0,
            entry_commission=0.5,
            stop_loss=stop_loss,
            take_profit=None,
            leverage=10,
        )

    def test_update_equity_without_open_position(self):
        portfolio = Portfolio(initial_balance=1000)

        portfolio.update_equity(current_price=50000)

        assert portfolio.unrealized_pnl == 0
        assert portfolio.equity == 1000
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == 1000

    def test_update_equity_with_profitable_long_position(self):
        portfolio = Portfolio(initial_balance=1000)
        portfolio._position = self.create_position(PositionSide.LONG)

        portfolio.update_equity(current_price=51000)

        assert portfolio.unrealized_pnl == pytest.approx(10)
        assert portfolio.equity == pytest.approx(1010)
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(960)

    def test_update_equity_with_losing_long_position(self):
        portfolio = Portfolio(initial_balance=1000)
        portfolio._position = self.create_position(PositionSide.LONG)

        portfolio.update_equity(current_price=48000)

        assert portfolio.unrealized_pnl == pytest.approx(-20)
        assert portfolio.equity == pytest.approx(980)
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(930)

    def test_update_equity_with_profitable_short_position(self):
        portfolio = Portfolio(initial_balance=1000)
        portfolio._position = self.create_position(PositionSide.SHORT)

        portfolio.update_equity(current_price=49000)

        assert portfolio.unrealized_pnl == pytest.approx(10)
        assert portfolio.equity == pytest.approx(1010)
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(960)

    def test_used_margin_remains_constant_when_price_changes(self):
        portfolio = Portfolio(initial_balance=1000)
        portfolio._position = self.create_position()

        portfolio.update_equity(current_price=51000)
        first_margin = portfolio.used_margin

        portfolio.update_equity(current_price=45000)

        assert portfolio.used_margin == first_margin
        assert portfolio.used_margin == pytest.approx(50)

    def test_negative_free_margin_is_allowed(self):
        portfolio = Portfolio(initial_balance=100)

        portfolio._position = self.create_position()

        portfolio.update_equity(current_price=0.01)

        assert portfolio.equity < 0
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin < 0

    @pytest.mark.parametrize(
        "current_price",
        [0, -1, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_current_price_is_rejected(self, current_price):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(ValueError):
            portfolio.update_equity(current_price)

    @pytest.mark.parametrize(
        "current_price",
        ["50000", None, [], {}, True],
    )
    def test_non_numeric_current_price_is_rejected(self, current_price):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(TypeError):
            portfolio.update_equity(current_price)

    def test_update_equity_with_too_large_price_raises_value_error(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(ValueError):
            portfolio.update_equity(current_price=10**1000)


class TestPortfolioOpenPosition:

    ENTRY_TIMESTAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)

    @staticmethod
    def create_signal(
        side=PositionSide.LONG,
        stop_loss=49000,
        take_profit=None,
    ):
        return Signal(
            signal_type=SignalType.ENTRY,
            side=side,
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            price=50000,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )

    @staticmethod
    def create_execution_result(
        side=PositionSide.LONG,
        quantity=0.01,
        executed_price=50000,
        commission=0.5,
        status=OrderStatus.FILLED,
        requested_price=50000,
    ):

        order_side = (
            OrderSide.BUY
            if side == PositionSide.LONG
            else OrderSide.SELL
        )

        order = Order(
            side=order_side,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )

        is_filled = status == OrderStatus.FILLED

        return ExecutionResult(
            order=order,
            status=status,
            requested_price=requested_price,
            executed_price=executed_price if is_filled else None,
            commission=commission if is_filled else 0,
            slippage=(
                abs(executed_price - requested_price) * quantity
                if is_filled
                else 0
            ),
            message=None,
        )

    @staticmethod
    def create_cross_portfolio(
        initial_balance=1000,
        initial_cross_margin_allocation=400,
    ):
        engine = AccountMarginEngine(
            maintenance_margin_rate=0.005,
            liquidation_fee_rate=0.001,
        )

        policy = MaintenanceOnlyWithdrawalPolicy()

        return Portfolio(
            initial_balance=initial_balance,
            initial_cross_margin_allocation=initial_cross_margin_allocation,
            account_margin_engine=engine,
            withdrawal_policy=policy,
        )

    def test_open_long_position(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.position is not None
        assert portfolio.position.side == PositionSide.LONG
        assert portfolio.position.quantity == pytest.approx(0.01)
        assert portfolio.position.entry_price == pytest.approx(50000)
        assert portfolio.position.stop_loss == pytest.approx(49000)
        assert portfolio.position.leverage == pytest.approx(10)

        assert portfolio.balance == pytest.approx(999.5)
        assert portfolio.equity == pytest.approx(999.5)
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(949.5)
        assert portfolio.unrealized_pnl == 0

    def test_open_short_position(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal(
            side=PositionSide.SHORT,
            stop_loss=51000,
        )
        execution = self.create_execution_result(
            side=PositionSide.SHORT,
        )

        portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.position.side == PositionSide.SHORT
        assert portfolio.position.stop_loss == pytest.approx(51000)
        assert portfolio.used_margin == pytest.approx(50)

    def test_open_position_with_take_profit(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            price=50000,
            stop_loss=49000,
            take_profit=52000,
        )
        execution = self.create_execution_result()

        portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.position.take_profit == pytest.approx(52000)

    def test_cannot_open_position_when_another_is_open(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        with pytest.raises(InvalidStateError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

    def test_rejected_execution_raises_error(self):

        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result(
            status=OrderStatus.REJECTED,
        )

        with pytest.raises(InvalidStateError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_entry_without_stop_loss_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            price=50000,
            stop_loss=None,
        )
        execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_invalid_stop_loss_after_execution_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal(stop_loss=49000)
        execution = self.create_execution_result(executed_price=48000)

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_insufficient_margin_is_rejected(self):
        portfolio = Portfolio(initial_balance=100)
        signal = self.create_signal()
        execution = self.create_execution_result(quantity=1)

        with pytest.raises(InvalidStateError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 100
        assert portfolio.position is None

    @pytest.mark.parametrize("leverage", [0, -1, float("inf"), float("nan")])
    def test_invalid_leverage_is_rejected(self, leverage):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=leverage, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_non_entry_signal_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_execution_side_mismatch_is_rejected(self):

        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal(side=PositionSide.LONG)
        execution = self.create_execution_result(side=PositionSide.SHORT)

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_open_position_uses_execution_timestamp(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        execution_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        portfolio.open_position(
            signal=signal,
            execution_result=execution,
            leverage=10,
            entry_timestamp=execution_timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

        assert portfolio.position.entry_timestamp == execution_timestamp
        assert portfolio.position.entry_timestamp != signal.timestamp

    def test_naive_entry_timestamp_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(
                signal=signal,
                execution_result=execution,
                leverage=10,
                entry_timestamp=datetime(2026, 1, 1, 1),
                entry_signal_timestamp=signal.timestamp,
            )

        assert portfolio.position is None
        assert portfolio.balance == 1000

    def test_invalid_entry_timestamp_type_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        with pytest.raises(TypeError):
            portfolio.open_position(
                signal=signal,
                execution_result=execution,
                leverage=10,
                entry_timestamp="2026-01-01 01:00:00",
                entry_signal_timestamp=signal.timestamp,
            )

        assert portfolio.position is None
        assert portfolio.balance == 1000

    def test_entry_timestamp_is_required(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        with pytest.raises(TypeError):
            portfolio.open_position(
                signal=signal,
                execution_result=execution,
                leverage=10,
                entry_signal_timestamp=signal.timestamp,
            )

        assert portfolio.position is None
        assert portfolio.balance == 1000

    def test_long_position_with_invalid_take_profit_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        signal = self.create_signal(
            side=PositionSide.LONG,
            stop_loss=49000,
            take_profit=49000,
        )

        with pytest.raises(
            InvalidParameterError,
            match="Take profit must be above entry price",
        ):
            portfolio.open_position(
                signal=signal,
                execution_result=self.create_execution_result(
                    side=PositionSide.LONG,
                ),
                leverage=1,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp=self.ENTRY_TIMESTAMP,
            )

    def test_short_position_with_invalid_stop_loss_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        signal = self.create_signal(
            side=PositionSide.SHORT,
            stop_loss=50000,
        )

        with pytest.raises(
            InvalidParameterError,
            match="Stop loss must be above entry price",
        ):
            portfolio.open_position(
                signal=signal,
                execution_result=self.create_execution_result(
                    side=PositionSide.SHORT,
                ),
                leverage=1,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp=self.ENTRY_TIMESTAMP,
            )

    def test_short_position_with_invalid_take_profit_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        signal = self.create_signal(
            side=PositionSide.SHORT,
            stop_loss=51000,
            take_profit=50000,
        )

        with pytest.raises(
            InvalidParameterError,
            match="Take profit must be below entry price",
        ):
            portfolio.open_position(
                signal=signal,
                execution_result=self.create_execution_result(
                    side=PositionSide.SHORT,
                ),
                leverage=1,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp=self.ENTRY_TIMESTAMP,
            )

    def test_invalid_signal_type_raises_type_error(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(TypeError, match="signal must be a Signal"):
            portfolio.open_position(
                signal=object(),
                execution_result=self.create_execution_result(),
                leverage=1,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp=self.ENTRY_TIMESTAMP,
            )

    def test_invalid_entry_signal_timestamp_type_raises_type_error(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(
            TypeError,
            match="entry_signal_timestamp must be a datetime",
        ):
            portfolio.open_position(
                signal=self.create_signal(),
                execution_result=self.create_execution_result(),
                leverage=1,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp="2026-01-01",
            )

    def test_naive_entry_signal_timestamp_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(
            InvalidParameterError,
            match="entry_signal_timestamp must be timezone-aware",
        ):
            portfolio.open_position(
                signal=self.create_signal(),
                execution_result=self.create_execution_result(),
                leverage=1,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp=datetime(2026, 1, 1),
            )

    def test_entry_signal_timestamp_later_than_entry_timestamp_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(
            InvalidParameterError,
            match="entry_signal_timestamp cannot be later",
        ):
            portfolio.open_position(
                signal=self.create_signal(),
                execution_result=self.create_execution_result(),
                leverage=1,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp=datetime(
                    2026, 1, 2, tzinfo=timezone.utc
                ),
            )

    def test_invalid_execution_result_type_raises_type_error(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(
            TypeError,
            match="execution_result must be an ExecutionResult",
        ):
            portfolio.open_position(
                signal=self.create_signal(),
                execution_result=object(),
                leverage=1,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp=self.ENTRY_TIMESTAMP,
            )

    @pytest.mark.parametrize(
        "leverage",
        [True, False, "2", None, object()],
    )
    def test_invalid_leverage_type_raises_type_error(self, leverage):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(
            TypeError,
            match="leverage must be a real number",
        ):
            portfolio.open_position(
                signal=self.create_signal(),
                execution_result=self.create_execution_result(),
                leverage=leverage,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp=self.ENTRY_TIMESTAMP,
            )

    def test_open_cross_position_updates_accounting_correctly(self):
        portfolio = self.create_cross_portfolio()
        signal = self.create_signal()
        execution = self.create_execution_result()

        portfolio.open_position(
            signal,
            execution,
            leverage=10,
            entry_timestamp=self.ENTRY_TIMESTAMP,
            entry_signal_timestamp=signal.timestamp,
        )

        assert portfolio.position is not None

        # Total account
        assert portfolio.balance == pytest.approx(999.5)
        assert portfolio.equity == pytest.approx(999.5)
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(949.5)

        # Cross collateral pool
        assert portfolio.collateral_pool.balance == pytest.approx(399.5)

        # Unallocated balance must remain unchanged.
        assert portfolio.unallocated_balance == pytest.approx(600)

        assert portfolio.unrealized_pnl == pytest.approx(0)

    def test_open_cross_position_rejected_when_pool_free_margin_is_insufficient(
        self,
    ):
        portfolio = self.create_cross_portfolio(
            initial_cross_margin_allocation=40,
        )

        signal = self.create_signal()
        execution = self.create_execution_result()

        with pytest.raises(InvalidStateError):
            portfolio.open_position(
                signal,
                execution,
                leverage=10,
                entry_timestamp=self.ENTRY_TIMESTAMP,
                entry_signal_timestamp=signal.timestamp,
            )

        # Portfolio state must remain unchanged.
        assert portfolio.balance == pytest.approx(1000)
        assert portfolio.equity == pytest.approx(1000)
        assert portfolio.used_margin == pytest.approx(0)
        assert portfolio.free_margin == pytest.approx(1000)

        # Cross pool must remain unchanged.
        assert portfolio.collateral_pool.balance == pytest.approx(40)
        assert portfolio.unallocated_balance == pytest.approx(960)

        assert portfolio.position is None
        assert portfolio.trades == ()

    def test_open_cross_short_position_updates_accounting_correctly(self):
        portfolio = self.create_cross_portfolio()

        signal = self.create_signal(
            side=PositionSide.SHORT,
            stop_loss=51000,
        )

        execution = self.create_execution_result(
            side=PositionSide.SHORT,
        )

        portfolio.open_position(
            signal,
            execution,
            leverage=10,
            entry_timestamp=self.ENTRY_TIMESTAMP,
            entry_signal_timestamp=signal.timestamp,
        )

        assert portfolio.position is not None
        assert portfolio.position.side == PositionSide.SHORT

        assert portfolio.balance == pytest.approx(999.5)
        assert portfolio.collateral_pool.balance == pytest.approx(399.5)
        assert portfolio.unallocated_balance == pytest.approx(600)

        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(949.5)


class TestPortfolioClosePosition:

    @staticmethod
    def create_close_context(exit_timestamp):
        return TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=exit_timestamp,
            mae=0.0,
            mfe=0.0,
        )

    def create_execution_result(
        self,
        side: PositionSide = PositionSide.LONG,
        quantity: float = 0.01,
        requested_price: float = 52000,
        executed_price: float = 52000,
        commission: float = 0.52,
        status: OrderStatus = OrderStatus.FILLED,
    ) -> ExecutionResult:

        order_side = (
            OrderSide.SELL
            if side == PositionSide.LONG
            else OrderSide.BUY
        )

        order = Order(
            side=order_side,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )

        return ExecutionResult(
            order=order,
            status=status,
            requested_price=requested_price,
            executed_price=(
                executed_price
                if status == OrderStatus.FILLED
                else None
            ),
            commission=(
                commission
                if status == OrderStatus.FILLED
                else 0.0
            ),
            slippage=(
                abs(executed_price - requested_price) * quantity
                if status == OrderStatus.FILLED
                else 0.0
            ),
        )

    def test_close_long_position(self):
        portfolio = Portfolio(initial_balance=1000)

        entry_signal = TestPortfolioOpenPosition.create_signal()
        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result()
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        exit_execution = self.create_execution_result()

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=datetime(
                2026, 1, 1, 1, tzinfo=timezone.utc
            ),
            context=self.create_close_context(
                datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
            ),
        )

        assert trade.side == PositionSide.LONG
        assert trade.quantity == pytest.approx(0.01)
        assert trade.entry_price == pytest.approx(50000)
        assert trade.exit_price == pytest.approx(52000)

        assert trade.gross_pnl == pytest.approx(20)
        assert trade.net_pnl == pytest.approx(18.98)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(1018.98)
        assert portfolio.equity == pytest.approx(1018.98)
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == pytest.approx(1018.98)

        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade

    def test_close_short_position(self):

        portfolio = Portfolio(initial_balance=1000)

        entry_signal = TestPortfolioOpenPosition.create_signal(
            side=PositionSide.SHORT,
            stop_loss=51000,
        )
        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result(
                side=PositionSide.SHORT,
            )
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        exit_execution = self.create_execution_result(
            side=PositionSide.SHORT,
            executed_price=48000,
            commission=0.48,
        )

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=datetime(
                2026, 1, 1, 1, tzinfo=timezone.utc
            ),
            context=self.create_close_context(
                datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
            ),
        )

        assert trade.side == PositionSide.SHORT
        assert trade.quantity == pytest.approx(0.01)
        assert trade.entry_price == pytest.approx(50000)
        assert trade.exit_price == pytest.approx(48000)

        assert trade.gross_pnl == pytest.approx(20)
        assert trade.net_pnl == pytest.approx(19.02)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(1019.02)
        assert portfolio.equity == pytest.approx(1019.02)
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == pytest.approx(1019.02)

        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade

    def test_cannot_close_position_when_none_is_open(self):
        portfolio = Portfolio(initial_balance=1000)

        exit_execution = self.create_execution_result()

        with pytest.raises(InvalidStateError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

    def test_rejected_execution_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        entry_signal = open_position_test.create_signal()
        entry_execution = open_position_test.create_execution_result()

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        initial_balance = portfolio.balance
        initial_position = portfolio.position
        initial_trades = portfolio.trades

        exit_execution = self.create_execution_result(
            status=OrderStatus.REJECTED,
        )

        with pytest.raises(InvalidStateError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

        assert portfolio.balance == initial_balance
        assert portfolio.position == initial_position
        assert portfolio.trades == initial_trades

    def test_invalid_execution_result_type_raises_type_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        with pytest.raises(TypeError):
            portfolio.close_position(
                execution_result=None,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

    def test_invalid_exit_timestamp_type_raises_type_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        exit_execution = self.create_execution_result()

        with pytest.raises(TypeError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp="2026-01-01 01:00:00",
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

    def test_naive_exit_timestamp_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        initial_balance = portfolio.balance
        initial_position = portfolio.position
        initial_trades = portfolio.trades

        exit_execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(2026, 1, 1, 1),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

        assert portfolio.balance == initial_balance
        assert portfolio.position == initial_position
        assert portfolio.trades == initial_trades

    @pytest.mark.parametrize(
        "exit_timestamp",
        [
            datetime(2026, 1, 1, 0, tzinfo=timezone.utc),
            datetime(2025, 12, 31, 23, tzinfo=timezone.utc),
        ],
    )
    def test_exit_timestamp_must_be_later_than_entry(
        self,
        exit_timestamp,
    ):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        exit_execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=exit_timestamp,
                context=self.create_close_context(exit_timestamp),
            )

    def test_execution_side_mismatch_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        initial_balance = portfolio.balance
        initial_position = portfolio.position
        initial_trades = portfolio.trades

        exit_execution = self.create_execution_result(
            side=PositionSide.SHORT,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

        assert portfolio.balance == initial_balance
        assert portfolio.position == initial_position
        assert portfolio.trades == initial_trades

    def test_execution_quantity_mismatch_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        initial_balance = portfolio.balance
        initial_position = portfolio.position
        initial_trades = portfolio.trades
        initial_equity = portfolio.equity
        initial_used_margin = portfolio.used_margin

        exit_execution = self.create_execution_result(
            quantity=0.02,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

        assert portfolio.balance == initial_balance
        assert portfolio.position == initial_position
        assert portfolio.trades == initial_trades
        assert portfolio.equity == initial_equity
        assert portfolio.used_margin == initial_used_margin

    def test_close_losing_long_position(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        exit_execution = self.create_execution_result(
            side=PositionSide.LONG,
            executed_price=48000,
            commission=0.48,
        )

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=datetime(
                2026, 1, 1, 1, tzinfo=timezone.utc
            ),
            context=self.create_close_context(
                datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
            ),
        )

        assert trade.gross_pnl == pytest.approx(-20)
        assert trade.net_pnl == pytest.approx(-20.98)

        assert portfolio.balance == pytest.approx(979.02)
        assert portfolio.equity == pytest.approx(979.02)
        assert portfolio.position is None
        assert len(portfolio.trades) == 1

    def test_invalid_close_context_type_raises_type_error(self):
        portfolio = Portfolio(initial_balance=1000)

        # Open a valid position first.
        entry_signal = TestPortfolioOpenPosition.create_signal()
        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result()
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        exit_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        exit_execution = self.create_execution_result()

        with pytest.raises(
            TypeError,
            match="context must be a TradeCloseContext",
        ):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=exit_timestamp,
                context=None,
            )

        # The portfolio state must remain unchanged.
        assert portfolio.position is not None
        assert portfolio.trades == ()

    @staticmethod
    def create_cross_portfolio():
        engine = AccountMarginEngine(
            maintenance_margin_rate=0.005,
            liquidation_fee_rate=0.001,
        )

        policy = MaintenanceOnlyWithdrawalPolicy()

        return Portfolio(
            initial_balance=1000,
            initial_cross_margin_allocation=400,
            account_margin_engine=engine,
            withdrawal_policy=policy,
        )

    def test_close_profitable_cross_long_position(self):
        portfolio = self.create_cross_portfolio()

        entry_signal = TestPortfolioOpenPosition.create_signal()
        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result()
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        exit_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        exit_execution = self.create_execution_result(
            side=PositionSide.LONG,
            executed_price=52000,
            commission=0.52,
        )

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=exit_timestamp,
            context=self.create_close_context(exit_timestamp),
        )

        assert trade.margin_mode.name == "CROSS"
        assert trade.gross_pnl == pytest.approx(20)
        assert trade.net_pnl == pytest.approx(18.98)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(1018.98)

        assert portfolio.collateral_pool.balance == pytest.approx(418.98)
        assert portfolio.unallocated_balance == pytest.approx(600)

        assert portfolio.equity == pytest.approx(1018.98)
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == pytest.approx(1018.98)

        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade

    def test_close_losing_cross_long_position(self):
        portfolio = self.create_cross_portfolio()

        entry_signal = TestPortfolioOpenPosition.create_signal()
        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result()
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        exit_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        exit_execution = self.create_execution_result(
            side=PositionSide.LONG,
            executed_price=48000,
            commission=0.48,
        )

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=exit_timestamp,
            context=self.create_close_context(exit_timestamp),
        )

        assert trade.margin_mode.name == "CROSS"
        assert trade.gross_pnl == pytest.approx(-20)
        assert trade.net_pnl == pytest.approx(-20.98)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(979.02)

        assert portfolio.collateral_pool.balance == pytest.approx(379.02)
        assert portfolio.unallocated_balance == pytest.approx(600)

        assert portfolio.equity == pytest.approx(979.02)
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == pytest.approx(979.02)

        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade

    def test_account_margin_engine_property(self):
        portfolio = TestPortfolioClosePosition.create_cross_portfolio()

        assert isinstance(
            portfolio.account_margin_engine,
            AccountMarginEngine,
        )

    def test_close_cross_position_rejects_loss_exceeding_pool(self):
        portfolio = self.create_cross_portfolio()

        entry_signal = TestPortfolioOpenPosition.create_signal()
        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result()
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        exit_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        exit_execution = self.create_execution_result(
            side=PositionSide.LONG,
            executed_price=1.0,
            commission=0.01,
        )

        balance_before = portfolio.balance
        pool_balance_before = portfolio.collateral_pool.balance
        position_before = portfolio.position

        with pytest.raises(
            InvalidStateError,
            match="Insufficient Cross Margin collateral",
        ):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=exit_timestamp,
                context=self.create_close_context(exit_timestamp),
            )

        assert portfolio.balance == balance_before
        assert portfolio.collateral_pool.balance == pool_balance_before
        assert portfolio.position is position_before
        assert len(portfolio.trades) == 0


class TestPortfolioRecordEquity:

    def test_record_equity_without_open_position(self):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        equity_point = portfolio.record_equity(
            timestamp=timestamp,
            current_price=50000,
        )

        assert isinstance(equity_point, EquityPoint)

        assert equity_point.timestamp == timestamp
        assert equity_point.balance == 1000
        assert equity_point.equity == 1000
        assert equity_point.used_margin == 0
        assert equity_point.free_margin == 1000
        assert equity_point.unrealized_pnl == 0

        assert len(portfolio.equity_curve) == 1
        assert portfolio.equity_curve[0] == equity_point

    def test_record_equity_with_open_position(self):
        portfolio = Portfolio(initial_balance=1000)

        entry_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=entry_timestamp,
            stop_loss=95,
        )

        execution_result = TestPortfolioOpenPosition.create_execution_result(
            side=PositionSide.LONG,
            quantity=2,
            executed_price=100,
            commission=0.2,
        )

        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2,
            entry_timestamp=entry_timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

        timestamp = datetime(
            2026, 1, 1, 2, tzinfo=timezone.utc
        )

        equity_point = portfolio.record_equity(
            timestamp=timestamp,
            current_price=110,
        )

        assert equity_point.timestamp == timestamp
        assert equity_point.balance == pytest.approx(999.8)
        assert equity_point.unrealized_pnl == pytest.approx(20)
        assert equity_point.equity == pytest.approx(1019.8)
        assert equity_point.used_margin == pytest.approx(100)
        assert equity_point.free_margin == pytest.approx(919.8)

        assert len(portfolio.equity_curve) == 1
        assert portfolio.equity_curve[0] == equity_point

    def test_naive_timestamp_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(InvalidParameterError):
            portfolio.record_equity(
                timestamp=datetime(2026, 1, 1, 1),
                current_price=50000,
            )

        assert portfolio.equity_curve == ()

    def test_duplicate_timestamp_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        portfolio.record_equity(
            timestamp=timestamp,
            current_price=50000,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.record_equity(
                timestamp=timestamp,
                current_price=51000,
            )

        assert len(portfolio.equity_curve) == 1
        assert portfolio.equity_curve[0].timestamp == timestamp
        assert portfolio.equity == 1000

    @pytest.mark.parametrize(
        "current_price",
        [
            0,
            -1,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
    )
    def test_invalid_current_price_is_rejected(self, current_price):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        with pytest.raises(ValueError):
            portfolio.record_equity(
                timestamp=timestamp,
                current_price=current_price,
            )

        assert portfolio.balance == 1000
        assert portfolio.equity == 1000
        assert portfolio.equity_curve == ()

    @pytest.mark.parametrize(
        "current_price",
        [
            "50000",
            None,
            [],
            {},
            True,
        ],
    )
    def test_non_numeric_current_price_is_rejected(
        self,
        current_price,
    ):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        with pytest.raises(TypeError):
            portfolio.record_equity(
                timestamp=timestamp,
                current_price=current_price,
            )

        assert portfolio.balance == 1000
        assert portfolio.equity == 1000
        assert portfolio.equity_curve == ()

    def test_out_of_order_timestamp_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)

        first_timestamp = datetime(
            2026, 1, 1, 2, tzinfo=timezone.utc
        )

        earlier_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        portfolio.record_equity(
            timestamp=first_timestamp,
            current_price=50000,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.record_equity(
                timestamp=earlier_timestamp,
                current_price=51000,
            )

        assert len(portfolio.equity_curve) == 1
        assert portfolio.equity_curve[0].timestamp == first_timestamp
        assert portfolio.equity == 1000

    def test_state_remains_unchanged_if_equity_calculation_fails(
        self,
        monkeypatch,
    ):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        initial_balance = portfolio.balance
        initial_equity = portfolio.equity
        initial_used_margin = portfolio.used_margin
        initial_free_margin = portfolio.free_margin
        initial_unrealized_pnl = portfolio.unrealized_pnl
        initial_equity_curve = portfolio.equity_curve

        def raise_error(self, current_price):
            raise RuntimeError("Simulated calculation failure")
        
        monkeypatch.setattr(
            Position,
            "calculate_unrealized_pnl",
            raise_error,
        )

        with pytest.raises(RuntimeError):
            portfolio.record_equity(
                timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                current_price=51000,
            )

        assert portfolio.balance == initial_balance
        assert portfolio.equity == initial_equity
        assert portfolio.used_margin == initial_used_margin
        assert portfolio.free_margin == initial_free_margin
        assert portfolio.unrealized_pnl == initial_unrealized_pnl
        assert portfolio.equity_curve == initial_equity_curve

    def test_record_equity_with_too_large_price_raises_value_error(self):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime.now().astimezone()

        with pytest.raises(ValueError):
            portfolio.record_equity(
                timestamp=timestamp,
                current_price=10**1000,
            )

    def test_invalid_timestamp_type_raises_type_error(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(
            TypeError,
            match="timestamp must be a datetime",
        ):
            portfolio.record_equity(
                timestamp=None,
                current_price=50000,
            )

        assert portfolio.equity_curve == ()

    @pytest.mark.parametrize(
        "value",
        [
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
    )
    def test_validate_finite_result_rejects_non_finite_values(self, value):
        with pytest.raises(
            InvalidStateError,
            match="Equity calculation resulted in a non-finite value",
        ):
            Portfolio._validate_finite_result(value, "Equity")


class TestPortfolioLiquidatePosition:

    EXIT_TIMESTAMP = datetime(
        2026, 1, 1, 1, tzinfo=timezone.utc
    )

    @staticmethod
    def create_open_position(
        side=PositionSide.LONG,
        leverage=2,
        initial_balance=1000,
    ):
        portfolio = Portfolio(initial_balance=initial_balance)

        entry_signal = TestPortfolioOpenPosition.create_signal(
            side=side,
            stop_loss=49000 if side == PositionSide.LONG else 51000,
        )

        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result(
                side=side,
                quantity=0.01,
                executed_price=50000,
                commission=0.5,
            )
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=leverage,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        return portfolio

    @staticmethod
    def create_execution_result(
        side=PositionSide.LONG,
        quantity=0.01,
        requested_price=40000,
        executed_price=40000,
        commission=0.4,
        status=OrderStatus.FILLED,
    ):
        order_side = (
            OrderSide.SELL
            if side == PositionSide.LONG
            else OrderSide.BUY
        )

        order = Order(
            side=order_side,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )

        return ExecutionResult(
            order=order,
            status=status,
            requested_price=requested_price,
            executed_price=(
                executed_price
                if status == OrderStatus.FILLED
                else None
            ),
            commission=(
                commission
                if status == OrderStatus.FILLED
                else 0.0
            ),
            slippage=(
                abs(executed_price - requested_price) * quantity
                if status == OrderStatus.FILLED
                else 0.0
            ),
        )

    @staticmethod
    def create_context():
        return TradeCloseContext(
            exit_reason=ExitReason.LIQUIDATION,
            exit_signal_timestamp=None,
            mae=0.0,
            mfe=0.0,
        )

    @staticmethod
    def create_cross_open_position(
        initial_balance=1000,
        initial_cross_margin_allocation=400,
        leverage=2,
    ):
        engine = AccountMarginEngine(
            maintenance_margin_rate=0.005,
            liquidation_fee_rate=0.001,
        )

        policy = MaintenanceOnlyWithdrawalPolicy()

        portfolio = Portfolio(
            initial_balance=initial_balance,
            initial_cross_margin_allocation=(
                initial_cross_margin_allocation
            ),
            account_margin_engine=engine,
            withdrawal_policy=policy,
        )

        entry_signal = TestPortfolioOpenPosition.create_signal()

        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result(
                quantity=0.01,
                executed_price=50000,
                commission=0.5,
            )
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=leverage,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        return portfolio

    def test_liquidate_long_position(self):
        portfolio = self.create_open_position()

        execution = self.create_execution_result()

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        assert trade.side == PositionSide.LONG
        assert trade.exit_reason == ExitReason.LIQUIDATION
        assert trade.exit_price == pytest.approx(40000)

        assert trade.gross_pnl == pytest.approx(-100)
        assert trade.exit_commission == pytest.approx(0.4)
        assert trade.liquidation_fee == pytest.approx(0.4)
        assert trade.insurance_fund_loss == pytest.approx(0)

        assert trade.net_pnl == pytest.approx(-101.3)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(898.7)
        assert portfolio.equity == pytest.approx(898.7)
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == pytest.approx(898.7)

        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade

    def test_liquidate_short_position(self):
        portfolio = self.create_open_position(
            side=PositionSide.SHORT,
        )

        execution = self.create_execution_result(
            side=PositionSide.SHORT,
            requested_price=60000,
            executed_price=60000,
            commission=0.6,
        )

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        assert trade.side == PositionSide.SHORT
        assert trade.gross_pnl == pytest.approx(-100)
        assert trade.liquidation_fee == pytest.approx(0.6)
        assert trade.insurance_fund_loss == pytest.approx(0)
        assert trade.net_pnl == pytest.approx(-101.7)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(898.3)

    def test_liquidation_loss_is_capped_at_isolated_margin(self):
        portfolio = self.create_open_position(
            leverage=10,
        )

        execution = self.create_execution_result(
            requested_price=1000,
            executed_price=1000,
            commission=0.01,
        )

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        assert trade.margin == pytest.approx(50)
        assert trade.gross_pnl == pytest.approx(-490)
        assert trade.liquidation_fee == pytest.approx(0.01)

        total_loss = 490 + 0.01 + 0.01

        assert trade.insurance_fund_loss == pytest.approx(
            total_loss - trade.margin
        )
        assert trade.net_pnl == pytest.approx(-50.5)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(949.5)

    def test_liquidation_fee_uses_actual_execution_price(self):
        portfolio = self.create_open_position()

        execution = self.create_execution_result(
            requested_price=40000,
            executed_price=39000,
            commission=0.39,
        )

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        assert trade.exit_price == pytest.approx(39000)
        assert trade.liquidation_fee == pytest.approx(0.39)

    def test_liquidation_requires_open_position(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(InvalidStateError):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

    def test_rejected_liquidation_execution_is_rejected(self):
        portfolio = self.create_open_position()

        execution = self.create_execution_result(
            status=OrderStatus.REJECTED,
        )

        with pytest.raises(InvalidStateError):
            portfolio.liquidate_position(
                execution_result=execution,
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.balance == pytest.approx(999.5)
        assert portfolio.trades == ()

    def test_liquidation_execution_side_mismatch_is_rejected(self):
        portfolio = self.create_open_position(
            side=PositionSide.LONG,
        )

        execution = self.create_execution_result(
            side=PositionSide.SHORT,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=execution,
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_liquidation_execution_quantity_mismatch_is_rejected(self):
        portfolio = self.create_open_position()

        execution = self.create_execution_result(
            quantity=0.02,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=execution,
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    @pytest.mark.parametrize(
        "fee_rate",
        [
            -0.01,
            1,
            float("inf"),
            float("-inf"),
            float("nan"),
            True,
            "0.001",
            None,
        ],
    )
    def test_invalid_liquidation_fee_rate_is_rejected(
        self,
        fee_rate,
    ):
        portfolio = self.create_open_position()

        with pytest.raises((TypeError, InvalidParameterError)):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=fee_rate,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_non_liquidation_context_is_rejected(self):
        portfolio = self.create_open_position()

        context = TradeCloseContext(
            exit_reason=ExitReason.STOP_LOSS,
            exit_signal_timestamp=None,
            mae=0.0,
            mfe=0.0,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=context,
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_liquidation_rejects_naive_exit_timestamp(self):
        portfolio = self.create_open_position()

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=datetime(2026, 1, 1, 1),
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_liquidation_rejects_exit_timestamp_before_entry(self):
        portfolio = self.create_open_position()

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=datetime(
                    2026, 1, 1, 0, tzinfo=timezone.utc
                ),
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_close_position_rejects_liquidation_context(self):
        portfolio = self.create_open_position()

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=self.EXIT_TIMESTAMP,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_invalid_execution_result_type_raises_type_error(self):
        portfolio = self.create_open_position()

        with pytest.raises(
            TypeError,
            match="execution_result must be an ExecutionResult",
        ):
            portfolio.liquidate_position(
                execution_result=None,
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.005,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_invalid_context_type_raises_type_error(self):
        portfolio = self.create_open_position()

        with pytest.raises(
            TypeError,
            match="context must be a TradeCloseContext",
        ):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.005,
                context=None,
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_invalid_exit_timestamp_type_raises_type_error(self):
        portfolio = self.create_open_position()

        with pytest.raises(
            TypeError,
            match="exit_timestamp must be a datetime",
        ):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=None,
                liquidation_fee_rate=0.005,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_cross_liquidation_loss_within_pool(self):
        portfolio = self.create_cross_open_position()

        execution = self.create_execution_result(
            requested_price=40000,
            executed_price=40000,
            commission=0.4,
        )

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        assert trade.margin_mode == MarginMode.CROSS
        assert trade.gross_pnl == pytest.approx(-100)
        assert trade.liquidation_fee == pytest.approx(0.4)

        assert trade.cross_pool_balance_before_liquidation == pytest.approx(
            399.5
        )

        assert trade.insurance_fund_loss == pytest.approx(0)
        assert trade.net_pnl == pytest.approx(-101.3)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(898.7)

        assert portfolio.collateral_pool.balance == pytest.approx(298.7)
        assert portfolio.unallocated_balance == pytest.approx(600)

        assert portfolio.equity == pytest.approx(898.7)
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == pytest.approx(898.7)

        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade

    def test_cross_liquidation_loss_exceeds_pool(self):
        portfolio = self.create_cross_open_position(
            initial_cross_margin_allocation=300,
        )

        execution = self.create_execution_result(
            requested_price=1000,
            executed_price=1000,
            commission=0.01,
        )

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        # Trade accounting
        assert trade.margin_mode.name == "CROSS"
        assert trade.gross_pnl == pytest.approx(-490.0)
        assert trade.liquidation_fee == pytest.approx(0.01)
        assert trade.cross_pool_balance_before_liquidation == pytest.approx(
            299.5
        )

        total_liquidation_loss = 490.0 + 0.01 + 0.01

        assert trade.insurance_fund_loss == pytest.approx(
            total_liquidation_loss - 299.5
        )
        assert trade.net_pnl == pytest.approx(-300.0)

        # Portfolio state
        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(700.0)
        assert portfolio.collateral_pool.balance == pytest.approx(0.0)
        assert portfolio.unallocated_balance == pytest.approx(700.0)

        assert portfolio.equity == pytest.approx(700.0)
        assert portfolio.used_margin == pytest.approx(0.0)
        assert portfolio.free_margin == pytest.approx(700.0)

        # Trade history
        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade


class TestPortfolioCrossMarginAllocation:

    def test_allocate_to_cross_pool(self):
        portfolio = Portfolio(
            initial_balance=10_000,
            initial_cross_margin_allocation=3_000,
        )

        portfolio.allocate_to_cross_pool(2_000)

        assert portfolio.balance == 10_000
        assert portfolio.collateral_pool.balance == 5_000
        assert portfolio.unallocated_balance == 5_000

    def test_allocate_entire_unallocated_balance(self):
        portfolio = Portfolio(
            initial_balance=10_000,
            initial_cross_margin_allocation=3_000,
        )

        portfolio.allocate_to_cross_pool(7_000)

        assert portfolio.balance == 10_000
        assert portfolio.collateral_pool.balance == 10_000
        assert portfolio.unallocated_balance == 0

    def test_allocate_more_than_unallocated_balance(self):
        portfolio = Portfolio(
            initial_balance=10_000,
            initial_cross_margin_allocation=3_000,
        )

        with pytest.raises(InvalidStateError):
            portfolio.allocate_to_cross_pool(7_001)

        assert portfolio.balance == 10_000
        assert portfolio.collateral_pool.balance == 3_000
        assert portfolio.unallocated_balance == 7_000

    @pytest.mark.parametrize(
        "amount",
        [0, -1, float("inf"), float("nan")],
    )
    def test_allocate_invalid_amount(self, amount):
        portfolio = Portfolio(initial_balance=10_000)

        with pytest.raises(InvalidParameterError):
            portfolio.allocate_to_cross_pool(amount)

    @pytest.mark.parametrize(
        "amount",
        [True, "100", None],
    )
    def test_allocate_non_numeric_amount(self, amount):
        portfolio = Portfolio(initial_balance=10_000)

        with pytest.raises(TypeError):
            portfolio.allocate_to_cross_pool(amount)


class TestPortfolioCrossMarginWithdrawal:

    @staticmethod
    def create_portfolio(
        policy_name="conservative",
        balance=10_000.0,
        allocation=3_000.0,
        buffer_mode="fixed",
        buffer_value=0.0,
    ):
        margin_engine = AccountMarginEngine(
            maintenance_margin_rate=0.005,
            liquidation_fee_rate=0.005,
        )

        policy = WithdrawalPolicyFactory.create(policy_name)

        return Portfolio(
            initial_balance=balance,
            initial_cross_margin_allocation=allocation,
            account_margin_engine=margin_engine,
            withdrawal_policy=policy,
            withdrawal_safety_buffer_mode=buffer_mode,
            withdrawal_safety_buffer_value=buffer_value,
        )

    def test_withdrawal_transfers_collateral_to_unallocated_balance(self):
        portfolio = self.create_portfolio()

        portfolio.withdraw_from_cross_pool(500.0)

        assert portfolio.balance == 10_000.0
        assert portfolio.collateral_pool.balance == 2_500.0
        assert portfolio.unallocated_balance == 7_500.0

    def test_withdrawal_without_open_position_does_not_require_market_price(self):
        portfolio = self.create_portfolio()

        portfolio.withdraw_from_cross_pool(500.0)

        assert portfolio.collateral_pool.balance == 2_500.0

    def test_withdrawal_rejected_without_configured_services(self):
        portfolio = Portfolio(
            initial_balance=10_000.0,
            initial_cross_margin_allocation=3_000.0,
        )

        with pytest.raises(InvalidStateError):
            portfolio.withdraw_from_cross_pool(500.0)

    def test_withdrawal_rejected_when_amount_exceeds_pool_balance(self):
        portfolio = self.create_portfolio()

        with pytest.raises(InvalidStateError):
            portfolio.withdraw_from_cross_pool(3_001.0)

        assert portfolio.collateral_pool.balance == 3_000.0
        assert portfolio.balance == 10_000.0

    @pytest.mark.parametrize(
        "amount",
        [0, -1, float("inf"), float("nan")],
    )
    def test_withdrawal_rejects_invalid_amount(self, amount):
        portfolio = self.create_portfolio()

        with pytest.raises(InvalidParameterError):
            portfolio.withdraw_from_cross_pool(amount)

        assert portfolio.collateral_pool.balance == 3_000.0

    @pytest.mark.parametrize(
        "amount",
        [None, True, "100"],
    )
    def test_withdrawal_rejects_non_numeric_amount(self, amount):
        portfolio = self.create_portfolio()

        with pytest.raises(TypeError):
            portfolio.withdraw_from_cross_pool(amount)

        assert portfolio.collateral_pool.balance == 3_000.0

    def test_withdrawal_rejected_when_policy_denies_it(self):
        portfolio = self.create_portfolio(
            allocation=100.0,
        )

        with pytest.raises(InvalidStateError):
            portfolio.withdraw_from_cross_pool(100.0)

        assert portfolio.collateral_pool.balance == 100.0
        assert portfolio.balance == 10_000.0

    def test_percentage_safety_buffer_is_applied(self):
        portfolio = self.create_portfolio(
            allocation=1_000.0,
            buffer_mode="percentage",
            buffer_value=0.10,
        )

        # Without a position, maintenance and liquidation reserves are zero.
        # Therefore the percentage-based safety buffer is also zero.
        portfolio.withdraw_from_cross_pool(500.0)

        assert portfolio.collateral_pool.balance == 500.0

    @staticmethod
    def create_open_position_portfolio(
        policy_name="conservative",
        allocation=3_000.0,
        buffer_mode="fixed",
        buffer_value=0.0,
        commission=0.0,
    ):
        portfolio = TestPortfolioCrossMarginWithdrawal.create_portfolio(
            policy_name=policy_name,
            allocation=allocation,
            buffer_mode=buffer_mode,
            buffer_value=buffer_value,
        )

        signal = TestPortfolioOpenPosition.create_signal()

        execution = (
            TestPortfolioOpenPosition.create_execution_result(
                commission=commission,
            )
        )

        portfolio.open_position(
            signal=signal,
            execution_result=execution,
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=signal.timestamp,
        )

        return portfolio

    def test_open_position_requires_market_price(self):
        portfolio = self.create_open_position_portfolio()

        with pytest.raises(InvalidParameterError):
            portfolio.withdraw_from_cross_pool(100.0)

        assert portfolio.collateral_pool.balance == pytest.approx(3_000.0)

    def test_safe_withdrawal_with_open_position(self):
        portfolio = self.create_open_position_portfolio()

        portfolio.withdraw_from_cross_pool(
            amount=2_000.0,
            market_price=50_000.0,
        )

        assert portfolio.collateral_pool.balance == pytest.approx(1_000.0)
        assert portfolio.unallocated_balance == pytest.approx(9_000.0)
        assert portfolio.balance == pytest.approx(10_000.0)
        assert portfolio.position is not None

    def test_withdrawal_that_violates_maintenance_requirement_is_rejected(self):
        portfolio = self.create_open_position_portfolio()

        with pytest.raises(InvalidStateError):
            portfolio.withdraw_from_cross_pool(
                amount=2_999.0,
                market_price=50_000.0,
            )

        assert portfolio.collateral_pool.balance == pytest.approx(3_000.0)
        assert portfolio.balance == pytest.approx(10_000.0)
        assert portfolio.position is not None

    def test_fixed_safety_buffer_restricts_withdrawal(self):
        portfolio = self.create_open_position_portfolio(
            buffer_mode="fixed",
            buffer_value=100.0,
        )

        with pytest.raises(InvalidStateError):
            portfolio.withdraw_from_cross_pool(
                amount=2_900.0,
                market_price=50_000.0,
            )

        assert portfolio.collateral_pool.balance == pytest.approx(3_000.0)

    def test_percentage_safety_buffer_restricts_withdrawal(self):
        portfolio = self.create_open_position_portfolio(
            buffer_mode="percentage",
            buffer_value=0.10,
        )

        # MM + liquidation fee reserve = 5 USDT.
        # Safety buffer = 10% * 5 = 0.5 USDT.
        # Required equity = 5.5 USDT.

        with pytest.raises(InvalidStateError):
            portfolio.withdraw_from_cross_pool(
                amount=2_995.0,
                market_price=50_000.0,
            )

        assert portfolio.collateral_pool.balance == pytest.approx(3_000.0)

    def test_maintenance_only_policy_allows_negative_free_margin(self):
        portfolio = self.create_open_position_portfolio(
            policy_name="maintenance_only",
        )

        # This withdrawal leaves equity above maintenance requirements,
        # although free margin becomes negative.
        portfolio.withdraw_from_cross_pool(
            amount=2_960.0,
            market_price=50_000.0,
        )

        assert portfolio.collateral_pool.balance == pytest.approx(40.0)
        assert portfolio.position is not None

    def test_open_position_rejected_when_cross_pool_cannot_pay_entry_commission(self):
        portfolio = self.create_portfolio(
            allocation=0.1,
        )

        signal = TestPortfolioOpenPosition.create_signal()

        execution = (
            TestPortfolioOpenPosition.create_execution_result(
                commission=0.5,
            )
        )

        with pytest.raises(
            InvalidStateError,
            match="Insufficient Cross Margin collateral to pay entry commission",
        ):
            portfolio.open_position(
                signal=signal,
                execution_result=execution,
                leverage=10,
                entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
                entry_signal_timestamp=signal.timestamp,
            )

        # Portfolio state must remain unchanged.
        assert portfolio.balance == pytest.approx(10_000.0)
        assert portfolio.collateral_pool.balance == pytest.approx(0.1)
        assert portfolio.unallocated_balance == pytest.approx(9_999.9)
        assert portfolio.position is None

    def test_entry_commission_is_deducted_from_cross_pool(self):
        portfolio = self.create_open_position_portfolio(
            allocation=3_000.0,
            commission=0.5,
        )

        assert portfolio.position is not None

        # Entry commission must be deducted from both
        # the Cross Pool and the total Portfolio balance.
        assert portfolio.collateral_pool.balance == pytest.approx(2_999.5)
        assert portfolio.balance == pytest.approx(9_999.5)

        # The unallocated balance must remain unchanged.
        assert portfolio.unallocated_balance == pytest.approx(7_000.0)

    @pytest.mark.parametrize(
        "market_price",
        [True, "50000"],
    )
    def test_withdrawal_rejects_non_numeric_market_price_without_position(
        self,
        market_price,
    ):
        portfolio = self.create_portfolio()

        with pytest.raises(
            TypeError,
            match="market_price must be a real number",
        ):
            portfolio.withdraw_from_cross_pool(
                amount=500.0,
                market_price=market_price,
            )

        assert portfolio.collateral_pool.balance == pytest.approx(3000.0)

    @pytest.mark.parametrize(
        "market_price",
        [
            0,
            -1,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
    )
    def test_withdrawal_rejects_invalid_market_price_without_position(
        self,
        market_price,
    ):
        portfolio = self.create_portfolio()

        with pytest.raises(
            InvalidParameterError,
            match="market_price must be finite and positive",
        ):
            portfolio.withdraw_from_cross_pool(
                amount=500.0,
                market_price=market_price,
            )

        assert portfolio.collateral_pool.balance == pytest.approx(3000.0)
