import pytest

from datetime import datetime, timezone, timedelta
from unittest.mock import Mock

from backtester.core.exceptions import InvalidStateError
from backtester.core.signals import PositionSide, Signal, SignalType
from backtester.execution.models import (
    ExecutionResult,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
)
from backtester.portfolio.models import (
    ExitReason,
    MarginMode,
    TradeCloseContext,
)


def calculate_expected_cross_liquidation_price(
    trade,
    portfolio,
):
    quantity = trade.quantity
    entry_price = trade.entry_price
    pool_balance = trade.cross_pool_balance_before_liquidation

    margin_engine = portfolio.account_margin_engine

    maintenance_rate = margin_engine.maintenance_margin_rate
    liquidation_fee_rate = margin_engine.liquidation_fee_rate

    if trade.side is PositionSide.LONG:
        return (
            quantity * entry_price - pool_balance
        ) / (
            quantity
            * (1.0 - maintenance_rate - liquidation_fee_rate)
        )

    return (
        pool_balance + quantity * entry_price
    ) / (
        quantity
        * (1.0 + maintenance_rate + liquidation_fee_rate)
    )


class TestCrossMarginIntegration:

    def test_creates_cross_margin_portfolio(
        self,
        cross_portfolio_factory,
    ):
        config, portfolio = cross_portfolio_factory()

        assert config.margin_mode is MarginMode.CROSS

        assert portfolio.balance == pytest.approx(10_000.0)
        assert portfolio.collateral_pool.balance == pytest.approx(
            5_000.0
        )
        assert portfolio.unallocated_balance == pytest.approx(
            5_000.0
        )

        assert portfolio.account_margin_engine is not None

        assert portfolio.position is None
        assert portfolio.trades == ()
        assert portfolio.equity_curve == ()

        assert portfolio.used_margin == pytest.approx(0.0)
        assert portfolio.unrealized_pnl == pytest.approx(0.0)

    def test_initial_cross_account_snapshot(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        snapshot = (
            portfolio.account_margin_engine.calculate_snapshot(
                pool_balance=portfolio.collateral_pool.balance,
                position=None,
                market_price=None,
            )
        )

        assert snapshot.balance == pytest.approx(5_000.0)
        assert snapshot.equity == pytest.approx(5_000.0)
        assert snapshot.unrealized_pnl == pytest.approx(0.0)

        assert snapshot.used_margin == pytest.approx(0.0)
        assert snapshot.free_margin == pytest.approx(5_000.0)

        assert snapshot.maintenance_margin == pytest.approx(0.0)
        assert snapshot.liquidation_fee_reserve == pytest.approx(0.0)

        assert snapshot.liquidation_price is None
        assert snapshot.market_price is None

    def test_allocates_balance_to_cross_pool_without_changing_total_assets(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        initial_balance = portfolio.balance
        initial_pool_balance = portfolio.collateral_pool.balance
        initial_unallocated = portfolio.unallocated_balance

        allocation = 1_000.0

        portfolio.allocate_to_cross_pool(allocation)

        assert portfolio.balance == pytest.approx(initial_balance)

        assert portfolio.collateral_pool.balance == pytest.approx(
            initial_pool_balance + allocation
        )

        assert portfolio.unallocated_balance == pytest.approx(
            initial_unallocated - allocation
        )

        assert (
            portfolio.collateral_pool.balance
            + portfolio.unallocated_balance
        ) == pytest.approx(initial_balance)

    def test_withdraws_balance_from_cross_pool_without_changing_total_assets(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        initial_balance = portfolio.balance
        initial_pool_balance = portfolio.collateral_pool.balance
        initial_unallocated = portfolio.unallocated_balance

        withdrawal = 1_000.0

        portfolio.withdraw_from_cross_pool(withdrawal)

        assert portfolio.balance == pytest.approx(initial_balance)

        assert portfolio.collateral_pool.balance == pytest.approx(
            initial_pool_balance - withdrawal
        )

        assert portfolio.unallocated_balance == pytest.approx(
            initial_unallocated + withdrawal
        )

        assert (
            portfolio.collateral_pool.balance
            + portfolio.unallocated_balance
        ) == pytest.approx(initial_balance)

    def test_rejects_withdrawal_exceeding_cross_pool_balance(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        initial_balance = portfolio.balance
        initial_pool_balance = portfolio.collateral_pool.balance
        initial_unallocated = portfolio.unallocated_balance

        with pytest.raises(
            InvalidStateError,
            match="Insufficient collateral balance",
        ):
            portfolio.withdraw_from_cross_pool(6_000.0)

        assert portfolio.balance == pytest.approx(initial_balance)
        assert portfolio.collateral_pool.balance == pytest.approx(
            initial_pool_balance
        )
        assert portfolio.unallocated_balance == pytest.approx(
            initial_unallocated
        )

    def test_rejects_position_when_cross_free_margin_is_insufficient(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp,
            price=50_000,
            stop_loss=49_000,
        )

        order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0,
        )

        execution = ExecutionResult(
            order=order,
            status=OrderStatus.FILLED,
            requested_price=50_000,
            executed_price=50_000,
            commission=0.5,
            slippage=0.0,
            message=None,
        )

        with pytest.raises(
            InvalidStateError,
            match="Insufficient Cross Margin free margin",
        ):
            portfolio.open_position(
                signal=signal,
                execution_result=execution,
                leverage=10,
                entry_timestamp=timestamp,
                entry_signal_timestamp=timestamp,
            )

        assert portfolio.balance == pytest.approx(10_000)
        assert portfolio.collateral_pool.balance == pytest.approx(5_000)
        assert portfolio.unallocated_balance == pytest.approx(5_000)

        assert portfolio.position is None
        assert portfolio.trades == ()

    def test_opens_cross_position_and_updates_accounting(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=timestamp,
            price=50_000,
            stop_loss=49_000,
        )

        order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=0.01,
        )

        execution = ExecutionResult(
            order=order,
            status=OrderStatus.FILLED,
            requested_price=50_000,
            executed_price=50_000,
            commission=0.5,
            slippage=0.0,
            message=None,
        )

        portfolio.open_position(
            signal=signal,
            execution_result=execution,
            leverage=10,
            entry_timestamp=timestamp,
            entry_signal_timestamp=timestamp,
        )

        assert portfolio.position is not None
        assert portfolio.position.quantity == pytest.approx(0.01)

        assert portfolio.balance == pytest.approx(9_999.5)
        assert portfolio.collateral_pool.balance == pytest.approx(4_999.5)
        assert portfolio.unallocated_balance == pytest.approx(5_000)

        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(9_949.5)

    def test_closes_cross_position_and_updates_accounting(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        entry_timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        exit_timestamp = entry_timestamp + timedelta(hours=1)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=entry_timestamp,
            price=50_000,
            stop_loss=49_000,
        )

        entry_order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=0.01,
        )

        entry_execution = ExecutionResult(
            order=entry_order,
            status=OrderStatus.FILLED,
            requested_price=50_000,
            executed_price=50_000,
            commission=0.5,
            slippage=0.0,
            message=None,
        )

        portfolio.open_position(
            signal=signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=entry_timestamp,
            entry_signal_timestamp=entry_timestamp,
        )

        exit_order = Order(
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=0.01,
        )

        exit_execution = ExecutionResult(
            order=exit_order,
            status=OrderStatus.FILLED,
            requested_price=51_000,
            executed_price=51_000,
            commission=0.51,
            slippage=0.0,
            message=None,
        )

        context = TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=exit_timestamp,
            mae=0.0,
            mfe=10.0,
        )

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=exit_timestamp,
            context=context,
        )

        assert portfolio.position is None
        assert len(portfolio.trades) == 1

        assert trade.margin_mode is MarginMode.CROSS

        assert portfolio.balance == pytest.approx(10_008.99)
        assert portfolio.collateral_pool.balance == pytest.approx(
            5_008.99
        )
        assert portfolio.unallocated_balance == pytest.approx(5_000)

        assert portfolio.used_margin == pytest.approx(0)
        assert portfolio.free_margin == pytest.approx(10_008.99)

    def test_closes_cross_position_with_loss_and_updates_accounting(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        entry_timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        exit_timestamp = entry_timestamp + timedelta(hours=1)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=entry_timestamp,
            price=50_000,
            stop_loss=49_000,
        )

        entry_order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=0.01,
        )

        entry_execution = ExecutionResult(
            order=entry_order,
            status=OrderStatus.FILLED,
            requested_price=50_000,
            executed_price=50_000,
            commission=0.5,
            slippage=0.0,
            message=None,
        )

        portfolio.open_position(
            signal=signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=entry_timestamp,
            entry_signal_timestamp=entry_timestamp,
        )

        exit_order = Order(
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=0.01,
        )

        exit_execution = ExecutionResult(
            order=exit_order,
            status=OrderStatus.FILLED,
            requested_price=49_000,
            executed_price=49_000,
            commission=0.51,
            slippage=0.0,
            message=None,
        )

        context = TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=exit_timestamp,
            mae=10.0,
            mfe=0.0,
        )

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=exit_timestamp,
            context=context,
        )

        assert portfolio.position is None
        assert len(portfolio.trades) == 1

        assert trade.margin_mode is MarginMode.CROSS

        assert portfolio.balance == pytest.approx(9_988.99)
        assert portfolio.collateral_pool.balance == pytest.approx(
            4_988.99
        )
        assert portfolio.unallocated_balance == pytest.approx(5_000)

        assert portfolio.used_margin == pytest.approx(0)
        assert portfolio.free_margin == pytest.approx(9_988.99)

    def test_liquidates_cross_position_with_loss_within_pool(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        entry_timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        exit_timestamp = entry_timestamp + timedelta(hours=1)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=entry_timestamp,
            price=50_000,
            stop_loss=49_000,
        )

        entry_order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=0.01,
        )

        entry_execution = ExecutionResult(
            order=entry_order,
            status=OrderStatus.FILLED,
            requested_price=50_000,
            executed_price=50_000,
            commission=0.5,
            slippage=0.0,
            message=None,
        )

        portfolio.open_position(
            signal=signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=entry_timestamp,
            entry_signal_timestamp=entry_timestamp,
        )

        liquidation_order = Order(
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=0.01,
        )

        liquidation_execution = ExecutionResult(
            order=liquidation_order,
            status=OrderStatus.FILLED,
            requested_price=40_000,
            executed_price=40_000,
            commission=0.4,
            slippage=0.0,
            message=None,
        )

        context = TradeCloseContext(
            exit_reason=ExitReason.LIQUIDATION,
            exit_signal_timestamp=None,
            mae=100.0,
            mfe=0.0,
        )

        trade = portfolio.liquidate_position(
            execution_result=liquidation_execution,
            exit_timestamp=exit_timestamp,
            liquidation_fee_rate=0.001,
            context=context,
        )

        assert portfolio.position is None
        assert len(portfolio.trades) == 1

        assert trade.margin_mode is MarginMode.CROSS
        assert trade.gross_pnl == pytest.approx(-100)
        assert trade.liquidation_fee == pytest.approx(0.4)
        assert trade.insurance_fund_loss == pytest.approx(0)

        assert portfolio.balance == pytest.approx(9_898.7)
        assert portfolio.collateral_pool.balance == pytest.approx(
            4_898.7
        )
        assert portfolio.unallocated_balance == pytest.approx(5_000)

        assert portfolio.used_margin == pytest.approx(0)
        assert portfolio.free_margin == pytest.approx(9_898.7)

    def test_liquidates_cross_position_with_loss_exceeding_pool(
        self,
        cross_portfolio_factory,
    ):
        _, portfolio = cross_portfolio_factory()

        portfolio.withdraw_from_cross_pool(4_700)

        entry_timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
        exit_timestamp = entry_timestamp + timedelta(hours=1)

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=entry_timestamp,
            price=50_000,
            stop_loss=49_000,
        )

        entry_order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=0.01,
        )

        entry_execution = ExecutionResult(
            order=entry_order,
            status=OrderStatus.FILLED,
            requested_price=50_000,
            executed_price=50_000,
            commission=0.5,
            slippage=0.0,
            message=None,
        )

        portfolio.open_position(
            signal=signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=entry_timestamp,
            entry_signal_timestamp=entry_timestamp,
        )

        liquidation_order = Order(
            side=OrderSide.SELL,
            order_type=OrderType.MARKET,
            quantity=0.01,
        )

        liquidation_execution = ExecutionResult(
            order=liquidation_order,
            status=OrderStatus.FILLED,
            requested_price=1_000,
            executed_price=1_000,
            commission=0.01,
            slippage=0.0,
            message=None,
        )

        context = TradeCloseContext(
            exit_reason=ExitReason.LIQUIDATION,
            exit_signal_timestamp=None,
            mae=490.0,
            mfe=0.0,
        )

        trade = portfolio.liquidate_position(
            execution_result=liquidation_execution,
            exit_timestamp=exit_timestamp,
            liquidation_fee_rate=0.001,
            context=context,
        )

        assert trade.gross_pnl == pytest.approx(-490)
        assert trade.insurance_fund_loss == pytest.approx(190.52)
        assert trade.net_pnl == pytest.approx(-300)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(9_700)
        assert portfolio.collateral_pool.balance == pytest.approx(0)
        assert portfolio.unallocated_balance == pytest.approx(9_700)

        assert portfolio.used_margin == pytest.approx(0)
        assert portfolio.free_margin == pytest.approx(9_700)
        assert len(portfolio.trades) == 1

    def test_long_cross_position_is_liquidated_intrabar(
        self,
        cross_engine_factory,
        make_bars,
        config,
    ):
        engine, portfolio = cross_engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    None,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=4,
            opens=[100.0, 100.0, 100.0, 95.0],
            highs=[101.0, 101.0, 101.0, 97.0],
            lows=[99.0, 99.0, 70.0, 94.0],
            closes=[100.0, 100.0, 95.0, 96.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert portfolio.used_margin == pytest.approx(0.0)

        assert len(result.trades) == 1
        trade = result.trades[0]

        assert trade.side == PositionSide.LONG
        assert trade.margin_mode is MarginMode.CROSS
        assert trade.exit_reason == ExitReason.LIQUIDATION

        assert trade.cross_pool_balance_before_liquidation is not None

        expected_liquidation_price = (
            calculate_expected_cross_liquidation_price(
                trade,
                portfolio,
            )
        )

        assert trade.exit_requested_price == pytest.approx(
            expected_liquidation_price
        )

        expected_exit_price = (
            trade.exit_requested_price
            * (1.0 - config.slippage_rate)
        )

        assert trade.exit_price == pytest.approx(
            expected_exit_price
        )

        assert trade.entry_timestamp == bars[1].timestamp
        assert trade.exit_timestamp == (
            bars[2].timestamp + timedelta(hours=1)
        )

    def test_short_cross_position_is_liquidated_intrabar(
        self,
        cross_engine_factory,
        make_bars,
        config,
    ):
        engine, portfolio = cross_engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.SHORT,
                    None,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=4,
            opens=[100.0, 100.0, 100.0, 105.0],
            highs=[101.0, 101.0, 130.0, 106.0],
            lows=[99.0, 99.0, 95.0, 104.0],
            closes=[100.0, 100.0, 105.0, 105.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert portfolio.used_margin == pytest.approx(0.0)

        assert len(result.trades) == 1
        trade = result.trades[0]

        assert trade.side == PositionSide.SHORT
        assert trade.margin_mode is MarginMode.CROSS
        assert trade.exit_reason == ExitReason.LIQUIDATION

        assert trade.cross_pool_balance_before_liquidation is not None

        expected_liquidation_price = (
            calculate_expected_cross_liquidation_price(
                trade,
                portfolio,
            )
        )

        assert trade.exit_requested_price == pytest.approx(
            expected_liquidation_price
        )

        expected_exit_price = (
            trade.exit_requested_price
            * (1.0 + config.slippage_rate)
        )

        assert trade.exit_price == pytest.approx(
            expected_exit_price
        )

        assert trade.entry_timestamp == bars[1].timestamp
        assert trade.exit_timestamp == (
            bars[2].timestamp + timedelta(hours=1)
        )

    def test_long_cross_position_is_liquidated_on_gap(
        self,
        cross_engine_factory,
        make_bars,
    ):
        engine, portfolio = cross_engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    None,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=4,
            opens=[100.0, 100.0, 70.0, 68.0],
            highs=[101.0, 101.0, 72.0, 69.0],
            lows=[99.0, 99.0, 68.0, 67.0],
            closes=[100.0, 100.0, 69.0, 68.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert len(result.trades) == 1

        trade = result.trades[0]

        assert trade.side == PositionSide.LONG
        assert trade.margin_mode is MarginMode.CROSS
        assert trade.exit_reason == ExitReason.LIQUIDATION

        assert trade.exit_timestamp == (
            bars[2].timestamp + timedelta(hours=1)
        )

    def test_new_long_cross_position_is_liquidated_on_entry_bar(
        self,
        cross_engine_factory,
        make_bars,
    ):
        engine, portfolio = cross_engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    None,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=3,
            opens=[100.0, 100.0, 95.0],
            highs=[101.0, 101.0, 97.0],
            lows=[99.0, 70.0, 94.0],
            closes=[100.0, 95.0, 96.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert portfolio.used_margin == pytest.approx(0.0)

        assert len(result.trades) == 1
        trade = result.trades[0]

        assert trade.side == PositionSide.LONG
        assert trade.margin_mode is MarginMode.CROSS
        assert trade.exit_reason == ExitReason.LIQUIDATION

        assert trade.entry_timestamp == bars[1].timestamp
        assert trade.exit_timestamp == (
            bars[1].timestamp + timedelta(hours=1)
        )

    def test_short_cross_position_is_liquidated_on_gap(
        self,
        cross_engine_factory,
        make_bars,
    ):
        engine, portfolio = cross_engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.SHORT,
                    None,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=4,
            opens=[100.0, 100.0, 130.0, 132.0],
            highs=[101.0, 101.0, 132.0, 133.0],
            lows=[99.0, 99.0, 128.0, 131.0],
            closes=[100.0, 100.0, 131.0, 132.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert len(result.trades) == 1

        trade = result.trades[0]

        assert trade.side == PositionSide.SHORT
        assert trade.margin_mode is MarginMode.CROSS
        assert trade.exit_reason == ExitReason.LIQUIDATION

        assert trade.exit_timestamp == (
            bars[2].timestamp + timedelta(hours=1)
        )

    def test_rejected_cross_liquidation_keeps_position_open(
        self,
        cross_engine_factory,
        make_bars,
    ):
        engine, portfolio = cross_engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    None,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=3,
            opens=[100.0, 100.0, 85.0],
            highs=[101.0, 101.0, 90.0],
            lows=[99.0, 99.0, 80.0],
            closes=[100.0, 100.0, 85.0],
        )

        original_execute = engine._execution_simulator.execute

        def reject_liquidation(order, market_price):
            if order.side is OrderSide.SELL:
                return ExecutionResult(
                    order=order,
                    status=OrderStatus.REJECTED,
                    requested_price=market_price,
                    executed_price=None,
                    commission=0.0,
                    slippage=0.0,
                    message="Simulated liquidation rejection",
                )

            return original_execute(order, market_price)

        engine._execution_simulator.execute = Mock(
            side_effect=reject_liquidation
        )

        result = engine.run(bars)

        assert portfolio.position is not None
        assert portfolio.position.side is PositionSide.LONG
        assert portfolio.used_margin > 0

        assert len(result.trades) == 0
        assert len(result.rejected_orders) == 1
        assert result.rejected_orders[0].status is OrderStatus.REJECTED

    def test_new_short_cross_position_is_liquidated_on_entry_bar(
        self,
        cross_engine_factory,
        make_bars,
    ):
        engine, portfolio = cross_engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.SHORT,
                    None,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=3,
            opens=[100.0, 100.0, 105.0],
            highs=[101.0, 130.0, 106.0],
            lows=[99.0, 95.0, 104.0],
            closes=[100.0, 105.0, 105.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert portfolio.used_margin == pytest.approx(0.0)

        assert len(result.trades) == 1
        trade = result.trades[0]

        assert trade.side == PositionSide.SHORT
        assert trade.margin_mode is MarginMode.CROSS
        assert trade.exit_reason == ExitReason.LIQUIDATION

        assert trade.entry_timestamp == bars[1].timestamp
        assert trade.exit_timestamp == (
            bars[1].timestamp + timedelta(hours=1)
        )
