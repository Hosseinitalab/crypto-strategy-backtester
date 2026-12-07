
from datetime import timedelta

import pytest

from backtester.core.signals import PositionSide, SignalType
from backtester.engine.config import BacktestConfig
from backtester.portfolio.models import ExitReason, MarginMode
from backtester.execution.models import ExecutionResult, OrderStatus


@pytest.fixture
def config():
    return BacktestConfig(
        initial_balance=10_000.0,
        long_leverage=10.0,
        short_leverage=10.0,
        risk_percentage=0.01,
        commission_rate=0.001,
        slippage_rate=0.001,
        group_id="BTCUSDT_1h",
        bar_duration=timedelta(hours=1),
        margin_mode=MarginMode.ISOLATED,
        maintenance_margin_rate=0.005,
        liquidation_fee_rate=0.005,
    )


class TestIsolatedLiquidationIntegration:

    def test_long_position_is_liquidated_intrabar(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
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
            lows=[99.0, 99.0, 90.0, 94.0],
            closes=[100.0, 100.0, 95.0, 96.0],
        )

        result = engine.run(bars)

        # Position must be fully closed.
        assert portfolio.position is None
        assert portfolio.used_margin == pytest.approx(0.0)

        # Exactly one liquidation trade must be recorded.
        assert len(result.trades) == 1
        trade = result.trades[0]

        assert trade.side == PositionSide.LONG
        assert trade.exit_reason == ExitReason.LIQUIDATION

        # Verify entry and exit timestamps.
        assert trade.entry_timestamp == bars[1].timestamp
        assert trade.exit_timestamp == (
            bars[2].timestamp + timedelta(hours=1)
        )

        # Verify requested and executed prices.
        assert trade.entry_requested_price == pytest.approx(100.0)
        assert trade.entry_price > trade.entry_requested_price

        expected_liquidation_price = (
            trade.entry_price * (1 - 1 / trade.leverage)
            / (1 - 0.005 - 0.005)
        )

        assert trade.exit_requested_price == pytest.approx(
            expected_liquidation_price
        )
        assert trade.exit_price < trade.exit_requested_price

        # Verify execution costs.
        assert trade.entry_slippage > 0.0
        assert trade.exit_slippage > 0.0

        expected_entry_commission = (
            trade.entry_price
            * trade.quantity
            * 0.001
        )
        expected_exit_commission = (
            trade.exit_price
            * trade.quantity
            * 0.001
        )
        expected_liquidation_fee = (
            trade.exit_price
            * trade.quantity
            * 0.005
        )

        assert trade.entry_commission == pytest.approx(
            expected_entry_commission
        )
        assert trade.exit_commission == pytest.approx(
            expected_exit_commission
        )
        assert trade.liquidation_fee == pytest.approx(
            expected_liquidation_fee
        )

        # Verify liquidation accounting.
        total_liquidation_loss = max(
            0.0,
            -trade.gross_pnl
            + trade.exit_commission
            + trade.liquidation_fee,
        )

        expected_trader_loss = min(
            trade.margin,
            total_liquidation_loss,
        )
        expected_insurance_loss = max(
            0.0,
            total_liquidation_loss - trade.margin,
        )

        assert trade.insurance_fund_loss == pytest.approx(
            expected_insurance_loss
        )
        assert trade.net_pnl == pytest.approx(
            -expected_trader_loss - trade.entry_commission
        )

        # Verify final portfolio balance.
        assert result.final_balance == pytest.approx(
            result.initial_balance + trade.net_pnl
        )

        assert portfolio.balance == pytest.approx(
            result.final_balance
        )
        assert portfolio.free_margin == pytest.approx(
            result.final_balance
        )
        assert portfolio.equity == pytest.approx(
            result.final_balance
        )

    def test_long_position_gap_liquidation_executes_at_bar_open(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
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
            opens=[100.0, 100.0, 85.0, 86.0],
            highs=[101.0, 101.0, 88.0, 87.0],
            lows=[99.0, 99.0, 80.0, 85.0],
            closes=[100.0, 100.0, 86.0, 86.0],
        )

        result = engine.run(bars)

        # Position must be liquidated.
        assert portfolio.position is None
        assert portfolio.used_margin == pytest.approx(0.0)

        assert len(result.trades) == 1
        trade = result.trades[0]

        assert trade.exit_reason == ExitReason.LIQUIDATION

        # Calculate the actual liquidation threshold.
        expected_liquidation_price = (
            trade.entry_price * (1 - 1 / trade.leverage)
            / (1 - 0.005 - 0.005)
        )

        # The bar opens below the liquidation threshold.
        assert bars[2].open < expected_liquidation_price

        # Gap liquidation must request execution at bar Open.
        assert trade.exit_requested_price == pytest.approx(
            bars[2].open
        )

        # Adverse slippage is applied to the opening price.
        expected_execution_price = (
            bars[2].open * (1 - 0.001)
        )

        assert trade.exit_price == pytest.approx(
            expected_execution_price
        )

        assert trade.exit_price < trade.exit_requested_price

        # Verify liquidation costs.
        assert trade.liquidation_fee == pytest.approx(
            trade.quantity * trade.exit_price * 0.005
        )

        # Verify trader and insurance fund losses.
        total_liquidation_loss = max(
            0.0,
            -trade.gross_pnl
            + trade.exit_commission
            + trade.liquidation_fee,
        )

        expected_trader_loss = min(
            trade.margin,
            total_liquidation_loss,
        )

        expected_insurance_loss = max(
            0.0,
            total_liquidation_loss - trade.margin,
        )

        assert trade.insurance_fund_loss == pytest.approx(
            expected_insurance_loss
        )

        assert trade.net_pnl == pytest.approx(
            -expected_trader_loss - trade.entry_commission
        )

        assert result.final_balance == pytest.approx(
            result.initial_balance + trade.net_pnl
        )

    def test_isolated_liquidation_caps_trader_loss_at_margin(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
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
            opens=[100.0, 100.0, 50.0, 51.0],
            highs=[101.0, 101.0, 52.0, 52.0],
            lows=[99.0, 99.0, 45.0, 50.0],
            closes=[100.0, 100.0, 51.0, 51.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert len(result.trades) == 1

        trade = result.trades[0]

        assert trade.exit_reason == ExitReason.LIQUIDATION

        # The actual liquidation loss exceeds the allocated margin.
        total_liquidation_loss = (
            -trade.gross_pnl
            + trade.exit_commission
            + trade.liquidation_fee
        )

        assert total_liquidation_loss > trade.margin

        # The trader's liquidation loss must be capped at margin.
        trader_liquidation_loss = (
            -trade.net_pnl - trade.entry_commission
        )

        assert trader_liquidation_loss == pytest.approx(
            trade.margin
        )

        # The excess loss must be assigned to the insurance fund.
        assert trade.insurance_fund_loss == pytest.approx(
            total_liquidation_loss - trade.margin
        )

        assert trade.insurance_fund_loss > 0.0

        # The insurance fund deficit must not reduce free balance.
        expected_final_balance = (
            result.initial_balance
            - trade.entry_commission
            - trade.margin
        )

        assert result.final_balance == pytest.approx(
            expected_final_balance
        )

        assert result.final_balance > 0.0
        assert portfolio.free_margin == pytest.approx(
            result.final_balance
        )

    def test_short_position_is_liquidated_intrabar(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.SHORT,
                    120.0,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=4,
            opens=[100.0, 100.0, 100.0, 105.0],
            highs=[101.0, 101.0, 110.0, 106.0],
            lows=[99.0, 99.0, 99.0, 104.0],
            closes=[100.0, 100.0, 105.0, 105.0],
        )

        result = engine.run(bars)

        # Position must be fully closed.
        assert portfolio.position is None
        assert portfolio.used_margin == pytest.approx(0.0)

        assert len(result.trades) == 1
        trade = result.trades[0]

        assert trade.side == PositionSide.SHORT
        assert trade.exit_reason == ExitReason.LIQUIDATION

        # Verify liquidation threshold for a short position.
        expected_liquidation_price = (
            trade.entry_price * (1 + 1 / trade.leverage)
            / (1 + 0.005 + 0.005)
        )

        assert bars[2].high > expected_liquidation_price

        # Intrabar liquidation executes at the threshold.
        assert trade.exit_requested_price == pytest.approx(
            expected_liquidation_price
        )

        # Buying to close a short position incurs adverse slippage.
        expected_execution_price = (
            expected_liquidation_price * (1 + 0.001)
        )

        assert trade.exit_price == pytest.approx(
            expected_execution_price
        )

        assert trade.exit_price > trade.exit_requested_price

        # Verify execution costs.
        assert trade.entry_commission == pytest.approx(
            trade.entry_price * trade.quantity * 0.001
        )

        assert trade.exit_commission == pytest.approx(
            trade.exit_price * trade.quantity * 0.001
        )

        assert trade.liquidation_fee == pytest.approx(
            trade.exit_price * trade.quantity * 0.005
        )

        # Verify isolated liquidation accounting.
        total_liquidation_loss = max(
            0.0,
            -trade.gross_pnl
            + trade.exit_commission
            + trade.liquidation_fee,
        )

        expected_trader_loss = min(
            trade.margin,
            total_liquidation_loss,
        )

        expected_insurance_loss = max(
            0.0,
            total_liquidation_loss - trade.margin,
        )

        assert trade.insurance_fund_loss == pytest.approx(
            expected_insurance_loss
        )

        assert trade.net_pnl == pytest.approx(
            -expected_trader_loss - trade.entry_commission
        )

        assert result.final_balance == pytest.approx(
            result.initial_balance + trade.net_pnl
        )

    def test_short_position_gap_liquidation_executes_at_bar_open(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.SHORT,
                    120.0,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=4,
            opens=[100.0, 100.0, 115.0, 114.0],
            highs=[101.0, 101.0, 118.0, 116.0],
            lows=[99.0, 99.0, 113.0, 113.0],
            closes=[100.0, 100.0, 114.0, 115.0],
        )

        result = engine.run(bars)

        # Position must be fully closed.
        assert portfolio.position is None
        assert portfolio.used_margin == pytest.approx(0.0)

        assert len(result.trades) == 1
        trade = result.trades[0]

        assert trade.side == PositionSide.SHORT
        assert trade.exit_reason == ExitReason.LIQUIDATION

        # Calculate the actual liquidation threshold.
        expected_liquidation_price = (
            trade.entry_price * (1 + 1 / trade.leverage)
            / (1 + 0.005 + 0.005)
        )

        # The bar opens above the liquidation threshold.
        assert bars[2].open > expected_liquidation_price

        # Gap liquidation must request execution at bar Open.
        assert trade.exit_requested_price == pytest.approx(
            bars[2].open
        )

        # BUY execution incurs adverse upward slippage.
        expected_execution_price = (
            bars[2].open * (1 + 0.001)
        )

        assert trade.exit_price == pytest.approx(
            expected_execution_price
        )

        assert trade.exit_price > trade.exit_requested_price

        # Verify execution costs.
        assert trade.entry_commission == pytest.approx(
            trade.entry_price * trade.quantity * 0.001
        )

        assert trade.exit_commission == pytest.approx(
            trade.exit_price * trade.quantity * 0.001
        )

        assert trade.liquidation_fee == pytest.approx(
            trade.exit_price * trade.quantity * 0.005
        )

        # Verify isolated liquidation accounting.
        total_liquidation_loss = max(
            0.0,
            -trade.gross_pnl
            + trade.exit_commission
            + trade.liquidation_fee,
        )

        expected_trader_loss = min(
            trade.margin,
            total_liquidation_loss,
        )

        expected_insurance_loss = max(
            0.0,
            total_liquidation_loss - trade.margin,
        )

        assert trade.insurance_fund_loss == pytest.approx(
            expected_insurance_loss
        )

        assert trade.net_pnl == pytest.approx(
            -expected_trader_loss - trade.entry_commission
        )

        assert result.final_balance == pytest.approx(
            result.initial_balance + trade.net_pnl
        )

        assert result.final_balance > 0.0

    def test_backtest_continues_after_liquidation(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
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
            lows=[99.0, 99.0, 90.0, 94.0],
            closes=[100.0, 100.0, 95.0, 96.0],
        )

        result = engine.run(bars)

        # The position must remain closed after liquidation.
        assert portfolio.position is None
        assert portfolio.used_margin == pytest.approx(0.0)

        # Exactly one liquidation trade must be recorded.
        assert len(result.trades) == 1
        assert result.trades[0].exit_reason == (
            ExitReason.LIQUIDATION
        )

        # The engine must process every bar, including the last one.
        assert len(result.equity_curve) == len(bars)

        # No pending order should remain unfilled.
        assert result.unfilled_orders == ()

        # Portfolio accounting must remain consistent.
        assert portfolio.balance == pytest.approx(
            result.final_balance
        )
        assert portfolio.equity == pytest.approx(
            result.final_balance
        )
        assert portfolio.free_margin == pytest.approx(
            result.final_balance
        )

    def test_rejected_liquidation_keeps_position_open(
        self,
        engine_factory,
        make_bars,
        monkeypatch,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    80.0,
                    None,
                ),
            }
        )

        original_execute = engine._execution_simulator.execute
        execution_calls = 0
        position_after_entry = None

        def execute_with_rejection(order, market_price):
            nonlocal execution_calls, position_after_entry

            execution_calls += 1

            # Allow the entry order to execute normally.
            if execution_calls == 1:
                return original_execute(
                    order=order,
                    market_price=market_price,
                )

            # Reject the liquidation order.
            position_after_entry = portfolio.position

            return ExecutionResult(
                order=order,
                status=OrderStatus.REJECTED,
                requested_price=market_price,
                executed_price=None,
                commission=0.0,
                slippage=0.0,
                message="Simulated liquidation rejection",
            )

        monkeypatch.setattr(
            engine._execution_simulator,
            "execute",
            execute_with_rejection,
        )

        bars = make_bars(
            count=4,
            opens=[100.0, 100.0, 100.0, 95.0],
            highs=[101.0, 101.0, 101.0, 97.0],
            lows=[99.0, 99.0, 90.0, 94.0],
            closes=[100.0, 100.0, 95.0, 96.0],
        )

        result = engine.run(bars)

        # Entry and liquidation must both have been attempted.
        assert execution_calls == 2

        # The original position must remain open.
        assert position_after_entry is not None
        assert portfolio.position is position_after_entry

        # No trade must have been recorded.
        assert result.trades == ()

        # Only the entry commission should have been deducted.
        assert portfolio.balance == pytest.approx(
            result.initial_balance
            - position_after_entry.entry_commission
        )

        # The position's margin must remain reserved.
        assert portfolio.used_margin == pytest.approx(
            position_after_entry.margin
        )

        # The engine must continue processing all bars.
        assert len(result.equity_curve) == len(bars)

        # Price trackers must remain active.
        assert engine._position_highest_price == pytest.approx(101.0)
        assert engine._position_lowest_price == pytest.approx(90.0)

    def test_position_remains_open_when_liquidation_price_is_not_reached(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    80.0,
                    None,
                ),
            }
        )

        bars = make_bars(
            count=4,
            opens=[100.0, 100.0, 100.0, 99.0],
            highs=[101.0, 101.0, 102.0, 101.0],
            lows=[99.0, 99.0, 98.0, 98.5],
            closes=[100.0, 100.0, 100.0, 100.0],
        )

        result = engine.run(bars)

        # The position must remain open.
        assert portfolio.position is not None
        assert portfolio.position.side == PositionSide.LONG

        # No liquidation or other trade must occur.
        assert result.trades == ()

        # Margin must remain reserved.
        assert portfolio.used_margin == pytest.approx(
            portfolio.position.margin
        )

        # The engine must process every bar.
        assert len(result.equity_curve) == len(bars)

        # No liquidation order should have been attempted.
        assert len(engine._rejected_orders) == 0
