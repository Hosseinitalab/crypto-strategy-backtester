import pytest
from datetime import timedelta
from backtester.core.signals import PositionSide, SignalType
from backtester.core.exceptions import DataSequenceError
from backtester.data.models import Bar
from backtester.portfolio.models import ExitReason



class TestBacktestingEngineIntegration:

    @pytest.mark.parametrize(
        "side",
        [PositionSide.LONG, PositionSide.SHORT],
    )
    def test_opens_long_and_short_positions(
        self,
        engine_factory,
        make_bars,
        side,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (SignalType.ENTRY, side, None, None),
            }
        )

        result = engine.run(make_bars())

        assert portfolio.position is not None
        assert portfolio.position.side == side
        assert portfolio.position.quantity > 0
        assert portfolio.used_margin > 0

        assert result.initial_balance == 10_000.0
        assert result.final_balance < result.initial_balance
        assert result.trades == ()
        assert len(result.equity_curve) == 4
        assert result.unfilled_orders == ()

    @pytest.mark.parametrize(
        ("exit_type", "highs", "lows"),
        [
            ("stop_loss", [101.0, 101.0, 101.0, 101.0],
             [99.0, 96.0, 94.0, 99.0]),
            ("take_profit", [101.0, 101.0, 106.0, 101.0],
             [99.0, 99.0, 99.0, 99.0]),
        ],
    )
    def test_closes_position_on_stop_loss_or_take_profit(
        self,
        engine_factory,
        make_bars,
        exit_type,
        highs,
        lows,
    ):
        stop_loss = 95.0
        take_profit = 105.0

        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    stop_loss,
                    take_profit,
                ),
            }
        )

        bars = make_bars(highs=highs, lows=lows)
        result = engine.run(bars)

        assert portfolio.position is None
        assert len(result.trades) == 1
        assert len(result.equity_curve) == 4
        assert result.unfilled_orders == ()

        if exit_type == "stop_loss":
            assert result.final_balance < result.initial_balance
        else:
            assert result.final_balance > result.initial_balance

        # Verify Trade Tracking
        assert len(result.trades) == 1

        trade = result.trades[0]

        assert trade.side == PositionSide.LONG
        assert trade.exit_reason == (
            ExitReason.STOP_LOSS
            if exit_type == "stop_loss"
            else ExitReason.TAKE_PROFIT
        )

        assert trade.entry_signal_timestamp == bars[0].timestamp
        assert trade.entry_timestamp == bars[1].timestamp
        assert trade.exit_timestamp == (
            bars[2].timestamp + timedelta(hours=1)
        )

        assert trade.exit_signal_timestamp is None

        assert trade.initial_stop_loss == pytest.approx(stop_loss)
        assert trade.initial_take_profit == pytest.approx(take_profit)

        assert trade.entry_requested_price == pytest.approx(100.0)
        assert trade.entry_slippage > 0.0
        assert trade.exit_slippage > 0.0

        if exit_type == "stop_loss":
            expected_mae = (trade.entry_price - 94.0) * trade.quantity
            expected_mfe = (101.0 - trade.entry_price) * trade.quantity
            assert trade.exit_requested_price == pytest.approx(95.0)
        else:
            expected_mae = (trade.entry_price - 99.0) * trade.quantity
            expected_mfe = (106.0 - trade.entry_price) * trade.quantity
            assert trade.exit_requested_price == pytest.approx(105.0)

        assert trade.mae == pytest.approx(expected_mae)
        assert trade.mfe == pytest.approx(expected_mfe)


    def test_closes_position_on_exit_signal(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    95.0,
                    None,
                ),
                1: (
                    SignalType.EXIT,
                    PositionSide.LONG,
                    None,
                    None,
                ),
            }
        )

        result = engine.run(make_bars())

        assert portfolio.position is None
        assert len(result.trades) == 1
        assert result.unfilled_orders == ()

    def test_reverses_long_position_to_short(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    95.0,
                    None,
                ),
                1: (
                    SignalType.ENTRY,
                    PositionSide.SHORT,
                    None,
                    None,
                ),
            }
        )

        result = engine.run(make_bars())

        assert portfolio.position is not None
        assert portfolio.position.side == PositionSide.SHORT
        assert len(result.trades) == 1
        assert result.unfilled_orders == ()

    def test_keeps_last_pending_order_unfilled(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
            signals={
                3: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    None,
                    None,
                ),
            }
        )

        result = engine.run(make_bars())

        assert portfolio.position is None
        assert result.trades == ()
        assert len(result.unfilled_orders) == 1
        assert result.unfilled_orders[0].action.value == "open"

    def test_rejects_bars_with_timestamp_gap(
        self,
        engine_factory,
        make_bars,
    ):
        engine, _ = engine_factory()

        bars = make_bars()
        bars[2] = Bar(
            timestamp=bars[2].timestamp + timedelta(hours=1),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1000.0,
        )

        with pytest.raises(DataSequenceError, match="bar_duration"):
            engine.run(bars)


class TestStopLossAndTakeProfit:

    def test_stop_loss_gap_executes_at_bar_open(
        self,
        engine_factory,
        make_bars,
        ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    95.0,
                    None,
                ),
            }
        )

        bars = make_bars(
            opens=[100.0, 100.0, 92.0, 100.0],
            highs=[101.0, 101.0, 101.0, 101.0],
            lows=[99.0, 99.0, 90.0, 99.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert len(result.trades) == 1

        trade = result.trades[0]

        expected_exit_price = 92.0 * (1 - 0.001)

        assert trade.exit_price == pytest.approx(
            expected_exit_price
        )

    def test_take_profit_gap_executes_at_bar_open(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    95.0,
                    105.0,
                ),
            }
        )

        bars = make_bars(
            opens=[100.0, 100.0, 108.0, 100.0],
            highs=[101.0, 101.0, 110.0, 101.0],
            lows=[99.0, 99.0, 99.0, 99.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert len(result.trades) == 1

        trade = result.trades[0]

        expected_exit_price = 108.0 * (1 - 0.001)

        assert trade.exit_price == pytest.approx(
            expected_exit_price
        )

    def test_stop_loss_has_priority_when_both_levels_are_hit(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    95.0,
                    105.0,
                ),
            }
        )

        bars = make_bars(
            highs=[101.0, 106.0, 101.0, 101.0],
            lows=[99.0, 94.0, 99.0, 99.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert len(result.trades) == 1

        trade = result.trades[0]

        expected_exit_price = 95.0 * (1 - 0.001)

        assert trade.exit_price == pytest.approx(
            expected_exit_price
        )

        assert trade.net_pnl < 0

    def test_position_can_hit_stop_loss_on_entry_bar(
        self,
        engine_factory,
        make_bars,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    95.0,
                    None,
                ),
            }
        )

        bars = make_bars(
            opens=[100.0, 100.0, 100.0, 100.0],
            lows=[99.0, 94.0, 99.0, 99.0],
        )

        result = engine.run(bars)

        assert portfolio.position is None
        assert len(result.trades) == 1

        trade = result.trades[0]

        expected_exit_price = 95.0 * (1 - 0.001)

        assert trade.exit_price == pytest.approx(
            expected_exit_price
        )

