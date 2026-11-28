from datetime import datetime, timedelta, timezone

import pytest

from backtester.analytics.trade import TradeAnalyzer
from backtester.core.signals import PositionSide
from uuid import uuid4
from backtester.portfolio.models import Trade, ExitReason

@pytest.fixture
def analyzer():
    return TradeAnalyzer()


def make_trade(
    net_pnl: float,
    side: PositionSide = PositionSide.LONG,
) -> Trade:
    entry_price = 100.0
    quantity = 1.0

    commission = 0.125
    gross_pnl = net_pnl + 2 * commission

    if side == PositionSide.LONG:
        exit_price = entry_price + gross_pnl
        stop_loss = 90.0
        mae = max(0.0, -gross_pnl)
        mfe = max(0.0, gross_pnl)
    else:
        exit_price = entry_price - gross_pnl
        stop_loss = 110.0
        mae = max(0.0, -gross_pnl)
        mfe = max(0.0, gross_pnl)

    entry_timestamp = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )
    exit_timestamp = datetime(
        2026, 1, 1, 1, tzinfo=timezone.utc
    )

    return Trade(
        trade_id=uuid4(),
        side=side,
        quantity=quantity,
        entry_price=entry_price,
        exit_price=exit_price,
        entry_timestamp=entry_timestamp,
        exit_timestamp=exit_timestamp,
        entry_signal_timestamp=entry_timestamp,
        exit_signal_timestamp=exit_timestamp,
        exit_reason=ExitReason.STRATEGY_SIGNAL,
        initial_stop_loss=stop_loss,
        initial_take_profit=None,
        entry_requested_price=entry_price,
        exit_requested_price=exit_price,
        entry_slippage=0.0,
        exit_slippage=0.0,
        entry_commission=commission,
        exit_commission=commission,
        leverage=1.0,
        margin=100.0,
        mae=mae,
        mfe=mfe,
    )


def test_validate_trades_requires_tuple(analyzer):
    with pytest.raises(TypeError, match="trades must be a tuple"):
        analyzer._validate_trades([])


def test_validate_trades_rejects_invalid_items(analyzer):
    with pytest.raises(
        TypeError,
        match="trades must contain only Trade instances",
    ):
        analyzer._validate_trades((1, 2, 3))


def test_validate_trades_accepts_empty_tuple(analyzer):
    analyzer._validate_trades(())


def test_calculate_trade_counts(analyzer):
    pnls = (10.0, -5.0, 0.0, 20.0, -3.0)

    result = analyzer._calculate_trade_counts(pnls)

    assert result == (5, 2, 2, 1)


def test_calculate_win_rate(analyzer):
    result = analyzer._calculate_win_rate(
        winning_trades=3,
        total_trades=5,
    )

    assert result == 0.6


def test_calculate_win_rate_without_trades(analyzer):
    result = analyzer._calculate_win_rate(
        winning_trades=0,
        total_trades=0,
    )

    assert result == 0.0


def test_calculate_average_win(analyzer):
    pnls = (10.0, 20.0, -5.0)

    result = analyzer._calculate_average_win(pnls)

    assert result == 15.0


def test_calculate_average_win_without_winning_trades(analyzer):
    pnls = (-5.0, -10.0, 0.0)

    result = analyzer._calculate_average_win(pnls)

    assert result is None


def test_calculate_average_loss(analyzer):
    pnls = (-10.0, -20.0, 5.0)

    result = analyzer._calculate_average_loss(pnls)

    assert result == -15.0


def test_calculate_average_loss_without_losing_trades(analyzer):
    pnls = (5.0, 10.0, 0.0)

    result = analyzer._calculate_average_loss(pnls)

    assert result is None


def test_calculate_largest_win(analyzer):
    pnls = (10.0, 25.0, 15.0, -5.0)

    result = analyzer._calculate_largest_win(pnls)

    assert result == 25.0


def test_calculate_largest_win_without_winning_trades(analyzer):
    pnls = (-5.0, -10.0, 0.0)

    result = analyzer._calculate_largest_win(pnls)

    assert result is None


def test_calculate_largest_loss(analyzer):
    pnls = (-10.0, -25.0, -15.0, 5.0)

    result = analyzer._calculate_largest_loss(pnls)

    assert result == -25.0


def test_calculate_largest_loss_without_losing_trades(analyzer):
    pnls = (5.0, 10.0, 0.0)

    result = analyzer._calculate_largest_loss(pnls)

    assert result is None


def test_calculate_expectancy(analyzer):
    pnls = (20.0, -10.0, 15.0, -5.0)

    result = analyzer._calculate_expectancy(pnls)

    assert result == 5.0


def test_calculate_expectancy_without_trades(analyzer):
    result = analyzer._calculate_expectancy(())

    assert result is None


def test_calculate_expectancy_with_only_losing_trades(analyzer):
    pnls = (-10.0, -20.0)

    result = analyzer._calculate_expectancy(pnls)

    assert result == -15.0


def test_calculate_average_trade_duration(analyzer):
    trades = (
        make_trade(10.0),
        make_trade(-5.0),
        make_trade(15.0),
    )

    # The current helper creates trades with one-hour duration.
    result = analyzer._calculate_average_trade_duration(trades)

    assert result == timedelta(hours=1)


def test_calculate_average_trade_duration_without_trades(analyzer):
    result = analyzer._calculate_average_trade_duration(())

    assert result is None


def test_calculate_max_consecutive_wins(analyzer):
    pnls = (10.0, 15.0, -5.0, 20.0, 25.0, 30.0, 0.0)

    result = analyzer._calculate_max_consecutive_wins(pnls)

    assert result == 3


def test_calculate_max_consecutive_wins_without_trades(analyzer):
    result = analyzer._calculate_max_consecutive_wins(())

    assert result == 0


def test_calculate_max_consecutive_losses(analyzer):
    pnls = (-10.0, -15.0, 5.0, -20.0, -25.0, -30.0, 0.0)

    result = analyzer._calculate_max_consecutive_losses(pnls)

    assert result == 3


def test_calculate_max_consecutive_losses_without_trades(analyzer):
    result = analyzer._calculate_max_consecutive_losses(())

    assert result == 0


def test_analyze_complete_metrics(analyzer):
    trades = (
        make_trade(10.0),
        make_trade(15.0),
        make_trade(-5.0),
        make_trade(20.0),
        make_trade(-10.0),
        make_trade(0.0),
    )

    result = analyzer.analyze(trades)

    assert result.total_trades == 6
    assert result.winning_trades == 3
    assert result.losing_trades == 2
    assert result.breakeven_trades == 1

    assert result.win_rate == 0.5
    assert result.average_win == 15.0
    assert result.average_loss == -7.5
    assert result.largest_win == 20.0
    assert result.largest_loss == -10.0
    assert result.expectancy == 5.0

    assert result.average_trade_duration == timedelta(hours=1)
    assert result.max_consecutive_wins == 2
    assert result.max_consecutive_losses == 1


def test_analyze_without_trades(analyzer):
    result = analyzer.analyze(())

    assert result.total_trades == 0
    assert result.winning_trades == 0
    assert result.losing_trades == 0
    assert result.breakeven_trades == 0
    assert result.win_rate == 0.0

    assert result.average_win is None
    assert result.average_loss is None
    assert result.largest_win is None
    assert result.largest_loss is None
    assert result.expectancy is None
    assert result.average_trade_duration is None

    assert result.max_consecutive_wins == 0
    assert result.max_consecutive_losses == 0
