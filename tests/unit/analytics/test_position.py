from datetime import datetime, timezone

import pytest

from backtester.analytics.position import PositionAnalyzer
from backtester.core.signals import PositionSide
from backtester.portfolio.position import Position


@pytest.fixture
def analyzer():
    return PositionAnalyzer()


@pytest.fixture
def long_position():
    return Position(
        side=PositionSide.LONG,
        quantity=2.0,
        entry_price=100.0,
        entry_timestamp=datetime(
            2026, 1, 1, tzinfo=timezone.utc
        ),
        entry_signal_timestamp=datetime(
            2026, 1, 1, tzinfo=timezone.utc
        ),
        entry_requested_price=100.0,
        entry_slippage=0.0,
        entry_commission=0.2,
        stop_loss=90.0,
        take_profit=120.0,
        leverage=2.0,
    )


@pytest.fixture
def short_position():
    return Position(
        side=PositionSide.SHORT,
        quantity=2.0,
        entry_price=100.0,
        entry_timestamp=datetime(
            2026, 1, 1, tzinfo=timezone.utc
        ),
        entry_signal_timestamp=datetime(
            2026, 1, 1, tzinfo=timezone.utc
        ),
        entry_requested_price=100.0,
        entry_slippage=0.0,
        entry_commission=0.2,
        stop_loss=110.0,
        take_profit=80.0,
        leverage=2.0,
    )


def test_analyze_without_open_position(analyzer):
    result = analyzer.analyze(
        position=None,
        current_price=None,
    )

    assert result.has_open_position is False
    assert result.side is None
    assert result.quantity is None
    assert result.entry_price is None
    assert result.current_price is None
    assert result.margin is None
    assert result.unrealized_pnl == 0.0
    assert result.return_percentage is None


def test_analyze_long_position(analyzer, long_position):
    result = analyzer.analyze(
        position=long_position,
        current_price=110.0,
    )

    assert result.has_open_position is True
    assert result.side == PositionSide.LONG
    assert result.quantity == 2.0
    assert result.entry_price == 100.0
    assert result.current_price == 110.0

    assert result.margin == 100.0
    assert result.unrealized_pnl == 20.0
    assert result.return_percentage == 0.2


def test_analyze_short_position(analyzer, short_position):
    result = analyzer.analyze(
        position=short_position,
        current_price=90.0,
    )

    assert result.has_open_position is True
    assert result.side == PositionSide.SHORT
    assert result.quantity == 2.0
    assert result.entry_price == 100.0
    assert result.current_price == 90.0

    assert result.margin == 100.0
    assert result.unrealized_pnl == 20.0
    assert result.return_percentage == 0.2


def test_analyze_losing_position(analyzer, long_position):
    result = analyzer.analyze(
        position=long_position,
        current_price=95.0,
    )

    assert result.unrealized_pnl == -10.0
    assert result.return_percentage == -0.1


def test_analyze_requires_position_instance(analyzer):
    with pytest.raises(
        TypeError,
        match="position must be a Position or None",
    ):
        analyzer.analyze(
            position="invalid",
            current_price=100.0,
        )


def test_analyze_requires_current_price_for_open_position(
    analyzer,
    long_position,
):
    with pytest.raises(
        ValueError,
        match="current_price is required",
    ):
        analyzer.analyze(
            position=long_position,
            current_price=None,
        )


def test_analyze_rejects_current_price_without_position(analyzer):
    with pytest.raises(
        ValueError,
        match="current_price must be None",
    ):
        analyzer.analyze(
            position=None,
            current_price=100.0,
        )


def test_analyze_rejects_invalid_current_price(
    analyzer,
    long_position,
):
    with pytest.raises(
        ValueError,
        match="current_price must be finite and greater than zero",
    ):
        analyzer.analyze(
            position=long_position,
            current_price=-10.0,
        )


def test_analyze_rejects_boolean_current_price(
    analyzer,
    long_position,
):
    with pytest.raises(
        TypeError,
        match="current_price must be a real number",
    ):
        analyzer.analyze(
            position=long_position,
            current_price=True,
        )


@pytest.mark.parametrize(
    "current_price",
    [0.0, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_analyze_rejects_non_positive_or_non_finite_price(
    analyzer,
    long_position,
    current_price,
):
    with pytest.raises(
        ValueError,
        match="current_price must be finite and greater than zero",
    ):
        analyzer.analyze(
            position=long_position,
            current_price=current_price,
        )


def test_analyze_rejects_invalid_position_type(
    analyzer,
):
    with pytest.raises(
        TypeError,
        match="position must be a Position or None",
    ):
        analyzer.analyze(
            position=100,
            current_price=100.0,
        )


def test_analyze_returns_zero_percentage_at_entry_price(
    analyzer,
    long_position,
):
    result = analyzer.analyze(
        position=long_position,
        current_price=100.0,
    )

    assert result.unrealized_pnl == 0.0
    assert result.return_percentage == 0.0






