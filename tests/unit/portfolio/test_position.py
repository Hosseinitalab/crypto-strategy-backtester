
from datetime import datetime, timezone

import pytest

from backtester.core.signals import PositionSide
from backtester.portfolio.position import Position


@pytest.fixture
def long_position():
    return Position(
        side=PositionSide.LONG,
        quantity=0.01,
        entry_price=50000.0,
        entry_timestamp=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
        entry_commission=0.5,
        stop_loss=49000.0,
        take_profit=52000.0,
        leverage=2.0,
    )


@pytest.fixture
def short_position():
    return Position(
        side=PositionSide.SHORT,
        quantity=0.01,
        entry_price=50000.0,
        entry_timestamp=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
        entry_commission=0.5,
        stop_loss=51000.0,
        take_profit=48000.0,
        leverage=2.0,
    )


def test_position_creation(long_position):
    assert long_position.side == PositionSide.LONG
    assert long_position.quantity == 0.01
    assert long_position.entry_price == 50000.0
    assert long_position.leverage == 2.0


def test_position_notional_value(long_position):
    assert long_position.notional_value == pytest.approx(500.0)


def test_position_margin(long_position):
    assert long_position.margin == pytest.approx(250.0)


def test_long_unrealized_pnl_profit(long_position):
    pnl = long_position.calculate_unrealized_pnl(51000.0)
    assert pnl == pytest.approx(10.0)


def test_long_unrealized_pnl_loss(long_position):
    pnl = long_position.calculate_unrealized_pnl(49000.0)
    assert pnl == pytest.approx(-10.0)


def test_short_unrealized_pnl_profit(short_position):
    pnl = short_position.calculate_unrealized_pnl(49000.0)
    assert pnl == pytest.approx(10.0)


def test_short_unrealized_pnl_loss(short_position):
    pnl = short_position.calculate_unrealized_pnl(51000.0)
    assert pnl == pytest.approx(-10.0)


def test_position_without_take_profit(long_position):
    position = Position(
        side=PositionSide.LONG,
        quantity=long_position.quantity,
        entry_price=long_position.entry_price,
        entry_timestamp=long_position.entry_timestamp,
        entry_commission=long_position.entry_commission,
        stop_loss=long_position.stop_loss,
        take_profit=None,
        leverage=long_position.leverage,
    )

    assert position.take_profit is None


def test_position_rejects_invalid_long_stop_loss(long_position):
    with pytest.raises(ValueError, match="LONG stop_loss"):
        Position(
            side=PositionSide.LONG,
            quantity=0.01,
            entry_price=50000.0,
            entry_timestamp=long_position.entry_timestamp,
            entry_commission=0.5,
            stop_loss=51000.0,
            take_profit=52000.0,
            leverage=2.0,
        )


def test_position_rejects_invalid_short_stop_loss(short_position):
    with pytest.raises(ValueError, match="SHORT stop_loss"):
        Position(
            side=PositionSide.SHORT,
            quantity=0.01,
            entry_price=50000.0,
            entry_timestamp=short_position.entry_timestamp,
            entry_commission=0.5,
            stop_loss=49000.0,
            take_profit=48000.0,
            leverage=2.0,
        )


def test_position_rejects_invalid_long_take_profit(long_position):
    with pytest.raises(ValueError, match="LONG take_profit"):
        Position(
            side=PositionSide.LONG,
            quantity=0.01,
            entry_price=50000.0,
            entry_timestamp=long_position.entry_timestamp,
            entry_commission=0.5,
            stop_loss=49000.0,
            take_profit=49000.0,
            leverage=2.0,
        )


def test_position_rejects_invalid_short_take_profit(short_position):
    with pytest.raises(ValueError, match="SHORT take_profit"):
        Position(
            side=PositionSide.SHORT,
            quantity=0.01,
            entry_price=50000.0,
            entry_timestamp=short_position.entry_timestamp,
            entry_commission=0.5,
            stop_loss=51000.0,
            take_profit=51000.0,
            leverage=2.0,
        )


def test_position_rejects_naive_timestamp():
    with pytest.raises(ValueError, match="timezone-aware"):
        Position(
            side=PositionSide.LONG,
            quantity=0.01,
            entry_price=50000.0,
            entry_timestamp=datetime(2026, 1, 1, 10, 0),
            entry_commission=0.5,
            stop_loss=49000.0,
            take_profit=52000.0,
            leverage=2.0,
        )


@pytest.mark.parametrize(
    "field_name, invalid_value, error_type",
    [
        ("quantity", 0, ValueError),
        ("quantity", -1, ValueError),
        ("entry_price", float("nan"), ValueError),
        ("stop_loss", 0, ValueError),
        ("leverage", -1, ValueError),
        ("quantity", True, TypeError),
        ("entry_price", "50000", TypeError),
    ],
)
def test_position_rejects_invalid_numeric_values(
    long_position,
    field_name,
    invalid_value,
    error_type,
):
    values = {
        "side": long_position.side,
        "quantity": long_position.quantity,
        "entry_price": long_position.entry_price,
        "entry_timestamp": long_position.entry_timestamp,
        "entry_commission": long_position.entry_commission,
        "stop_loss": long_position.stop_loss,
        "take_profit": long_position.take_profit,
        "leverage": long_position.leverage,
    }

    values[field_name] = invalid_value

    with pytest.raises(error_type):
        Position(**values)


@pytest.mark.parametrize(
    "field_name, invalid_value, error_type",
    [
        ("entry_commission", -1, ValueError),
        ("entry_commission", float("inf"), ValueError),
        ("entry_commission", True, TypeError),
        ("take_profit", float("nan"), ValueError),
        ("take_profit", "52000", TypeError),
    ],
)
def test_position_rejects_invalid_commission_and_take_profit(
    long_position,
    field_name,
    invalid_value,
    error_type,
):
    values = {
        "side": long_position.side,
        "quantity": long_position.quantity,
        "entry_price": long_position.entry_price,
        "entry_timestamp": long_position.entry_timestamp,
        "entry_commission": long_position.entry_commission,
        "stop_loss": long_position.stop_loss,
        "take_profit": long_position.take_profit,
        "leverage": long_position.leverage,
    }

    values[field_name] = invalid_value

    with pytest.raises(error_type):
        Position(**values)


@pytest.mark.parametrize(
    "invalid_price",
    [0, -1, float("nan"), float("inf"), True, "50000"],
)
def test_position_rejects_invalid_current_price(
    long_position,
    invalid_price,
):
    with pytest.raises((TypeError, ValueError)):
        long_position.calculate_unrealized_pnl(invalid_price)
