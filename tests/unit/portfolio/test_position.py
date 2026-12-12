
from datetime import datetime, timezone
from dataclasses import replace

import pytest

from backtester.core.signals import PositionSide
from backtester.portfolio.position import Position


@pytest.fixture
def long_position():
    entry_timestamp = datetime(
        2026, 1, 1, 10, 0, tzinfo=timezone.utc
    )

    return Position(
        side=PositionSide.LONG,
        quantity=0.01,
        entry_price=50000.0,
        entry_timestamp=entry_timestamp,
        entry_signal_timestamp=entry_timestamp,
        entry_requested_price=50000.0,
        entry_slippage=0.0,
        entry_commission=0.5,
        stop_loss=49000.0,
        take_profit=52000.0,
        leverage=2.0,
    )


@pytest.fixture
def short_position():
    entry_timestamp = datetime(
        2026, 1, 1, 10, 0, tzinfo=timezone.utc
    )

    return Position(
        side=PositionSide.SHORT,
        quantity=0.01,
        entry_price=50000.0,
        entry_timestamp=entry_timestamp,
        entry_signal_timestamp=entry_timestamp,
        entry_requested_price=50000.0,
        entry_slippage=0.0,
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
        entry_signal_timestamp=long_position.entry_signal_timestamp,
        entry_requested_price=long_position.entry_requested_price,
        entry_slippage=long_position.entry_slippage,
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
            entry_signal_timestamp=long_position.entry_signal_timestamp,
            entry_requested_price=50000.0,
            entry_slippage=0.0,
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
            entry_signal_timestamp=short_position.entry_signal_timestamp,
            entry_requested_price=50000.0,
            entry_slippage=0.0,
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
            entry_signal_timestamp=long_position.entry_signal_timestamp,
            entry_requested_price=50000.0,
            entry_slippage=0.0,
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
            entry_signal_timestamp=short_position.entry_signal_timestamp,
            entry_requested_price=50000.0,
            entry_slippage=0.0,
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
            entry_signal_timestamp=datetime(2026, 1, 1, 10, 0),
            entry_requested_price=50000.0,
            entry_slippage=0.0,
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
        ("leverage", 0.5, ValueError),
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
        "entry_signal_timestamp": long_position.entry_signal_timestamp,
        "entry_requested_price": long_position.entry_requested_price,
        "entry_slippage": long_position.entry_slippage,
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
        "entry_signal_timestamp": long_position.entry_signal_timestamp,
        "entry_requested_price": long_position.entry_requested_price,
        "entry_slippage": long_position.entry_slippage,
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


def test_position_rejects_leverage_below_one(long_position):
    values = {
        "side": long_position.side,
        "quantity": long_position.quantity,
        "entry_price": long_position.entry_price,
        "entry_timestamp": long_position.entry_timestamp,
        "entry_commission": long_position.entry_commission,
        "stop_loss": long_position.stop_loss,
        "take_profit": long_position.take_profit,
        "leverage": 0.5,
        "entry_signal_timestamp": long_position.entry_signal_timestamp,
        "entry_requested_price": long_position.entry_requested_price,
        "entry_slippage": long_position.entry_slippage,
    }

    with pytest.raises(
        ValueError,
        match="leverage must be greater than or equal to 1",
    ):
        Position(**values)


def test_position_notional_value_overflow():
    position = Position(
        side=PositionSide.LONG,
        quantity=1e308,
        entry_price=1e308,
        entry_timestamp=datetime(
            2026, 1, 1, 10, 0, tzinfo=timezone.utc
        ),
        entry_signal_timestamp=datetime(
            2026, 1, 1, 10, 0, tzinfo=timezone.utc
        ),
        entry_requested_price=1e308,
        entry_slippage=0.0,
        entry_commission=0.5,
        stop_loss=1e307,
        take_profit=1.1e308,
        leverage=2.0,
    )

    with pytest.raises(
        ValueError,
        match="Notional value calculation resulted in a non-finite value",
    ):
        _ = position.notional_value


def test_position_unrealized_pnl_overflow():
    position = Position(
        side=PositionSide.LONG,
        quantity=1e308,
        entry_price=1e308,
        entry_timestamp=datetime(
            2026, 1, 1, 10, 0, tzinfo=timezone.utc
        ),
        entry_signal_timestamp=datetime(
            2026, 1, 1, 10, 0, tzinfo=timezone.utc
        ),
        entry_requested_price=1e308,
        entry_slippage=0.0,
        entry_commission=0.5,
        stop_loss=1e307,
        take_profit=1.1e308,
        leverage=2.0,
    )

    with pytest.raises(
        ValueError,
        match="Unrealized PnL calculation resulted in a non-finite value",
    ):
        position.calculate_unrealized_pnl(1e307)


def test_long_liquidation_price(long_position):
    price = long_position.calculate_liquidation_price(
        maintenance_margin_rate=0.005,
        liquidation_fee_rate=0.001,
    )

    expected = (
        50000 * (1 - 1 / 2)
    ) / (1 - 0.005 - 0.001)

    assert price == pytest.approx(expected)


def test_short_liquidation_price(short_position):
    price = short_position.calculate_liquidation_price(
        maintenance_margin_rate=0.005,
        liquidation_fee_rate=0.001,
    )

    expected = (
        50000 * (1 + 1 / 2)
    ) / (1 + 0.005 + 0.001)

    assert price == pytest.approx(expected)


def test_liquidation_price_with_leverage_one(long_position):
    values = {
        "side": long_position.side,
        "quantity": long_position.quantity,
        "entry_price": long_position.entry_price,
        "entry_timestamp": long_position.entry_timestamp,
        "entry_signal_timestamp": long_position.entry_signal_timestamp,
        "entry_requested_price": long_position.entry_requested_price,
        "entry_slippage": long_position.entry_slippage,
        "entry_commission": long_position.entry_commission,
        "stop_loss": long_position.stop_loss,
        "take_profit": long_position.take_profit,
        "leverage": 1.0,
    }

    position = Position(**values)

    assert position.calculate_liquidation_price(
        0.005, 0.001
    ) is None


@pytest.mark.parametrize(
    "maintenance_rate, fee_rate",
    [
        (-0.01, 0.001),
        (0.005, -0.001),
        (float("nan"), 0.001),
        (0.005, float("inf")),
        (0.5, 0.5),
        (True, 0.001),
        (0.005, "0.001"),
    ],
)
def test_liquidation_price_rejects_invalid_rates(
    long_position,
    maintenance_rate,
    fee_rate,
):
    with pytest.raises((TypeError, ValueError)):
        long_position.calculate_liquidation_price(
            maintenance_rate,
            fee_rate,
        )


def test_short_liquidation_price_with_leverage_one(short_position):
    position = replace(short_position, leverage=1.0)

    liquidation_price = position.calculate_liquidation_price(
        maintenance_margin_rate=0.0,
        liquidation_fee_rate=0.0,
    )

    assert liquidation_price == pytest.approx(100000.0)