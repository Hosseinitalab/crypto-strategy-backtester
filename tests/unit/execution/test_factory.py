
from datetime import datetime, timezone

import pytest

from backtester.core.signals import Signal, SignalType, PositionSide
from backtester.execution.factory import OrderFactory
from backtester.execution.models import (
    Order,
    OrderSide,
    OrderType,
)


@pytest.fixture
def timestamp():
    return datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("position_side", "expected_order_side"),
    [
        (PositionSide.LONG, OrderSide.BUY),
        (PositionSide.SHORT, OrderSide.SELL),
    ],
)
def test_create_entry_order(
    timestamp,
    position_side,
    expected_order_side,
):
    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=position_side,
        timestamp=timestamp,
        price=100.0,
    )

    order = OrderFactory.create(
        signal=signal,
        quantity=2.0,
    )

    assert isinstance(order, Order)
    assert order.side == expected_order_side
    assert order.order_type == OrderType.MARKET
    assert order.quantity == 2.0


def test_exit_signal_cannot_create_order(timestamp):
    signal = Signal(
        signal_type=SignalType.EXIT,
        side=PositionSide.LONG,
        timestamp=timestamp,
        price=100.0,
    )

    with pytest.raises(ValueError):
        OrderFactory.create(signal=signal, quantity=2.0)


def test_invalid_signal_type():
    with pytest.raises(TypeError):
        OrderFactory.create(
            signal="invalid",
            quantity=2.0,
        )


@pytest.mark.parametrize(
    "quantity",
    [0, -1, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_quantity(timestamp, quantity):
    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=timestamp,
        price=100.0,
    )

    with pytest.raises(ValueError):
        OrderFactory.create(
            signal=signal,
            quantity=quantity,
        )


@pytest.mark.parametrize(
    "quantity",
    [True, "2", None],
)
def test_non_numeric_quantity(timestamp, quantity):
    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=timestamp,
        price=100.0,
    )

    with pytest.raises(TypeError):
        OrderFactory.create(
            signal=signal,
            quantity=quantity,
        )
