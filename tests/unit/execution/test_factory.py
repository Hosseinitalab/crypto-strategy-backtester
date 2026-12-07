
from datetime import datetime, timezone

import pytest
from backtester.execution.factory import OrderFactory
from backtester.execution.models import (
    OrderSide,
    OrderType,
)


@pytest.fixture
def timestamp():
    return datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("side", "expected_side"),
    [
        (OrderSide.BUY, OrderSide.BUY),
        (OrderSide.SELL, OrderSide.SELL),
    ],
)
def test_create_order(side, expected_side):
    order = OrderFactory.create(
        side=side,
        quantity=2.0,
    )

    assert order.side == expected_side
    assert order.quantity == 2.0
    assert order.order_type == OrderType.MARKET


@pytest.mark.parametrize(
    "quantity",
    [0, -1, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_quantity(quantity):
    with pytest.raises(ValueError):
        OrderFactory.create(
            side=OrderSide.BUY,
            quantity=quantity,
        )


@pytest.mark.parametrize(
    "side",
    ["BUY", "SELL", None, 1],
)
def test_invalid_order_side(side):
    with pytest.raises((TypeError, ValueError)):
        OrderFactory.create(
            side=side,
            quantity=2.0,
        )


@pytest.mark.parametrize(
    "quantity",
    [True, "2", None],
)
def test_non_numeric_quantity(quantity):
    with pytest.raises(TypeError):
        OrderFactory.create(
            side=OrderSide.BUY,
            quantity=quantity,
        )
