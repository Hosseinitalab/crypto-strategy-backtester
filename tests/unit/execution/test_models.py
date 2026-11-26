
import pytest

from backtester.core.signals import PositionSide
from backtester.execution.models import (
    Order,
    OrderType,
    OrderStatus,
    ExecutionResult,
)


@pytest.fixture
def order():
    return Order(
        side=PositionSide.LONG,
        order_type=OrderType.MARKET,
        quantity=2.0,
    )


def test_valid_order_creation(order):
    assert order.side == PositionSide.LONG
    assert order.order_type == OrderType.MARKET
    assert order.quantity == 2.0


def test_order_is_immutable(order):
    with pytest.raises(AttributeError):
        order.quantity = 5.0


@pytest.mark.parametrize("quantity", [0, -1, float("inf"), float("nan")])
def test_invalid_order_quantity(quantity):
    with pytest.raises(ValueError):
        Order(
            side=PositionSide.LONG,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )


@pytest.mark.parametrize("quantity", [True, "2", None])
def test_non_numeric_order_quantity(quantity):
    with pytest.raises(TypeError):
        Order(
            side=PositionSide.LONG,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )


def test_invalid_order_side():
    with pytest.raises(TypeError):
        Order(
            side="long",
            order_type=OrderType.MARKET,
            quantity=1.0,
        )


def test_invalid_order_type():
    with pytest.raises(TypeError):
        Order(
            side=PositionSide.LONG,
            order_type="market",
            quantity=1.0,
        )


def test_valid_filled_execution_result(order):
    result = ExecutionResult(
        order=order,
        status=OrderStatus.FILLED,
        requested_price=100.0,
        executed_price=100.2,
        commission=0.2,
        slippage=0.4,
    )

    assert result.status == OrderStatus.FILLED
    assert result.requested_price == 100.0
    assert result.executed_price == 100.2
    assert result.commission == 0.2
    assert result.slippage == 0.4


def test_valid_rejected_execution_result(order):
    result = ExecutionResult(
        order=order,
        status=OrderStatus.REJECTED,
        requested_price=100.0,
        executed_price=None,
        commission=0.0,
        slippage=0.0,
        message="Insufficient liquidity",
    )

    assert result.status == OrderStatus.REJECTED
    assert result.executed_price is None
    assert result.message == "Insufficient liquidity"


def test_filled_order_requires_executed_price(order):
    with pytest.raises(ValueError):
        ExecutionResult(
            order=order,
            status=OrderStatus.FILLED,
            requested_price=100.0,
            executed_price=None,
            commission=0.0,
            slippage=0.0,
        )


def test_rejected_order_cannot_have_executed_price(order):
    with pytest.raises(ValueError):
        ExecutionResult(
            order=order,
            status=OrderStatus.REJECTED,
            requested_price=100.0,
            executed_price=100.0,
            commission=0.0,
            slippage=0.0,
        )


@pytest.mark.parametrize(
    "field_name",
    ["requested_price", "commission", "slippage"],
)
def test_negative_execution_values_are_rejected(order, field_name):
    values = {
        "order": order,
        "status": OrderStatus.FILLED,
        "requested_price": 100.0,
        "executed_price": 100.0,
        "commission": 0.0,
        "slippage": 0.0,
    }
    values[field_name] = -1.0

    with pytest.raises(ValueError):
        ExecutionResult(**values)


def test_non_positive_requested_price_is_rejected(order):
    with pytest.raises(ValueError):
        ExecutionResult(
            order=order,
            status=OrderStatus.FILLED,
            requested_price=0,
            executed_price=100.0,
            commission=0.0,
            slippage=0.0,
        )


def test_invalid_execution_status(order):
    with pytest.raises(TypeError):
        ExecutionResult(
            order=order,
            status="filled",
            requested_price=100.0,
            executed_price=100.0,
            commission=0.0,
            slippage=0.0,
        )


def test_rejected_order_with_commission_is_rejected():
    order = Order(
        side=PositionSide.LONG,
        order_type=OrderType.MARKET,
        quantity=1.0,
    )

    with pytest.raises(
        ValueError,
        match="A rejected order cannot have a commission",
    ):
        ExecutionResult(
            order=order,
            status=OrderStatus.REJECTED,
            requested_price=100.0,
            executed_price=None,
            commission=1.0,
            slippage=0.0,
        )


def test_rejected_order_with_slippage_is_rejected():
    order = Order(
        side=PositionSide.LONG,
        order_type=OrderType.MARKET,
        quantity=1.0,
    )

    with pytest.raises(
        ValueError,
        match="A rejected order cannot have slippage",
    ):
        ExecutionResult(
            order=order,
            status=OrderStatus.REJECTED,
            requested_price=100.0,
            executed_price=None,
            commission=0.0,
            slippage=1.0,
        )


def test_inconsistent_slippage_is_rejected(order):
    with pytest.raises(ValueError):
        ExecutionResult(
            order=order,
            status=OrderStatus.FILLED,
            requested_price=100.0,
            executed_price=100.2,
            commission=0.2,
            slippage=0.2,
        )


