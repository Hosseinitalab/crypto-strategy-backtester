
import pytest
from dataclasses import FrozenInstanceError

from backtester.execution.models import (
    Order,
    OrderSide,
    OrderType,
    OrderStatus,
    ExecutionResult,
)


@pytest.fixture
def order():
    return Order(
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=2.0,
    )


class TestOrder:

    def test_valid_order_creation(self, order):
        assert order.side == OrderSide.BUY
        assert order.order_type == OrderType.MARKET
        assert order.quantity == 2.0

    def test_order_is_immutable(self, order):
        with pytest.raises(FrozenInstanceError):
            order.quantity = 5.0

    @pytest.mark.parametrize(
        "side",
        [OrderSide.BUY, OrderSide.SELL],
    )
    def test_valid_order_sides(self, side):
        order = Order(
            side=side,
            order_type=OrderType.MARKET,
            quantity=1.0,
        )
        assert order.side == side

    @pytest.mark.parametrize(
        "quantity",
        [0, -1, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_order_quantity(self, quantity):
        with pytest.raises(ValueError):
            Order(
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=quantity,
            )

    @pytest.mark.parametrize(
        "quantity",
        [True, "2", None],
    )
    def test_non_numeric_order_quantity(self, quantity):
        with pytest.raises(TypeError):
            Order(
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=quantity,
            )

    def test_extremely_large_quantity(self):
        with pytest.raises(ValueError, match="finite"):
            Order(
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=10**1000,
            )

    def test_invalid_order_side(self):
        with pytest.raises(TypeError, match="OrderSide"):
            Order(
                side="buy",
                order_type=OrderType.MARKET,
                quantity=1.0,
            )

    def test_invalid_order_type(self):
        with pytest.raises(TypeError, match="OrderType"):
            Order(
                side=OrderSide.BUY,
                order_type="market",
                quantity=1.0,
            )


class TestExecutionResult:

    def test_valid_filled_execution_result(self, order):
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

    def test_valid_rejected_execution_result(self, order):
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

    def test_execution_result_is_immutable(self, order):
        result = ExecutionResult(
            order=order,
            status=OrderStatus.FILLED,
            requested_price=100.0,
            executed_price=100.2,
            commission=0.2,
            slippage=0.4,
        )

        with pytest.raises(FrozenInstanceError):
            result.executed_price = 101.0

    def test_filled_order_requires_executed_price(self, order):
        with pytest.raises(ValueError, match="executed_price"):
            ExecutionResult(
                order=order,
                status=OrderStatus.FILLED,
                requested_price=100.0,
                executed_price=None,
                commission=0.0,
                slippage=0.0,
            )

    def test_rejected_order_cannot_have_executed_price(self, order):
        with pytest.raises(ValueError, match="cannot have an executed_price"):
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
    def test_negative_execution_values_are_rejected(
        self, order, field_name
    ):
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

    def test_non_positive_requested_price_is_rejected(self, order):
        with pytest.raises(ValueError, match="requested_price"):
            ExecutionResult(
                order=order,
                status=OrderStatus.FILLED,
                requested_price=0,
                executed_price=100.0,
                commission=0.0,
                slippage=0.0,
            )

    def test_invalid_execution_status(self, order):
        with pytest.raises(TypeError, match="OrderStatus"):
            ExecutionResult(
                order=order,
                status="filled",
                requested_price=100.0,
                executed_price=100.0,
                commission=0.0,
                slippage=0.0,
            )

    def test_rejected_order_with_commission_is_rejected(self):
        order = Order(
            side=OrderSide.BUY,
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

    def test_rejected_order_with_slippage_is_rejected(self):
        order = Order(
            side=OrderSide.BUY,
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

    def test_inconsistent_slippage_is_rejected(self, order):
        with pytest.raises(ValueError, match="slippage"):
            ExecutionResult(
                order=order,
                status=OrderStatus.FILLED,
                requested_price=100.0,
                executed_price=100.2,
                commission=0.2,
                slippage=0.2,
            )

    @pytest.mark.parametrize(
        "field_name",
        ["requested_price", "executed_price", "commission", "slippage"],
    )
    @pytest.mark.parametrize(
        "value",
        [float("inf"), float("-inf"), float("nan")],
    )
    def test_non_finite_values_are_rejected(
        self, order, field_name, value
    ):
        values = {
            "order": order,
            "status": OrderStatus.FILLED,
            "requested_price": 100.0,
            "executed_price": 100.0,
            "commission": 0.0,
            "slippage": 0.0,
        }
        values[field_name] = value

        with pytest.raises(ValueError):
            ExecutionResult(**values)

    @pytest.mark.parametrize(
        "field_name",
        ["requested_price", "executed_price", "commission", "slippage"],
    )
    def test_extremely_large_values_are_rejected(
        self, order, field_name
    ):
        values = {
            "order": order,
            "status": OrderStatus.FILLED,
            "requested_price": 100.0,
            "executed_price": 100.0,
            "commission": 0.0,
            "slippage": 0.0,
        }
        values[field_name] = 10**1000

        with pytest.raises(ValueError):
            ExecutionResult(**values)
