
from backtester.execution.models import (
    Order,
    OrderSide,
    OrderType,
)


class OrderFactory:
    """Create validated orders."""

    @staticmethod
    def create(
        side: OrderSide,
        quantity: float,
        order_type: OrderType = OrderType.MARKET,
    ) -> Order:
        return Order(
            side=side,
            order_type=order_type,
            quantity=quantity,
        )
