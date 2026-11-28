
from backtester.core.signals import (
    Signal,
    SignalType,
    PositionSide,
)
from backtester.execution.models import (
    Order,
    OrderSide,
    OrderType,
)


class OrderFactory:

    @staticmethod
    def create(
        signal: Signal,
        quantity: float,
    ) -> Order:

        if not isinstance(signal, Signal):
            raise TypeError("signal must be a Signal instance")

        if signal.signal_type != SignalType.ENTRY:
            raise ValueError(
                "Only ENTRY signals can create orders"
            )

        if signal.side == PositionSide.LONG:
            order_side = OrderSide.BUY
        elif signal.side == PositionSide.SHORT:
            order_side = OrderSide.SELL
        else:
            raise ValueError("Unsupported position side")

        return Order(
            side=order_side,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )
