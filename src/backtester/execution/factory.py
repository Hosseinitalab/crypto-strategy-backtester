
from backtester.core.signals import Signal, SignalType
from backtester.execution.models import Order, OrderType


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

        return Order(
            side=signal.side,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )
