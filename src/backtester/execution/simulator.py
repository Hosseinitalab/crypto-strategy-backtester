
from math import isfinite
from numbers import Real

from backtester.execution.models import (
    Order,
    OrderStatus,
    ExecutionResult,
)


class ExecutionSimulator:

    def __init__(
        self,
        commission_rate: float = 0.001,
        slippage_rate: float = 0.001,
    ):
        self._validate_rate("commission_rate", commission_rate)
        self._validate_rate("slippage_rate", slippage_rate)

        self.commission_rate = commission_rate
        self.slippage_rate = slippage_rate

    @staticmethod
    def _validate_rate(name: str, value: float) -> None:

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be numeric")

        if not isfinite(value) or not 0 <= value < 1:
            raise ValueError(f"{name} must be between 0 and 1")

    def execute(
        self,
        order: Order,
        market_price: float,
    ) -> ExecutionResult:

        if not isinstance(order, Order):
            raise TypeError("order must be an Order instance")

        if isinstance(market_price, bool) or not isinstance(
            market_price, Real
        ):
            raise TypeError("market_price must be numeric")

        if not isfinite(market_price) or market_price <= 0:
            raise ValueError("market_price must be finite and positive")

        from backtester.core.signals import PositionSide

        if order.side == PositionSide.LONG:
            executed_price = market_price * (1 + self.slippage_rate)
        else:
            executed_price = market_price * (1 - self.slippage_rate)

        slippage = abs(executed_price - market_price) * order.quantity

        commission = (
            executed_price
            * order.quantity
            * self.commission_rate
        )

        return ExecutionResult(
            order=order,
            status=OrderStatus.FILLED,
            requested_price=market_price,
            executed_price=executed_price,
            commission=commission,
            slippage=slippage,
        )
