
from math import isfinite
from numbers import Real

from backtester.execution.models import (
    Order,
    OrderSide,
    OrderType,
    OrderStatus,
    ExecutionResult,
)


def _is_finite(value: Real) -> bool:
    try:
        return isfinite(value)
    except OverflowError:
        return False


class ExecutionSimulator:

    def __init__(
        self,
        commission_rate: float = 0.001,
        slippage_rate: float = 0.001,
    ):
        self._validate_rate("commission_rate", commission_rate)
        self._validate_rate("slippage_rate", slippage_rate)

        self._commission_rate = float(commission_rate)
        self._slippage_rate = float(slippage_rate)

    def estimate_price(
        self,
        side: OrderSide,
        market_price: float,
    ) -> float:
        """Estimate execution price after applying slippage."""

        if not isinstance(side, OrderSide):
            raise TypeError("side must be an OrderSide")

        if isinstance(market_price, bool) or not isinstance(
            market_price, Real
        ):
            raise TypeError("market_price must be numeric")

        if not _is_finite(market_price) or market_price <= 0:
            raise ValueError(
                "market_price must be finite and positive"
            )

        if side == OrderSide.BUY:
            estimated_price = market_price * (1 + self.slippage_rate)
        else:
            estimated_price = market_price * (1 - self.slippage_rate)

        if not _is_finite(estimated_price) or estimated_price <= 0:
            raise ValueError(
                "Estimated execution price must be finite and positive"
            )

        return estimated_price

    def execute(
        self,
        order: Order,
        market_price: float,
    ) -> ExecutionResult:

        if not isinstance(order, Order):
            raise TypeError("order must be an Order instance")

        if order.order_type != OrderType.MARKET:
            raise ValueError("Only MARKET orders are supported")

        if isinstance(market_price, bool) or not isinstance(
            market_price, Real
        ):
            raise TypeError("market_price must be numeric")

        if not _is_finite(market_price) or market_price <= 0:
            raise ValueError("market_price must be finite and positive")

        executed_price = self.estimate_price(
            side=order.side,
            market_price=market_price,
        )

        slippage = abs(executed_price - market_price) * order.quantity

        commission = (
            executed_price
            * order.quantity
            * self.commission_rate
        )

        if not _is_finite(commission) or commission < 0:
            raise ValueError(
                "Calculated commission must be finite and non-negative"
            )
        
        if not _is_finite(slippage):
            raise ValueError("Calculated slippage must be finite")

        if not _is_finite(commission) or commission < 0:
            raise ValueError("Calculated commission must be finite and non-negative")

        return ExecutionResult(
            order=order,
            status=OrderStatus.FILLED,
            requested_price=market_price,
            executed_price=executed_price,
            commission=commission,
            slippage=slippage,
        )

    @staticmethod
    def _validate_rate(name: str, value: float) -> None:

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be numeric")

        if not _is_finite(value) or not 0 <= value < 1:
            raise ValueError(f"{name} must be between 0 and 1")

    @property
    def commission_rate(self) -> float:
        return self._commission_rate

    @property
    def slippage_rate(self) -> float:
        return self._slippage_rate
