
from dataclasses import dataclass
from enum import Enum
from math import isfinite, isclose
from numbers import Real


def _is_finite(value: Real) -> bool:
    try:
        return isfinite(value)
    except OverflowError:
        return False

class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    MARKET = "market"


class OrderStatus(Enum):
    FILLED = "filled"
    REJECTED = "rejected"


@dataclass(frozen=True)
class Order:
    side: OrderSide
    order_type: OrderType
    quantity: float

    def __post_init__(self):

        if not isinstance(self.side, OrderSide):
            raise TypeError("side must be an OrderSide")

        if not isinstance(self.order_type, OrderType):
            raise TypeError("order_type must be an OrderType")

        if (
            isinstance(self.quantity, bool)
            or not isinstance(self.quantity, Real)
        ):
            raise TypeError("quantity must be numeric")

        if not _is_finite(self.quantity) or self.quantity <= 0:
            raise ValueError("quantity must be finite and positive")


@dataclass(frozen=True)
class ExecutionResult:
    order: Order
    status: OrderStatus
    requested_price: float
    executed_price: float | None
    commission: float
    slippage: float
    message: str | None = None

    def __post_init__(self):

        if not isinstance(self.order, Order):
            raise TypeError("order must be an Order instance")

        if not isinstance(self.status, OrderStatus):
            raise TypeError("status must be an OrderStatus")

        for field_name in ("requested_price", "commission", "slippage"):

            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be numeric")

            if not _is_finite(value):
                raise ValueError(f"{field_name} must be finite")

            if value < 0:
                raise ValueError(f"{field_name} cannot be negative")

        if self.requested_price <= 0:
            raise ValueError("requested_price must be positive")

        if self.executed_price is not None:

            if (
                isinstance(self.executed_price, bool)
                or not isinstance(self.executed_price, Real)
            ):
                raise TypeError("executed_price must be numeric or None")

            if (
                not _is_finite(self.executed_price)
                or self.executed_price <= 0
            ):
                raise ValueError(
                    "executed_price must be finite and positive"
                )

        if self.status == OrderStatus.FILLED:

            if self.executed_price is None:
                raise ValueError(
                    "A filled order must have an executed_price"
                )

            expected_slippage = (
                abs(self.executed_price - self.requested_price)
                * self.order.quantity
            )

            if not _is_finite(expected_slippage):
                raise ValueError("Calculated slippage must be finite")

            if not isclose(
                self.slippage,
                expected_slippage,
                rel_tol=1e-9,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "slippage must match the absolute price difference "
                    "multiplied by order quantity"
                )

        else:
            if self.executed_price is not None:
                raise ValueError(
                    "A rejected order cannot have an executed_price"
                )

            if self.commission != 0:
                raise ValueError(
                    "A rejected order cannot have a commission"
                )

            if self.slippage != 0:
                raise ValueError(
                    "A rejected order cannot have slippage"
                )

        if self.message is not None and not isinstance(self.message, str):
            raise TypeError("message must be a string or None")
