
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from numbers import Real

from backtester.core.signals import PositionSide


@dataclass(frozen=True)
class Position:
    side: PositionSide
    quantity: float

    entry_price: float
    entry_timestamp: datetime
    entry_commission: float

    stop_loss: float
    take_profit: float | None

    leverage: float

    def __post_init__(self):
        if not isinstance(self.side, PositionSide):
            raise TypeError("side must be a PositionSide")

        if not isinstance(self.entry_timestamp, datetime):
            raise TypeError("entry_timestamp must be a datetime")

        if (
            self.entry_timestamp.tzinfo is None
            or self.entry_timestamp.utcoffset() is None
        ):
            raise ValueError("entry_timestamp must be timezone-aware")

        for field_name in (
            "quantity",
            "entry_price",
            "stop_loss",
            "leverage",
        ):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be a real number")

            if not isfinite(value) or value <= 0:
                raise ValueError(
                    f"{field_name} must be finite and greater than zero"
                )

        if self.take_profit is not None:
            if isinstance(self.take_profit, bool) or not isinstance(
                self.take_profit, Real
            ):
                raise TypeError("take_profit must be a real number or None")

            if not isfinite(self.take_profit) or self.take_profit <= 0:
                raise ValueError(
                    "take_profit must be finite and greater than zero"
                )

        if isinstance(self.entry_commission, bool) or not isinstance(
            self.entry_commission, Real
        ):
            raise TypeError("entry_commission must be a real number")

        if (
            not isfinite(self.entry_commission)
            or self.entry_commission < 0
        ):
            raise ValueError(
                "entry_commission must be finite and non-negative"
            )

        if self.side == PositionSide.LONG:
            if self.stop_loss >= self.entry_price:
                raise ValueError(
                    "LONG stop_loss must be below entry_price"
                )

            if (
                self.take_profit is not None
                and self.take_profit <= self.entry_price
            ):
                raise ValueError(
                    "LONG take_profit must be above entry_price"
                )

        elif self.side == PositionSide.SHORT:
            if self.stop_loss <= self.entry_price:
                raise ValueError(
                    "SHORT stop_loss must be above entry_price"
                )

            if (
                self.take_profit is not None
                and self.take_profit >= self.entry_price
            ):
                raise ValueError(
                    "SHORT take_profit must be below entry_price"
                )

    @staticmethod
    def _validate_finite_result(value: float, name: str) -> float:
        if not isfinite(value):
            raise ValueError(
                f"{name} calculation resulted in a non-finite value"
            )

        return value

    @property
    def notional_value(self) -> float:
        result = self.quantity * self.entry_price

        return self._validate_finite_result(
            result, "Notional value"
        )

    @property
    def margin(self) -> float:
        result = self.notional_value / self.leverage

        return self._validate_finite_result(
            result, "Margin"
        )

    def calculate_unrealized_pnl(self, current_price: float) -> float:
        if isinstance(current_price, bool) or not isinstance(
            current_price, Real
        ):
            raise TypeError("current_price must be a real number")

        if not isfinite(current_price) or current_price <= 0:
            raise ValueError(
                "current_price must be finite and greater than zero"
            )

        if self.side == PositionSide.LONG:
            result = (current_price - self.entry_price) * self.quantity
        else:
            result = (self.entry_price - current_price) * self.quantity

        return self._validate_finite_result(
            result, "Unrealized PnL"
        )
