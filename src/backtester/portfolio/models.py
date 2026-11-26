
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isclose, isfinite
from numbers import Real

from backtester.core.signals import PositionSide


@dataclass(frozen=True)
class Trade:
    side: PositionSide
    quantity: float

    entry_price: float
    exit_price: float

    entry_timestamp: datetime
    exit_timestamp: datetime

    entry_commission: float
    exit_commission: float

    leverage: float
    margin: float

    def __post_init__(self):
        if not isinstance(self.side, PositionSide):
            raise TypeError("side must be a PositionSide")

        for field_name in (
            "entry_timestamp",
            "exit_timestamp",
        ):
            timestamp = getattr(self, field_name)

            if not isinstance(timestamp, datetime):
                raise TypeError(
                    f"{field_name} must be a datetime"
                )

            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError(
                    f"{field_name} must be timezone-aware"
                )

        if self.exit_timestamp <= self.entry_timestamp:
            raise ValueError(
                "exit_timestamp must be later than entry_timestamp"
            )

        for field_name in (
            "quantity",
            "entry_price",
            "exit_price",
            "leverage",
            "margin",
        ):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{field_name} must be a real number"
                )

            if not isfinite(value) or value <= 0:
                raise ValueError(
                    f"{field_name} must be finite and greater than zero"
                )

        for field_name in (
            "entry_commission",
            "exit_commission",
        ):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{field_name} must be a real number"
                )

            if not isfinite(value) or value < 0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative"
                )

    @property
    def gross_pnl(self) -> float:
        if self.side == PositionSide.LONG:
            result = (self.exit_price - self.entry_price) * self.quantity
        else:
            result = (self.entry_price - self.exit_price) * self.quantity

        if not isfinite(result):
            raise ValueError(
                "gross_pnl calculation resulted in a non-finite value"
            )

        return result

    @property
    def net_pnl(self) -> float:
        result = (
            self.gross_pnl
            - self.entry_commission
            - self.exit_commission
        )

        if not isfinite(result):
            raise ValueError(
                "net_pnl calculation resulted in a non-finite value"
            )

        return result

    @property
    def duration(self) -> timedelta:
        return self.exit_timestamp - self.entry_timestamp


@dataclass(frozen=True)
class EquityPoint:
    timestamp: datetime

    balance: float
    equity: float

    used_margin: float
    free_margin: float

    unrealized_pnl: float

    def __post_init__(self):
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")

        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")

        for field_name in (
            "balance",
            "equity",
            "used_margin",
            "free_margin",
            "unrealized_pnl",
        ):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{field_name} must be a real number"
                )

            if not isfinite(value):
                raise ValueError(
                    f"{field_name} must be finite"
                )

        if self.used_margin < 0:
            raise ValueError("used_margin cannot be negative")

        expected_equity = self.balance + self.unrealized_pnl

        if not isfinite(expected_equity):
            raise ValueError(
                "balance + unrealized_pnl resulted in a non-finite value"
            )

        expected_free_margin = self.equity - self.used_margin

        if not isfinite(expected_free_margin):
            raise ValueError(
                "equity - used_margin resulted in a non-finite value"
            )

        if not isclose(
            self.equity,
            expected_equity,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "equity must equal balance + unrealized_pnl"
            )

        if not isclose(
            self.free_margin,
            expected_free_margin,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "free_margin must equal equity - used_margin"
            )
