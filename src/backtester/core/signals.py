from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from math import isfinite
from numbers import Real


def _is_finite(value: Real) -> bool:
    try:
        return isfinite(value)
    except OverflowError:
        return False


class SignalType(Enum):
    ENTRY = "entry"
    EXIT = "exit"


class PositionSide(Enum):
    LONG = "long"
    SHORT = "short"


@dataclass(frozen=True)
class Signal:
    signal_type: SignalType
    side: PositionSide
    timestamp: datetime
    price: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None

    def __post_init__(self):
        if not isinstance(self.signal_type, SignalType):
            raise TypeError("signal_type must be a SignalType")

        if not isinstance(self.side, PositionSide):
            raise TypeError("side must be a PositionSide")

        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")

        if (
            self.timestamp.tzinfo is None
            or self.timestamp.utcoffset() is None
        ):
            raise ValueError("timestamp must be timezone-aware")

        for field_name in ("price", "stop_loss", "take_profit"):
            value = getattr(self, field_name)

            if value is None:
                continue

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be a real number or None")

            if not _is_finite(value):
                raise ValueError(f"{field_name} must be finite")

            if value <= 0:
                raise ValueError(f"{field_name} must be greater than zero")
