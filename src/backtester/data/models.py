
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class Bar:

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    def __post_init__(self):

        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")

        if (
            self.timestamp.tzinfo is None
            or self.timestamp.utcoffset() is None
        ):
            raise ValueError("timestamp must be timezone-aware")

        for field_name in ("open", "high", "low", "close", "volume"):

            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be numeric")

            if not isfinite(value):
                raise ValueError(f"{field_name} must be finite")

        if self.volume < 0:
            raise ValueError("volume cannot be negative")

        if self.high < max(self.open, self.close, self.low):
            raise ValueError("high is inconsistent with OHLC values")

        if self.low > min(self.open, self.close, self.high):
            raise ValueError("low is inconsistent with OHLC values")


@dataclass(frozen=True)
class MarketDataInfo:
    symbol: str
    exchange: str
    timeframe: str
    gap_count: int = 0
    missing_candles: int = 0
    irregular_intervals: int = 0
    total_bars: int = 0


    def __post_init__(self) -> None:

        string_fields = {
            "symbol": self.symbol,
            "exchange": self.exchange,
            "timeframe": self.timeframe,
        }

        for field_name, value in string_fields.items():

            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")

            if not value.strip():
                raise ValueError(f"{field_name} cannot be empty")

        integer_fields = (
            "gap_count",
            "missing_candles",
            "irregular_intervals",
            "total_bars",
        )

        for field_name in integer_fields:

            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")

            if value < 0:
                raise ValueError(
                    f"{field_name} cannot be negative"
                )


@dataclass(frozen=True)
class MarketDataRequest:
    """Describe a historical market data request."""

    symbol: str
    exchange: str
    timeframe: str
    start_time: datetime
    end_time: datetime

    def __post_init__(self) -> None:
        string_fields = {
            "symbol": self.symbol,
            "exchange": self.exchange,
            "timeframe": self.timeframe,
        }

        for field_name, value in string_fields.items():
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")

            if not value.strip():
                raise ValueError(f"{field_name} cannot be empty")

        for field_name in ("start_time", "end_time"):
            value = getattr(self, field_name)

            if not isinstance(value, datetime):
                raise TypeError(f"{field_name} must be a datetime")

            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(
                    f"{field_name} must be timezone-aware"
                )

        if self.start_time >= self.end_time:
            raise ValueError(
                "start_time must be earlier than end_time"
            )

