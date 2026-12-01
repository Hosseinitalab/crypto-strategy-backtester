
from datetime import timedelta


class TimeframeConverter:
    """Convert exchange timeframe strings into fixed durations."""

    _TIMEFRAME_MAP = {
        "1s": timedelta(seconds=1),
        "1m": timedelta(minutes=1),
        "3m": timedelta(minutes=3),
        "5m": timedelta(minutes=5),
        "15m": timedelta(minutes=15),
        "30m": timedelta(minutes=30),
        "1h": timedelta(hours=1),
        "2h": timedelta(hours=2),
        "4h": timedelta(hours=4),
        "6h": timedelta(hours=6),
        "8h": timedelta(hours=8),
        "12h": timedelta(hours=12),
        "1d": timedelta(days=1),
        "3d": timedelta(days=3),
        "1w": timedelta(weeks=1),
    }

    @classmethod
    def to_duration(cls, timeframe: str) -> timedelta:
        if not isinstance(timeframe, str):
            raise TypeError("timeframe must be a string")

        if not timeframe:
            raise ValueError("timeframe cannot be empty")

        try:
            return cls._TIMEFRAME_MAP[timeframe]
        except KeyError:
            if timeframe == "1M":
                raise ValueError(
                    "Monthly timeframe '1M' is not supported "
                    "because its duration is variable"
                ) from None

            raise ValueError(
                f"Unsupported timeframe: {timeframe}"
            ) from None
