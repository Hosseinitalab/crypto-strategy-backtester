
from dataclasses import dataclass


@dataclass(frozen=True)
class MovingAverageCrossoverConfig:
    fast_period: int = 20
    slow_period: int = 50
    source: str = "close"

    def __post_init__(self) -> None:
        if self.fast_period <= 0:
            raise ValueError("fast_period must be positive")

        if self.slow_period <= 0:
            raise ValueError("slow_period must be positive")

        if self.fast_period >= self.slow_period:
            raise ValueError(
                "fast_period must be smaller than slow_period"
            )

        if self.source not in ("open", "high", "low", "close"):
            raise ValueError("Invalid price source")


@dataclass(frozen=True)
class RSIThresholdCrossoverConfig:
    period: int = 14
    source: str = "close"
    oversold_level: float = 30.0
    overbought_level: float = 70.0

    def __post_init__(self) -> None:
        if self.period <= 0:
            raise ValueError("period must be positive")

        if self.source not in ("open", "high", "low", "close"):
            raise ValueError("Invalid price source")

        if not 0 <= self.oversold_level < self.overbought_level <= 100:
            raise ValueError(
                "Thresholds must satisfy: "
                "0 <= oversold_level < overbought_level <= 100"
            )
