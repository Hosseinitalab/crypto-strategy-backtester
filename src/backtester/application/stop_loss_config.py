
from dataclasses import dataclass
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class FixedPercentageStopLossConfig:
    stop_loss_percentage: float = 0.02

    def __post_init__(self) -> None:
        value = self.stop_loss_percentage

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("stop_loss_percentage must be numeric")

        if not isfinite(value) or not 0 < value < 1:
            raise ValueError(
                "stop_loss_percentage must be between 0 and 1"
            )


@dataclass(frozen=True)
class ATRStopLossConfig:
    period: int = 14
    multiplier: float = 2.0

    def __post_init__(self) -> None:
        if isinstance(self.period, bool) or not isinstance(self.period, int):
            raise TypeError("period must be an integer")

        if self.period <= 0:
            raise ValueError("period must be positive")

        if isinstance(self.multiplier, bool) or not isinstance(
            self.multiplier, Real
        ):
            raise TypeError("multiplier must be numeric")

        if not isfinite(self.multiplier) or self.multiplier <= 0:
            raise ValueError("multiplier must be finite and positive")
