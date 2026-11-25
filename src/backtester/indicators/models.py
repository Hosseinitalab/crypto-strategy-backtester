
from dataclasses import dataclass, fields
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class IndicatorOutput:
    """Base class for all indicator outputs."""

    def __post_init__(self):

        for field in fields(self):

            value = getattr(self, field.name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{field.name} must be a real number"
                )

            if not isfinite(value):
                raise ValueError(
                    f"{field.name} must be finite"
                )


@dataclass(frozen=True)
class SingleValueOutput(IndicatorOutput):
    value: float


@dataclass(frozen=True)
class BollingerBandsOutput(IndicatorOutput):
    middle: float
    upper: float
    lower: float


@dataclass(frozen=True)
class DonchianOutput(IndicatorOutput):
    middle: float
    upper: float
    lower: float


@dataclass(frozen=True)
class MACDOutput(IndicatorOutput):
    macd: float
    signal: float
    histogram: float
