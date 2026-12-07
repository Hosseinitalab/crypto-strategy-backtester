import math
from numbers import Real
from collections.abc import Mapping

from backtester.core.signals import PositionSide
from backtester.indicators.models import IndicatorOutput, SingleValueOutput
from backtester.risk.base import BaseStopLossProvider


def _is_finite(value: int | float) -> bool:
    """Return False when a numeric value is not finite or overflows."""
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class FixedPercentageStopLossProvider(BaseStopLossProvider):
    """Calculate Stop Loss using a fixed percentage of entry price."""

    def __init__(self, stop_loss_percentage: float = 0.02) -> None:
        if (
            isinstance(stop_loss_percentage, bool)
            or not isinstance(stop_loss_percentage, (int, float))
            or not _is_finite(stop_loss_percentage)
            or not 0 < stop_loss_percentage < 1
        ):
            raise ValueError(
                "stop_loss_percentage must be a finite number "
                "between 0 and 1 (exclusive)."
            )

        self._stop_loss_percentage = float(stop_loss_percentage)

    @property
    def stop_loss_percentage(self) -> float:
        return self._stop_loss_percentage

    def calculate(
        self,
        side: PositionSide,
        reference_entry_price: float,
        indicators: Mapping[str, IndicatorOutput | None],
    ) -> float:
        if not isinstance(side, PositionSide):
            raise TypeError("side must be a PositionSide.")

        if (
            isinstance(reference_entry_price, bool)
            or not isinstance(reference_entry_price, (int, float))
            or not _is_finite(reference_entry_price)
            or reference_entry_price <= 0
        ):
            raise ValueError(
                "reference_entry_price must be a finite positive number."
            )

        if side == PositionSide.LONG:
            stop_loss = (
                reference_entry_price * (1 - self._stop_loss_percentage)
            )
        else:
            stop_loss = (
                reference_entry_price * (1 + self._stop_loss_percentage)
            )

        if not _is_finite(stop_loss) or stop_loss <= 0:
            raise ValueError("Calculated Stop Loss must be finite and positive.")

        return stop_loss


class ATRStopLossProvider(BaseStopLossProvider):
    """Calculate Stop Loss using ATR and a configurable multiplier."""

    def __init__(
        self,
        atr_indicator_name: str = "atr",
        multiplier: float = 2.0,
    ) -> None:
        if not isinstance(atr_indicator_name, str) or not atr_indicator_name.strip():
            raise ValueError("atr_indicator_name must be a non-empty string.")

        if (
            isinstance(multiplier, bool)
            or not isinstance(multiplier, (int, float))
            or not _is_finite(multiplier)
            or multiplier <= 0
        ):
            raise ValueError("multiplier must be a finite positive number.")

        self._atr_indicator_name = atr_indicator_name
        self._multiplier = float(multiplier)

    @property
    def atr_indicator_name(self) -> str:
        return self._atr_indicator_name

    @property
    def multiplier(self) -> float:
        return self._multiplier

    def calculate(
        self,
        side: PositionSide,
        reference_entry_price: float,
        indicators: Mapping[str, IndicatorOutput | None],
    ) -> float:
        if not isinstance(side, PositionSide):
            raise TypeError("side must be a PositionSide.")

        if (
            isinstance(reference_entry_price, bool)
            or not isinstance(reference_entry_price, (int, float))
            or not _is_finite(reference_entry_price)
            or reference_entry_price <= 0
        ):
            raise ValueError(
                "reference_entry_price must be a finite positive number."
            )

        if not isinstance(indicators, Mapping):
            raise TypeError("indicators must be a mapping.")

        if self._atr_indicator_name not in indicators:
            raise KeyError(
                f"ATR indicator '{self._atr_indicator_name}' was not found."
            )

        atr_output = indicators[self._atr_indicator_name]

        if not isinstance(atr_output, SingleValueOutput):
            raise TypeError(
                f"Indicator '{self._atr_indicator_name}' "
                "must contain a SingleValueOutput."
            )

        atr_value = atr_output.value

        if (
            isinstance(atr_value, bool)
            or not isinstance(atr_value, Real)
            or not _is_finite(atr_value)
            or atr_value <= 0
        ):
            raise ValueError(
                "ATR value must be a finite positive number."
            )

        distance = atr_value * self._multiplier

        if not _is_finite(distance):
            raise ValueError("Calculated Stop Loss distance must be finite.")

        if side == PositionSide.LONG:
            stop_loss = reference_entry_price - distance
        else:
            stop_loss = reference_entry_price + distance

        if not _is_finite(stop_loss) or stop_loss <= 0:
            raise ValueError("Calculated Stop Loss must be finite and positive.")

        return stop_loss
