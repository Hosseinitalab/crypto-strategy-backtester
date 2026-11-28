
from collections.abc import Mapping
from math import isfinite
from numbers import Real
from types import MappingProxyType

from backtester.core.signals import Signal, SignalType, PositionSide
from backtester.data.models import Bar
from backtester.indicators.models import (
    IndicatorOutput,
    SingleValueOutput,
)
from backtester.strategies.base import BaseStrategy


class RSIThresholdCrossoverStrategy(BaseStrategy):

    RSI_KEY = "rsi"

    def __init__(
        self,
        oversold_level: float = 30.0,
        overbought_level: float = 70.0,
    ) -> None:
        self._validate_thresholds(oversold_level, overbought_level)

        self._oversold_level = float(oversold_level)
        self._overbought_level = float(overbought_level)

        self.reset()

    @staticmethod
    def _validate_thresholds(
        oversold_level: float,
        overbought_level: float,
    ) -> None:
        thresholds = {
            "oversold_level": oversold_level,
            "overbought_level": overbought_level,
        }

        for field_name, value in thresholds.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be numeric")

            try:
                finite = isfinite(value)
            except OverflowError:
                finite = False

            if not finite:
                raise ValueError(f"{field_name} must be finite")

            if not 0 <= value <= 100:
                raise ValueError(
                    f"{field_name} must be between 0 and 100"
                )

        if oversold_level >= overbought_level:
            raise ValueError(
                "oversold_level must be less than overbought_level"
            )

    @property
    def parameters(self) -> Mapping[str, object]:
        return MappingProxyType({
            "oversold_level": self._oversold_level,
            "overbought_level": self._overbought_level,
        })

    def on_bar(
        self,
        bar: Bar,
        indicators: Mapping[str, IndicatorOutput | None],
    ) -> Signal | None:

        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar instance")

        if not isinstance(indicators, Mapping):
            raise TypeError("indicators must be a Mapping")

        if self.RSI_KEY not in indicators:
            raise KeyError(f"Missing indicator: {self.RSI_KEY}")

        rsi_output = indicators[self.RSI_KEY]

        if rsi_output is None:
            self.reset()
            return None

        if not isinstance(rsi_output, SingleValueOutput):
            raise TypeError("rsi must be a SingleValueOutput")

        current_rsi = rsi_output.value

        if not 0 <= current_rsi <= 100:
            raise ValueError("RSI value must be between 0 and 100")

        if self._previous_rsi is None:
            self._previous_rsi = current_rsi
            return None

        previous_rsi = self._previous_rsi
        signal = None

        if (
            previous_rsi > self._oversold_level
            and current_rsi <= self._oversold_level
        ):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.SHORT,
                timestamp=bar.timestamp,
                price=bar.close,
            )

        elif (
            previous_rsi < self._oversold_level
            and current_rsi >= self._oversold_level
        ):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.LONG,
                timestamp=bar.timestamp,
                price=bar.close,
            )

        elif (
            previous_rsi < self._overbought_level
            and current_rsi >= self._overbought_level
        ):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.SHORT,
                timestamp=bar.timestamp,
                price=bar.close,
            )

        elif (
            previous_rsi > self._overbought_level
            and current_rsi <= self._overbought_level
        ):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.LONG,
                timestamp=bar.timestamp,
                price=bar.close,
            )

        self._previous_rsi = current_rsi

        return signal

    def reset(self) -> None:
        self._previous_rsi = None
