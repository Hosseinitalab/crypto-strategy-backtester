from collections.abc import Mapping

from backtester.core.signals import Signal, SignalType, PositionSide
from backtester.data.models import Bar
from backtester.indicators.models import (
    IndicatorOutput,
    SingleValueOutput,
)
from backtester.strategies.base import BaseStrategy


class RSIThresholdCrossoverStrategy(BaseStrategy):

    RSI_KEY = "rsi"

    OVERSOLD_LEVEL = 30.0
    OVERBOUGHT_LEVEL = 70.0

    def __init__(self):
        self.reset()

    def on_bar(self, bar: Bar, indicators: Mapping[str, IndicatorOutput | None]) -> Signal | None:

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
            previous_rsi > self.OVERSOLD_LEVEL
            and current_rsi <= self.OVERSOLD_LEVEL
        ):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.SHORT,
                timestamp=bar.timestamp,
                price=bar.close,
            )

        elif (
            previous_rsi < self.OVERSOLD_LEVEL
            and current_rsi >= self.OVERSOLD_LEVEL
        ):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.LONG,
                timestamp=bar.timestamp,
                price=bar.close,
            )

        elif (
            previous_rsi < self.OVERBOUGHT_LEVEL
            and current_rsi >= self.OVERBOUGHT_LEVEL
        ):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.SHORT,
                timestamp=bar.timestamp,
                price=bar.close,
            )

        elif (
            previous_rsi > self.OVERBOUGHT_LEVEL
            and current_rsi <= self.OVERBOUGHT_LEVEL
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
