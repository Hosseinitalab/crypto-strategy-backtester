
from collections.abc import Mapping

from backtester.core.signals import Signal, SignalType, PositionSide
from backtester.data.models import Bar
from backtester.indicators.models import (
    IndicatorOutput,
    SingleValueOutput,
)
from backtester.strategies.base import BaseStrategy


class MovingAverageCrossoverStrategy(BaseStrategy):

    FAST_SMA_KEY = "fast_sma"
    SLOW_SMA_KEY = "slow_sma"

    def __init__(self):
        self.reset()

    def on_bar(self, bar: Bar, indicators: Mapping[str, IndicatorOutput | None]) -> Signal | None:

        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar instance")

        if not isinstance(indicators, Mapping):
            raise TypeError("indicators must be a Mapping")

        if self.FAST_SMA_KEY not in indicators:
            raise KeyError(f"Missing indicator: {self.FAST_SMA_KEY}")

        if self.SLOW_SMA_KEY not in indicators:
            raise KeyError(f"Missing indicator: {self.SLOW_SMA_KEY}")

        fast_output = indicators[self.FAST_SMA_KEY]
        slow_output = indicators[self.SLOW_SMA_KEY]

        if fast_output is None or slow_output is None:
            self.reset()
            return None

        if not isinstance(fast_output, SingleValueOutput):
            raise TypeError("fast_sma must be a SingleValueOutput")

        if not isinstance(slow_output, SingleValueOutput):
            raise TypeError("slow_sma must be a SingleValueOutput")

        current_fast = fast_output.value
        current_slow = slow_output.value

        if (
            self._previous_fast is None
            or self._previous_slow is None
        ):
            self._previous_fast = current_fast
            self._previous_slow = current_slow
            return None

        signal = None

        # Bullish crossover
        if (
            self._previous_fast <= self._previous_slow
            and current_fast > current_slow
        ):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.LONG,
                timestamp=bar.timestamp,
                price=bar.close,
            )

        # Bearish crossover
        elif (
            self._previous_fast >= self._previous_slow
            and current_fast < current_slow
        ):
            signal = Signal(
                signal_type=SignalType.ENTRY,
                side=PositionSide.SHORT,
                timestamp=bar.timestamp,
                price=bar.close,
            )

        self._previous_fast = current_fast
        self._previous_slow = current_slow

        return signal

    def reset(self) -> None:
        self._previous_fast = None
        self._previous_slow = None
