
from abc import ABC, abstractmethod
from collections.abc import Mapping

from backtester.data.models import Bar
from backtester.core.signals import Signal
from backtester.indicators.models import IndicatorOutput


class BaseStrategy(ABC):

    @abstractmethod
    def on_bar(
        self,
        bar: Bar,
        indicators: Mapping[str, IndicatorOutput | None],
    ) -> Signal | None:
        """Process the current bar and generate an optional signal."""
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Reset the internal state of the strategy."""
        raise NotImplementedError
