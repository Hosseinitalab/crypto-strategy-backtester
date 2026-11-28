
from abc import ABC, abstractmethod
from collections.abc import Mapping
from types import MappingProxyType

from backtester.data.models import Bar
from backtester.core.signals import Signal
from backtester.indicators.models import IndicatorOutput


class BaseStrategy(ABC):

    @property
    def name(self) -> str:
        """Return the strategy's class name."""
        return type(self).__name__

    @property
    def parameters(self) -> Mapping[str, object]:
        """Return an immutable mapping of strategy parameters."""
        return MappingProxyType({})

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
