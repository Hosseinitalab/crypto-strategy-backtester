
from abc import ABC, abstractmethod
from collections.abc import Mapping

from backtester.core.signals import PositionSide
from backtester.indicators.models import IndicatorOutput


class BaseStopLossProvider(ABC):
    """Abstract interface for Stop Loss calculation strategies."""

    @abstractmethod
    def calculate(
        self,
        side: PositionSide,
        reference_entry_price: float,
        indicators: Mapping[str, IndicatorOutput | None],
    ) -> float:
        """Calculate and return a valid Stop Loss price."""
        raise NotImplementedError
