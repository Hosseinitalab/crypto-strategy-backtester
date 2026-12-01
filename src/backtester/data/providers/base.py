
from abc import ABC, abstractmethod
from collections.abc import Iterable

from backtester.data.models import Bar, MarketDataRequest


class BaseDataProvider(ABC):
    """Abstract interface for market data providers."""

    @abstractmethod
    def fetch(
        self,
        request: MarketDataRequest,
        progress_callback=None,
        cancel_event=None,
    ) -> Iterable[Bar]:
        raise NotImplementedError
