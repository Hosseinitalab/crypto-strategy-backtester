
from datetime import datetime, timezone

import pytest

from backtester.application.market_data_service import MarketDataService
from backtester.data.models import Bar, MarketDataRequest
from backtester.data.providers.base import BaseDataProvider


class DummyDataProvider(BaseDataProvider):

    def __init__(self, bars):
        self.bars = bars

    def fetch(
        self,
        request,
        progress_callback=None,
        cancel_event=None,
    ):
        return self.bars


@pytest.fixture
def market_data_request():
    return MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
    )


@pytest.fixture
def sample_bar():
    return Bar(
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        open=100,
        high=110,
        low=90,
        close=105,
        volume=1000,
    )


def test_load_returns_bars(market_data_request, sample_bar):
    provider = DummyDataProvider([sample_bar])
    service = MarketDataService(provider)

    result = service.load(market_data_request)

    assert result == [sample_bar]


def test_constructor_rejects_invalid_provider():
    with pytest.raises(TypeError):
        MarketDataService(None)


def test_load_rejects_invalid_request():
    provider = DummyDataProvider([])
    service = MarketDataService(provider)

    with pytest.raises(TypeError):
        service.load(None)


def test_load_rejects_empty_data(market_data_request):
    provider = DummyDataProvider([])
    service = MarketDataService(provider)

    with pytest.raises(
        ValueError,
        match="Provider returned no market data",
    ):
        service.load(market_data_request)


def test_load_rejects_invalid_bar_objects(market_data_request):
    provider = DummyDataProvider(["invalid data"])
    service = MarketDataService(provider)

    with pytest.raises(
        TypeError,
        match="Provider must return an iterable of Bar objects",
    ):
        service.load(market_data_request)
