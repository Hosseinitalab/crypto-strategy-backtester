
from datetime import datetime, timezone, timedelta

import pytest

from backtester.application.market_data_service import MarketDataService
from backtester.data.models import Bar, MarketDataRequest
from backtester.data.cache.market_data_cache import MarketDataCache
from backtester.data.providers.base import (
    BaseDataProvider,
    DataProviderConnectionError,
)


class DummyDataProvider(BaseDataProvider):

    def __init__(self, bars):
        self.bars = bars

    def fetch(
        self,
        request,
        progress_callback=None,
        cancel_event=None,
    ):
        if hasattr(self, "calls"):
            self.calls.append(request)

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


@pytest.fixture
def market_data_cache(tmp_path):
    return MarketDataCache(
        tmp_path / "market_data.db"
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


def test_load_uses_cache_without_fetching(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    bars = [
        Bar(
            timestamp=datetime(2026, 1, 1, hour=hour, tzinfo=timezone.utc),
            open=100,
            high=110,
            low=90,
            close=105,
            volume=1000,
        )
        for hour in range(3)
    ]

    market_data_cache.save(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        bars=bars,
    )

    provider = DummyDataProvider([])
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        end_time=datetime(2026, 1, 1, 3, tzinfo=timezone.utc),
    )

    result = service.load(request)

    assert result == bars
    assert provider.bars == []


def test_load_fetches_and_caches_missing_data(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    bars = [
        Bar(
            timestamp=datetime(
                2026, 1, 1, hour=hour, tzinfo=timezone.utc
            ),
            open=100,
            high=110,
            low=90,
            close=105,
            volume=1000,
        )
        for hour in range(3)
    ]

    provider = DummyDataProvider(bars)
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        end_time=datetime(2026, 1, 1, 3, tzinfo=timezone.utc),
    )

    result = service.load(request)

    assert result == bars

    cached_bars = market_data_cache.load(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        start_time=request.start_time,
        end_time=request.end_time,
    )

    assert cached_bars == bars


def test_load_fetches_only_missing_range(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = datetime(2026, 1, 1, tzinfo=timezone.utc)

    bars = [
        Bar(
            timestamp=start_time + timedelta(hours=hour),
            open=100,
            high=110,
            low=90,
            close=105,
            volume=1000,
        )
        for hour in range(3)
    ]

    market_data_cache.save(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        bars=[bars[0], bars[2]],
    )

    provider = DummyDataProvider([bars[1]])
    provider.calls = []
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=start_time + timedelta(hours=3),
    )

    result = service.load(request)

    assert result == bars

    assert len(provider.calls) == 1

    assert provider.calls[0].start_time == start_time + timedelta(hours=1)

    assert provider.calls[0].end_time == start_time + timedelta(hours=2)


def test_load_forwards_progress_callback_to_provider(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = datetime(2026, 1, 1, tzinfo=timezone.utc)

    callback_calls = []

    def progress_callback(*args, **kwargs):
        callback_calls.append((args, kwargs))

    class CallbackProvider(DummyDataProvider):
        def fetch(
            self,
            request,
            progress_callback=None,
            cancel_event=None,
        ):
            self.received_callback = progress_callback
            return self.bars

    bar = Bar(
        timestamp=start_time,
        open=100,
        high=110,
        low=90,
        close=105,
        volume=1000,
    )

    provider = CallbackProvider([bar])
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=start_time + timedelta(hours=1),
    )

    service.load(
        request,
        progress_callback=progress_callback,
    )

    assert provider.received_callback is progress_callback


def test_load_cancels_before_cache_access(
    market_data_cache,
    market_data_request,
):
    class CancelEvent:
        def is_set(self):
            return True

    provider = DummyDataProvider([])
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    with pytest.raises(
        InterruptedError,
        match="Backtest cancelled by user",
    ):
        service.load(
            market_data_request,
            cancel_event=CancelEvent(),
        )


def test_load_cancels_before_fetching_missing_ranges(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class CancelEvent:
        cancelled = False

        def is_set(self):
            return self.cancelled

    cancel_event = CancelEvent()

    provider = DummyDataProvider([])
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    original_fetch_missing_ranges = service._fetch_missing_ranges

    def cancel_before_fetch(*args, **kwargs):
        cancel_event.cancelled = True
        return original_fetch_missing_ranges(*args, **kwargs)

    monkeypatch.setattr(
        service,
        "_fetch_missing_ranges",
        cancel_before_fetch,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=start_time + timedelta(hours=1),
    )

    with pytest.raises(
        InterruptedError,
        match="Backtest cancelled by user",
    ):
        service.load(
            request,
            cancel_event=cancel_event,
        )

    assert provider.bars == []


def test_load_cancels_after_provider_fetch(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = datetime(2026, 1, 1, tzinfo=timezone.utc)

    class CancelEvent:
        cancelled = False

        def is_set(self):
            return self.cancelled

    cancel_event = CancelEvent()

    bar = Bar(
        timestamp=start_time,
        open=100,
        high=110,
        low=90,
        close=105,
        volume=1000,
    )

    class CancellingProvider(DummyDataProvider):
        def fetch(
            self,
            request,
            progress_callback=None,
            cancel_event=None,
        ):
            result = super().fetch(
                request,
                progress_callback,
                cancel_event,
            )
            cancel_event.cancelled = True
            return result

    provider = CancellingProvider([bar])
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=start_time + timedelta(hours=1),
    )

    with pytest.raises(
        InterruptedError,
        match="Backtest cancelled by user",
    ):
        service.load(
            request,
            cancel_event=cancel_event,
        )


def test_load_rejects_empty_data_after_cache_fetch(
    market_data_cache,
    market_data_request,
):
    provider = DummyDataProvider([])
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    with pytest.raises(
        ValueError,
        match="No market data found in cache after loading",
    ):
        service.load(market_data_request)


def test_load_bypasses_cache_for_non_binance_exchange(
    market_data_cache,
    monkeypatch,
):
    bar = Bar(
        timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        open=100,
        high=110,
        low=90,
        close=105,
        volume=1000,
    )

    provider = DummyDataProvider([bar])
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    def fail_if_cache_used(*args, **kwargs):
        pytest.fail("Cache should not be used for non-Binance exchange")

    monkeypatch.setattr(
        market_data_cache,
        "get_cached_timestamps",
        fail_if_cache_used,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Coinbase",
        timeframe="1h",
        start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end_time=datetime(2024, 1, 2, tzinfo=timezone.utc),
    )

    result = service.load(request)

    assert result == [bar]


def test_constructor_rejects_invalid_cache():
    provider = DummyDataProvider([])

    with pytest.raises(
        TypeError,
        match="cache must be a MarketDataCache or None",
    ):
        MarketDataService(
            provider,
            cache=object(),
        )


def test_load_rejects_request_without_closed_candles(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    provider = DummyDataProvider([])
    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=now + timedelta(hours=1),
        end_time=now + timedelta(hours=2),
    )

    with pytest.raises(
        ValueError,
        match="No closed candles found in the requested range",
    ):
        service.load(request)

    assert provider.bars == []


def test_load_does_not_fetch_when_cache_is_complete(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = datetime(2026, 1, 1, tzinfo=timezone.utc)

    bars = [
        Bar(
            timestamp=start_time + timedelta(hours=i),
            open=100 + i,
            high=110 + i,
            low=90 + i,
            close=105 + i,
            volume=1000,
        )
        for i in range(3)
    ]

    market_data_cache.save(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        bars=bars,
    )

    provider = DummyDataProvider([])
    provider.calls = []

    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=start_time + timedelta(hours=3),
    )

    result = service.load(request)

    assert result == bars
    assert provider.calls == []


def test_load_fetches_multiple_missing_ranges(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = datetime(2024, 1, 1, tzinfo=timezone.utc)

    bars = [
        Bar(
            timestamp=start_time + timedelta(hours=i),
            open=100 + i,
            high=110 + i,
            low=90 + i,
            close=105 + i,
            volume=1000,
        )
        for i in range(5)
    ]

    cached_bars = [bars[0], bars[2], bars[4]]
    missing_bars = [bars[1], bars[3]]

    market_data_cache.save(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        bars=cached_bars,
    )

    provider = DummyDataProvider(missing_bars)
    provider.calls = []

    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=start_time + timedelta(hours=5),
    )

    result = service.load(request)

    assert result == bars
    assert len(provider.calls) == 2

    assert provider.calls[0].start_time == bars[1].timestamp
    assert provider.calls[0].end_time == bars[1].timestamp + timedelta(hours=1)

    assert provider.calls[1].start_time == bars[3].timestamp
    assert provider.calls[1].end_time == bars[3].timestamp + timedelta(hours=1)


def test_load_rejects_invalid_bars_during_cache_fetch(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = datetime(2024, 1, 1, tzinfo=timezone.utc)

    provider = DummyDataProvider(["invalid data"])

    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=start_time + timedelta(hours=1),
    )

    with pytest.raises(
        TypeError,
        match="Provider must return an iterable of Bar objects",
    ):
        service.load(request)


def test_load_refreshes_latest_two_closed_candles(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = now - timedelta(hours=3)

    bars = [
        Bar(
            timestamp=start_time + timedelta(hours=i),
            open=100 + i,
            high=110 + i,
            low=90 + i,
            close=105 + i,
            volume=1000,
        )
        for i in range(3)
    ]

    market_data_cache.save(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        bars=bars,
    )

    provider = DummyDataProvider(bars[1:])
    provider.calls = []

    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=now,
    )

    result = service.load(request)

    assert result == bars
    assert len(provider.calls) == 1
    assert provider.calls[0].start_time == bars[1].timestamp
    assert provider.calls[0].end_time == now


def test_load_uses_complete_cache_when_binance_is_offline(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = now - timedelta(hours=3)

    bars = [
        Bar(
            timestamp=start_time + timedelta(hours=i),
            open=100 + i,
            high=110 + i,
            low=90 + i,
            close=105 + i,
            volume=1000,
        )
        for i in range(3)
    ]

    market_data_cache.save(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        bars=bars,
    )

    class OfflineDataProvider(DummyDataProvider):
        def fetch(
            self,
            request,
            progress_callback=None,
            cancel_event=None,
        ):
            if hasattr(self, "calls"):
                self.calls.append(request)

            raise DataProviderConnectionError(
                "Binance is offline"
            )

    provider = OfflineDataProvider([])
    provider.calls = []

    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=now,
    )

    result = service.load(request)

    assert result == bars
    assert len(provider.calls) == 1

    cached_bars = market_data_cache.load(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        start_time=start_time,
        end_time=now,
    )

    assert cached_bars == bars


def test_load_raises_when_cache_is_incomplete_and_binance_is_offline(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = now - timedelta(hours=3)

    bars = [
        Bar(
            timestamp=start_time + timedelta(hours=i),
            open=100 + i,
            high=110 + i,
            low=90 + i,
            close=105 + i,
            volume=1000,
        )
        for i in range(3)
    ]

    cached_bars = bars[:2]

    market_data_cache.save(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        bars=cached_bars,
    )

    class OfflineDataProvider(DummyDataProvider):
        def fetch(
            self,
            request,
            progress_callback=None,
            cancel_event=None,
        ):
            if hasattr(self, "calls"):
                self.calls.append(request)

            raise DataProviderConnectionError(
                "Binance is offline"
            )

    provider = OfflineDataProvider([])
    provider.calls = []

    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=now,
    )

    with pytest.raises(
        RuntimeError,
        match="cache is incomplete",
    ):
        service.load(request)

    assert len(provider.calls) == 1

    remaining_bars = market_data_cache.load(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        start_time=start_time,
        end_time=now,
    )

    assert remaining_bars == cached_bars


def test_load_cancels_before_cache_access(
    market_data_cache,
    monkeypatch,
):
    class CancelEvent:
        def is_set(self):
            return True

    provider = DummyDataProvider([])
    provider.calls = []

    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    def fail_if_cache_used(*args, **kwargs):
        pytest.fail("Cache should not be accessed after cancellation")

    monkeypatch.setattr(
        market_data_cache,
        "get_cached_timestamps",
        fail_if_cache_used,
    )

    with pytest.raises(
        InterruptedError,
        match="Backtest cancelled by user",
    ):
        service.load(
            MarketDataRequest(
                symbol="BTCUSDT",
                exchange="Binance",
                timeframe="1h",
                start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                end_time=datetime(2024, 1, 1, 1, tzinfo=timezone.utc),
            ),
            cancel_event=CancelEvent(),
        )

    assert provider.calls == []


def test_analyze_data_quality_rejects_invalid_request(
    sample_bar,
):
    service = MarketDataService(
        DummyDataProvider([sample_bar])
    )

    with pytest.raises(
        TypeError,
        match="request must be a MarketDataRequest",
    ):
        service.analyze_data_quality(
            bars=[sample_bar],
            request=None,
        )


def test_analyze_data_quality_rejects_invalid_bars(
    market_data_request,
):
    service = MarketDataService(DummyDataProvider([]))

    with pytest.raises(
        TypeError,
        match="bars must be a list or tuple",
    ):
        service.analyze_data_quality(
            bars=None,
            request=market_data_request,
        )


def test_analyze_data_quality_with_complete_data(
    market_data_request,
    sample_bar,
):
    bars = [
        Bar(
            timestamp=sample_bar.timestamp + timedelta(hours=hour),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(24)
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=market_data_request,
    )

    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.irregular_intervals == 0
    assert report.total_bars == 24
    assert report.expected_candles == 24
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is True
    assert report.missing_percentage == 0.0


def test_analyze_data_quality_with_missing_start_candles(
    market_data_request,
    sample_bar,
):
    bars = [
        Bar(
            timestamp=sample_bar.timestamp + timedelta(hours=hour),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(3, 24)
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=market_data_request,
    )

    assert report.total_bars == 21
    assert report.expected_candles == 24
    assert report.missing_start_candles == 3
    assert report.missing_candles == 0
    assert report.missing_end_candles == 0
    assert report.gap_count == 0
    assert report.is_valid is False
    assert report.missing_percentage == 12.5


def test_analyze_data_quality_with_missing_end_candles(
    market_data_request,
    sample_bar,
):
    bars = [
        Bar(
            timestamp=sample_bar.timestamp + timedelta(hours=hour),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(21)
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=market_data_request,
    )

    assert report.total_bars == 21
    assert report.expected_candles == 24
    assert report.missing_start_candles == 0
    assert report.missing_candles == 0
    assert report.missing_end_candles == 3
    assert report.gap_count == 0
    assert report.is_valid is False
    assert report.missing_percentage == 12.5


def test_analyze_data_quality_with_internal_gap(
    market_data_request,
    sample_bar,
):
    bars = [
        Bar(
            timestamp=sample_bar.timestamp + timedelta(hours=hour),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(24)
        if hour != 10
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=market_data_request,
    )

    assert report.total_bars == 23
    assert report.expected_candles == 24
    assert report.gap_count == 1
    assert report.missing_candles == 1
    assert report.irregular_intervals == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is False
    assert report.missing_percentage == pytest.approx(
        100 / 24
    )


def test_analyze_data_quality_with_misaligned_timestamp(
    market_data_request,
    sample_bar,
):
    bars = [
        Bar(
            timestamp=sample_bar.timestamp + timedelta(hours=hour),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(24)
    ]

    bars[10] = Bar(
        timestamp=bars[10].timestamp + timedelta(minutes=30),
        open=sample_bar.open,
        high=sample_bar.high,
        low=sample_bar.low,
        close=sample_bar.close,
        volume=sample_bar.volume,
    )

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=market_data_request,
    )

    assert report.total_bars == 23
    assert report.expected_candles == 24
    assert report.irregular_intervals == 1
    assert report.gap_count == 1
    assert report.missing_candles == 1
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is False


def test_analyze_data_quality_with_duplicate_timestamps(
    market_data_request,
    sample_bar,
):
    bars = [
        Bar(
            timestamp=sample_bar.timestamp + timedelta(hours=hour),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(24)
    ]

    bars.append(
        Bar(
            timestamp=bars[10].timestamp,
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
    )

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=market_data_request,
    )

    assert report.total_bars == 24
    assert report.expected_candles == 24
    assert report.irregular_intervals == 1
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is False


def test_analyze_data_quality_with_out_of_range_timestamp(
    market_data_request,
    sample_bar,
):
    bars = [
        Bar(
            timestamp=sample_bar.timestamp + timedelta(hours=hour),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(24)
    ]

    bars.append(
        Bar(
            timestamp=sample_bar.timestamp - timedelta(hours=1),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
    )

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=market_data_request,
    )

    assert report.total_bars == 24
    assert report.expected_candles == 24
    assert report.irregular_intervals == 1
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is False


def test_analyze_data_quality_with_empty_data(
    market_data_request,
):
    service = MarketDataService(
        DummyDataProvider([])
    )

    report = service.analyze_data_quality(
        bars=[],
        request=market_data_request,
    )

    assert report.total_bars == 0
    assert report.expected_candles == 24
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.irregular_intervals == 0
    assert report.missing_start_candles == 24
    assert report.missing_end_candles == 0
    assert report.is_valid is False
    assert report.missing_percentage == 100.0


def test_analyze_data_quality_with_no_closed_candles(
    market_data_request,
    sample_bar,
    monkeypatch,
):
    import backtester.application.market_data_service as service_module

    fixed_now = datetime(
        2024, 1, 1, 12, 0,
        tzinfo=timezone.utc,
    )

    class FixedDateTime(datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(
        service_module,
        "datetime",
        FixedDateTime,
    )

    request = MarketDataRequest(
        symbol=market_data_request.symbol,
        exchange=market_data_request.exchange,
        timeframe=market_data_request.timeframe,
        start_time=datetime(
            2024, 1, 1, 13, 0,
            tzinfo=timezone.utc,
        ),
        end_time=datetime(
            2024, 1, 1, 15, 0,
            tzinfo=timezone.utc,
        ),
    )

    service = MarketDataService(
        DummyDataProvider([])
    )

    report = service.analyze_data_quality(
        bars=[],
        request=request,
    )

    assert report.expected_candles == 0
    assert report.total_bars == 0
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.irregular_intervals == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is True
    assert report.missing_percentage == 0.0


def test_analyze_data_quality_with_out_of_range_timestamps_on_both_sides(
    market_data_request,
    sample_bar,
    monkeypatch,
):
    import backtester.application.market_data_service as service_module

    fixed_now = datetime(
        2024, 1, 3, 0, 0,
        tzinfo=timezone.utc,
    )

    class FixedDateTime(datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(
        service_module,
        "datetime",
        FixedDateTime,
    )

    bars = [
        Bar(
            timestamp=sample_bar.timestamp + timedelta(hours=hour),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(24)
    ]

    bars.extend([
        Bar(
            timestamp=sample_bar.timestamp - timedelta(hours=1),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        ),
        Bar(
            timestamp=datetime(
                2024, 1, 2, 0, 0,
                tzinfo=timezone.utc,
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        ),
    ])

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=market_data_request,
    )

    assert report.total_bars == 24
    assert report.expected_candles == 24
    assert report.irregular_intervals == 2
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is False


def test_analyze_data_quality_with_multiple_internal_gaps(
    market_data_request,
    sample_bar,
):
    bars = [
        Bar(
            timestamp=sample_bar.timestamp + timedelta(hours=hour),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(24)
        if hour not in {5, 6, 15}
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=market_data_request,
    )

    assert report.total_bars == 21
    assert report.expected_candles == 24
    assert report.gap_count == 2
    assert report.missing_candles == 3
    assert report.irregular_intervals == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is False
    assert report.missing_percentage == 12.5


def test_analyze_data_quality_with_unaligned_start_time(
    market_data_request,
    sample_bar,
    monkeypatch,
):
    import backtester.application.market_data_service as service_module

    fixed_now = datetime(
        2024, 1, 2, 0, 0,
        tzinfo=timezone.utc,
    )

    class FixedDateTime(datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(
        service_module,
        "datetime",
        FixedDateTime,
    )

    request = MarketDataRequest(
        symbol=market_data_request.symbol,
        exchange=market_data_request.exchange,
        timeframe=market_data_request.timeframe,
        start_time=datetime(
            2024, 1, 1, 0, 30,
            tzinfo=timezone.utc,
        ),
        end_time=datetime(
            2024, 1, 2, 0, 0,
            tzinfo=timezone.utc,
        ),
    )

    bars = [
        Bar(
            timestamp=datetime(
                2024, 1, 1, hour,
                tzinfo=timezone.utc,
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(1, 24)
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=request,
    )

    assert report.expected_candles == 23
    assert report.total_bars == 23
    assert report.irregular_intervals == 0
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is True


def test_analyze_data_quality_with_end_time_on_candle_boundary(
    market_data_request,
    sample_bar,
    monkeypatch,
):
    import backtester.application.market_data_service as service_module

    fixed_now = datetime(
        2024, 1, 2, 0, 0,
        tzinfo=timezone.utc,
    )

    class FixedDateTime(datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(
        service_module,
        "datetime",
        FixedDateTime,
    )

    request = MarketDataRequest(
        symbol=market_data_request.symbol,
        exchange=market_data_request.exchange,
        timeframe=market_data_request.timeframe,
        start_time=datetime(
            2024, 1, 1, 0, 0,
            tzinfo=timezone.utc,
        ),
        end_time=datetime(
            2024, 1, 1, 23, 0,
            tzinfo=timezone.utc,
        ),
    )

    bars = [
        Bar(
            timestamp=datetime(
                2024, 1, 1, hour,
                tzinfo=timezone.utc,
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(23)
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=request,
    )

    assert report.expected_candles == 23
    assert report.total_bars == 23
    assert report.irregular_intervals == 0
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is True


def test_analyze_data_quality_with_different_timezones(
    sample_bar,
    monkeypatch,
):
    from datetime import timezone, timedelta

    import backtester.application.market_data_service as service_module

    fixed_now = datetime(
        2024, 1, 2, 0, 0,
        tzinfo=timezone.utc,
    )

    class FixedDateTime(datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(
        service_module,
        "datetime",
        FixedDateTime,
    )

    utc_plus_3 = timezone(timedelta(hours=3))

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=datetime(
            2024, 1, 1, 3, 0,
            tzinfo=utc_plus_3,
        ),
        end_time=datetime(
            2024, 1, 2, 3, 0,
            tzinfo=utc_plus_3,
        ),
    )

    bars = [
        Bar(
            timestamp=(
                datetime(
                    2024, 1, 1,
                    tzinfo=timezone.utc,
                )
                + timedelta(hours=hour)
            ).astimezone(utc_plus_3),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(24)
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=request,
    )

    assert report.expected_candles == 24
    assert report.total_bars == 24
    assert report.irregular_intervals == 0
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is True


def test_analyze_data_quality_with_weekly_timeframe(
    sample_bar,
    monkeypatch,
):
    import backtester.application.market_data_service as service_module

    fixed_now = datetime(
        2024, 1, 22, 0, 0,
        tzinfo=timezone.utc,
    )

    class FixedDateTime(datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(
        service_module,
        "datetime",
        FixedDateTime,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1w",
        start_time=datetime(
            2024, 1, 9, 0, 0,
            tzinfo=timezone.utc,
        ),
        end_time=datetime(
            2024, 1, 22, 0, 0,
            tzinfo=timezone.utc,
        ),
    )

    bars = [
        Bar(
            timestamp=datetime(
                2024, 1, 15, 0, 0,
                tzinfo=timezone.utc,
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=request,
    )

    assert report.expected_candles == 1
    assert report.total_bars == 1
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.irregular_intervals == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is True


def test_analyze_data_quality_with_weekly_start_on_boundary(
    sample_bar,
    monkeypatch,
):
    import backtester.application.market_data_service as service_module

    fixed_now = datetime(
        2024, 1, 22, 0, 0,
        tzinfo=timezone.utc,
    )

    class FixedDateTime(datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(
        service_module,
        "datetime",
        FixedDateTime,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1w",
        start_time=datetime(
            2024, 1, 8, 0, 0,
            tzinfo=timezone.utc,
        ),
        end_time=datetime(
            2024, 1, 22, 0, 0,
            tzinfo=timezone.utc,
        ),
    )

    bars = [
        Bar(
            timestamp=datetime(
                2024, 1, 8, 0, 0,
                tzinfo=timezone.utc,
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        ),
        Bar(
            timestamp=datetime(
                2024, 1, 15, 0, 0,
                tzinfo=timezone.utc,
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        ),
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=request,
    )

    assert report.expected_candles == 2
    assert report.total_bars == 2
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.irregular_intervals == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is True


def test_analyze_data_quality_with_weekly_internal_gap(
    sample_bar,
    monkeypatch,
):
    import backtester.application.market_data_service as service_module

    fixed_now = datetime(
        2024, 1, 29, 0, 0,
        tzinfo=timezone.utc,
    )

    class FixedDateTime(datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(
        service_module,
        "datetime",
        FixedDateTime,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1w",
        start_time=datetime(
            2024, 1, 8, 0, 0,
            tzinfo=timezone.utc,
        ),
        end_time=datetime(
            2024, 1, 29, 0, 0,
            tzinfo=timezone.utc,
        ),
    )

    bars = [
        Bar(
            timestamp=datetime(
                2024, 1, 8, 0, 0,
                tzinfo=timezone.utc,
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        ),
        Bar(
            timestamp=datetime(
                2024, 1, 22, 0, 0,
                tzinfo=timezone.utc,
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        ),
    ]

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=request,
    )

    assert report.expected_candles == 3
    assert report.total_bars == 2
    assert report.gap_count == 1
    assert report.missing_candles == 1
    assert report.irregular_intervals == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is False
    assert report.missing_percentage == pytest.approx(100 / 3)


def test_analyze_data_quality_with_duplicate_instants_in_different_timezones(
    sample_bar,
    monkeypatch,
):
    import backtester.application.market_data_service as service_module

    fixed_now = datetime(
        2024, 1, 2, 0, 0,
        tzinfo=timezone.utc,
    )

    class FixedDateTime(datetime):

        @classmethod
        def now(cls, tz=None):
            return fixed_now

    monkeypatch.setattr(
        service_module,
        "datetime",
        FixedDateTime,
    )

    utc_plus_3 = timezone(timedelta(hours=3))

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=datetime(
            2024, 1, 1, 3, 0,
            tzinfo=utc_plus_3,
        ),
        end_time=datetime(
            2024, 1, 2, 3, 0,
            tzinfo=utc_plus_3,
        ),
    )

    bars = [
        Bar(
            timestamp=(
                datetime(
                    2024, 1, 1,
                    tzinfo=timezone.utc,
                )
                + timedelta(hours=hour)
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
        for hour in range(24)
    ]

    bars.append(
        Bar(
            timestamp=datetime(
                2024, 1, 1, 3,
                tzinfo=utc_plus_3,
            ),
            open=sample_bar.open,
            high=sample_bar.high,
            low=sample_bar.low,
            close=sample_bar.close,
            volume=sample_bar.volume,
        )
    )

    service = MarketDataService(
        DummyDataProvider(bars)
    )

    report = service.analyze_data_quality(
        bars=bars,
        request=request,
    )

    assert report.expected_candles == 24
    assert report.total_bars == 24
    assert report.irregular_intervals == 1
    assert report.gap_count == 0
    assert report.missing_candles == 0
    assert report.missing_start_candles == 0
    assert report.missing_end_candles == 0
    assert report.is_valid is False


def test_analyze_data_quality_rejects_non_bar_objects(
    market_data_request,
):
    service = MarketDataService(DummyDataProvider([]))

    with pytest.raises(
        TypeError,
        match="bars must contain only Bar objects",
    ):
        service.analyze_data_quality(
            bars=[None],
            request=market_data_request,
        )


def test_fetch_missing_ranges_rejects_missing_cache(
    market_data_request,
):
    service = MarketDataService(
        DummyDataProvider([]),
        cache=None,
    )

    with pytest.raises(
        RuntimeError,
        match="Market data cache is not configured",
    ):
        service._fetch_missing_ranges(
            request=market_data_request,
            missing_ranges=[],
        )


def test_load_raises_when_provider_returns_no_bars(
    market_data_cache,
    monkeypatch,
):
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(
        "backtester.application.market_data_service.datetime",
        FixedDateTime,
    )

    start_time = now - timedelta(hours=3)

    bars = [
        Bar(
            timestamp=start_time + timedelta(hours=i),
            open=100 + i,
            high=110 + i,
            low=90 + i,
            close=105 + i,
            volume=1000,
        )
        for i in range(3)
    ]

    market_data_cache.save(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        bars=bars[:1],
    )

    provider = DummyDataProvider([])
    provider.calls = []

    service = MarketDataService(
        provider,
        cache=market_data_cache,
    )

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time,
        end_time=now,
    )

    with pytest.raises(
        RuntimeError,
        match="cache is incomplete",
    ):
        service.load(request)

    assert len(provider.calls) == 1

    remaining_bars = market_data_cache.load(
        exchange="binance",
        symbol="BTCUSDT",
        timeframe="1h",
        start_time=start_time,
        end_time=now,
    )

    assert remaining_bars == bars[:1]
