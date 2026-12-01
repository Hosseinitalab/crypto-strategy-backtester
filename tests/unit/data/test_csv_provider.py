
from datetime import datetime, timezone

import pytest

from backtester.data.models import MarketDataRequest
from backtester.data.providers import CSVDataProvider


def make_request(
    start_time: datetime | None = None,
    end_time: datetime | None = None,
) -> MarketDataRequest:
    return MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=start_time or datetime(
            2024, 1, 1, tzinfo=timezone.utc
        ),
        end_time=end_time or datetime(
            2024, 1, 1, 3, tzinfo=timezone.utc
        ),
    )


def write_csv(tmp_path, content: str):
    file_path = tmp_path / "market_data.csv"
    file_path.write_text(content, encoding="utf-8")
    return file_path


def test_fetch_returns_sorted_bars_and_filters_date_range(tmp_path):
    content = (
        "timestamp,open,high,low,close,volume\n"
        "2024-01-01T01:00:00+00:00,100,110,95,105,10\n"
        "2024-01-01T00:00:00+00:00,90,105,85,100,20\n"
        "2024-01-01T03:00:00+00:00,105,115,100,110,15\n"
    )

    file_path = write_csv(tmp_path, content)
    provider = CSVDataProvider(file_path)

    bars = provider.fetch(make_request())

    assert len(bars) == 2
    assert bars[0].timestamp == datetime(
        2024, 1, 1, 0, tzinfo=timezone.utc
    )
    assert bars[1].timestamp == datetime(
        2024, 1, 1, 1, tzinfo=timezone.utc
    )


def test_fetch_converts_timestamps_to_utc(tmp_path):
    content = (
        "timestamp,open,high,low,close,volume\n"
        "2024-01-01T04:30:00+03:30,100,110,95,105,10\n"
    )

    file_path = write_csv(tmp_path, content)
    provider = CSVDataProvider(file_path)

    request = make_request(
        start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end_time=datetime(2024, 1, 1, 2, tzinfo=timezone.utc),
    )

    bars = provider.fetch(request)

    assert bars[0].timestamp == datetime(
        2024, 1, 1, 1, tzinfo=timezone.utc
    )


def test_fetch_rejects_missing_columns(tmp_path):
    content = (
        "timestamp,open,high,low,close\n"
        "2024-01-01T00:00:00+00:00,100,110,95,105\n"
    )

    file_path = write_csv(tmp_path, content)
    provider = CSVDataProvider(file_path)

    with pytest.raises(ValueError, match="Missing CSV columns"):
        provider.fetch(make_request())


def test_fetch_rejects_naive_timestamp(tmp_path):
    content = (
        "timestamp,open,high,low,close,volume\n"
        "2024-01-01T00:00:00,100,110,95,105,10\n"
    )

    file_path = write_csv(tmp_path, content)
    provider = CSVDataProvider(file_path)

    with pytest.raises(ValueError, match="timezone-aware"):
        provider.fetch(make_request())


def test_fetch_rejects_duplicate_timestamps(tmp_path):
    content = (
        "timestamp,open,high,low,close,volume\n"
        "2024-01-01T00:00:00+00:00,100,110,95,105,10\n"
        "2024-01-01T00:00:00+00:00,101,111,96,106,12\n"
    )

    file_path = write_csv(tmp_path, content)
    provider = CSVDataProvider(file_path)

    with pytest.raises(ValueError, match="duplicate timestamps"):
        provider.fetch(make_request())


def test_fetch_rejects_empty_date_range_result(tmp_path):
    content = (
        "timestamp,open,high,low,close,volume\n"
        "2024-01-02T00:00:00+00:00,100,110,95,105,10\n"
    )

    file_path = write_csv(tmp_path, content)
    provider = CSVDataProvider(file_path)

    with pytest.raises(ValueError, match="No market data found"):
        provider.fetch(make_request())
