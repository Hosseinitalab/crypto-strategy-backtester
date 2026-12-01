
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import pytest

from backtester.data.models import MarketDataRequest
from backtester.data.providers.binance import BinanceDataProvider


@pytest.fixture
def provider():
    return BinanceDataProvider()


@pytest.fixture
def valid_request():
    return MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=datetime(
            2024, 1, 1, tzinfo=timezone.utc
        ),
        end_time=datetime(
            2024, 1, 2, tzinfo=timezone.utc
        ),
    )


def make_kline(
    open_time: datetime,
    close_time: datetime,
    open_price: float = 100,
    high: float = 110,
    low: float = 95,
    close: float = 105,
    volume: float = 10,
) -> list:
    """Create a Binance-like Kline response."""

    return [
        int(open_time.timestamp() * 1000),
        str(open_price),
        str(high),
        str(low),
        str(close),
        str(volume),
        int(close_time.timestamp() * 1000),
        "0",
        100,
        "0",
        "0",
        "0",
    ]


# --------------------------------------------------
# Request validation
# --------------------------------------------------

def test_valid_request_passes_validation(provider, valid_request):
    provider._validate_request(valid_request)


def test_rejects_non_binance_exchange(provider, valid_request):
    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Coinbase",
        timeframe="1h",
        start_time=valid_request.start_time,
        end_time=valid_request.end_time,
    )

    with pytest.raises(ValueError, match="only supports Binance"):
        provider._validate_request(request)


def test_rejects_unsupported_interval(provider, valid_request):
    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="2m",
        start_time=valid_request.start_time,
        end_time=valid_request.end_time,
    )

    with pytest.raises(ValueError, match="Unsupported Binance interval"):
        provider._validate_request(request)


def test_rejects_lowercase_symbol(provider, valid_request):
    request = MarketDataRequest(
        symbol="btcusdt",
        exchange="Binance",
        timeframe="1h",
        start_time=valid_request.start_time,
        end_time=valid_request.end_time,
    )

    with pytest.raises(ValueError, match="Symbol must be uppercase"):
        provider._validate_request(request)


def test_accepts_monthly_interval(provider):
    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1M",
        start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
        end_time=datetime(2024, 3, 1, tzinfo=timezone.utc),
    )

    provider._validate_request(request)


@pytest.mark.parametrize(
    ("timeout", "max_retries"),
    [
        (0, 3),
        (-1, 3),
        (10, -1),
    ],
)
def test_rejects_invalid_configuration(timeout, max_retries):
    with pytest.raises(ValueError):
        BinanceDataProvider(
            timeout=timeout,
            max_retries=max_retries,
        )


# --------------------------------------------------
# Kline conversion
# --------------------------------------------------

def test_convert_klines_returns_bars(provider, valid_request):
    open_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    close_time = open_time + timedelta(hours=1) - timedelta(
        milliseconds=1
    )

    klines = [
        make_kline(open_time, close_time)
    ]

    bars = provider._convert_klines(klines, valid_request)

    assert len(bars) == 1
    assert bars[0].timestamp == open_time
    assert bars[0].open == 100
    assert bars[0].high == 110
    assert bars[0].low == 95
    assert bars[0].close == 105
    assert bars[0].volume == 10


def test_convert_klines_filters_out_of_range_data(
    provider,
    valid_request,
):
    before_range = datetime(2023, 12, 31, 23, tzinfo=timezone.utc)
    inside_range = datetime(2024, 1, 1, tzinfo=timezone.utc)
    after_range = datetime(2024, 1, 2, tzinfo=timezone.utc)

    klines = [
        make_kline(
            before_range,
            before_range + timedelta(minutes=59),
        ),
        make_kline(
            inside_range,
            inside_range + timedelta(minutes=59),
        ),
        make_kline(
            after_range,
            after_range + timedelta(minutes=59),
        ),
    ]

    bars = provider._convert_klines(klines, valid_request)

    assert len(bars) == 1
    assert bars[0].timestamp == inside_range


def test_convert_klines_ignores_incomplete_candles(
    provider,
):
    now = datetime.now(timezone.utc)
    open_time = now - timedelta(minutes=1)
    close_time = now + timedelta(minutes=1)

    request = MarketDataRequest(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
        start_time=now - timedelta(days=1),
        end_time=now + timedelta(days=1),
    )

    with pytest.raises(
        ValueError,
        match="No closed market data found",
    ):
        provider._convert_klines(
            [make_kline(open_time, close_time)],
            request,
        )


def test_convert_klines_rejects_invalid_kline(
    provider,
    valid_request,
):
    with pytest.raises(ValueError, match="Invalid Binance kline"):
        provider._convert_klines(
            [[1, 2, 3]],
            valid_request,
        )


def test_convert_klines_rejects_duplicate_timestamps(
    provider,
    valid_request,
):
    open_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    close_time = open_time + timedelta(minutes=59)

    klines = [
        make_kline(open_time, close_time),
        make_kline(open_time, close_time),
    ]

    with pytest.raises(ValueError, match="duplicate candle timestamps"):
        provider._convert_klines(klines, valid_request)


# --------------------------------------------------
# Pagination
# --------------------------------------------------

def test_fetch_all_klines_uses_pagination(
    provider,
    valid_request,
    monkeypatch,
):
    provider.MAX_LIMIT = 2

    first_page = [
        [1000],
        [2000],
    ]

    second_page = [
        [3000],
    ]

    pages = [first_page, second_page]
    received_params = []

    def fake_request(params):
        received_params.append(params.copy())
        return pages.pop(0)

    monkeypatch.setattr(
        provider,
        "_request_klines",
        fake_request,
    )

    result = provider._fetch_all_klines(valid_request)

    assert result == first_page + second_page
    assert len(received_params) == 2

    assert received_params[0]["limit"] == 2
    assert received_params[1]["startTime"] == 2001


# --------------------------------------------------
# HTTP request
# --------------------------------------------------

def test_request_klines_returns_json(provider, monkeypatch):
    response = Mock()
    response.json.return_value = [[1000, "100"]]
    response.raise_for_status.return_value = None

    get_mock = Mock(return_value=response)

    monkeypatch.setattr(provider._session, "get", get_mock)

    result = provider._request_klines(
        {"symbol": "BTCUSDT"}
    )

    assert result == [[1000, "100"]]
    get_mock.assert_called_once()


def test_request_klines_rejects_unexpected_response(
    provider,
    monkeypatch,
):
    response = Mock()
    response.json.return_value = {"code": -1121, "msg": "Invalid symbol"}
    response.raise_for_status.return_value = None

    monkeypatch.setattr(
        provider._session,
        "get",
        Mock(return_value=response),
    )

    with pytest.raises(ValueError, match="Unexpected Binance API response"):
        provider._request_klines(
            {"symbol": "INVALID"}
        )
