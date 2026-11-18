import pytest
import pandas as pd

import strategies
from strategies import ConnectBinance


@pytest.mark.parametrize(
    "currency, start_time, stop_time, warmup_candles",
    [
        ("BTCUSDT", "2024-01-01", "2025-01-01", 250),
        ("ETHUSDT", "2023-01-01", "2024-01-01", 100),
        ("bnbusdt", "2024-01-01", "2024-06-01", 0),
    ],
)
def test_validate_request_parameters_valid(
    currency, start_time, stop_time, warmup_candles
):
    instance = ConnectBinance.__new__(ConnectBinance)

    instance._currency = currency
    instance._start_time = start_time
    instance._stop_time = stop_time
    instance._warmup_candles = warmup_candles

    instance._validate_request_parameters()

    assert instance._currency == currency.upper()
    assert instance._warmup_candles == warmup_candles
    assert instance._requested_start is not None
    assert instance._requested_stop is not None


@pytest.mark.parametrize(
    "parameter, invalid_value",
    [
        ("_warmup_candles", -1),
        ("_warmup_candles", 1.5),
        ("_warmup_candles", True),
        ("_currency", None),
        ("_currency", "BTC-USDT"),
        ("_start_time", 123),
        ("_stop_time", 123),
        ("_start_time", "invalid-date"),
        ("_stop_time", "invalid-date"),
        ("_start_time", "2025-01-01"),
        ("_stop_time", "2024-01-01"),
    ],
)
def test_validate_request_parameters_invalid(parameter, invalid_value):
    instance = ConnectBinance.__new__(ConnectBinance)

    instance._currency = "BTCUSDT"
    instance._start_time = "2024-01-01"
    instance._stop_time = "2025-01-01"
    instance._warmup_candles = 250

    setattr(instance, parameter, invalid_value)

    assert instance._validate_request_parameters() is False


@pytest.mark.parametrize(
    "timeframe",
    [
        "1s", "1min", "3min", "5min", "15min", "30min",
        "1h", "2h", "4h", "6h", "8h", "1d", "3d", "1w", "1m",
    ],
)
def test_check_timeframe_valid(timeframe):
    instance = ConnectBinance.__new__(ConnectBinance)
    instance._timeframe = timeframe

    instance._check_timeframe(timeframe)


@pytest.mark.parametrize(
    "timeframe",
    [
        "2min", "10min", "12h", "2d", "2w", "invalid", "", None,
    ],
)
def test_check_timeframe_invalid(timeframe):
    instance = ConnectBinance.__new__(ConnectBinance)
    instance._timeframe = timeframe

    assert instance._check_timeframe(timeframe) is False


def test_modify_columns():
    instance = ConnectBinance.__new__(ConnectBinance)

    instance.data = pd.DataFrame(
        {
            "Open Time": [1704067200000, 1704070800000],
            "Open": ["42000", "42100"],
            "High": ["42500", "42600"],
            "Low": ["41800", "41900"],
            "Close": ["42300", "42400"],
            "Volume": ["100.5", "120.7"],
            "Close Time": [1704070799999, 1704074399999],
        }
    )

    instance._modify_columns()

    assert isinstance(instance.data.index, pd.DatetimeIndex)
    assert str(instance.data.index.tz) == "UTC"
    assert instance.data.index.name == "Date"

    assert instance.data["Open Time"].dtype == "int64"
    assert instance.data["Close Time"].dtype == "int64"

    for column in ("Open", "High", "Low", "Close", "Volume"):
        assert pd.api.types.is_numeric_dtype(instance.data[column])

    assert instance.data["Open"].tolist() == [42000, 42100]
    assert instance.data["Close"].tolist() == [42300, 42400]


def test_modify_columns_with_invalid_numeric_values():
    instance = ConnectBinance.__new__(ConnectBinance)

    instance.data = pd.DataFrame(
        {
            "Open Time": ["1704067200000", "invalid"],
            "Open": ["42000", "invalid"],
            "High": ["42500", "42600"],
            "Low": ["41800", "41900"],
            "Close": ["42300", "invalid"],
            "Volume": ["100.5", "invalid"],
            "Close Time": ["1704070799999", "invalid"],
        }
    )

    instance._modify_columns()

    assert pd.isna(instance.data["Open Time"].iloc[1])
    assert pd.isna(instance.data["Close Time"].iloc[1])
    assert pd.isna(instance.data["Open"].iloc[1])
    assert pd.isna(instance.data["Close"].iloc[1])
    assert pd.isna(instance.data["Volume"].iloc[1])

    assert pd.isna(instance.data.index[1])


def test_validate_ohlc_valid():
    instance = ConnectBinance.__new__(ConnectBinance)

    instance.data = pd.DataFrame(
        {
            "Open": [100, 110, 120],
            "High": [115, 125, 130],
            "Low": [95, 105, 115],
            "Close": [110, 120, 125],
            "Volume": [1000, 1500, 2000],
        }
    )

    assert instance._validate_ohlc() is True


@pytest.mark.parametrize(
    "data",
    [
        # High is lower than Open
        {
            "Open": 110, "High": 105, "Low": 95,
            "Close": 100, "Volume": 1000,
        },
        # High is lower than Close
        {
            "Open": 100, "High": 105, "Low": 95,
            "Close": 110, "Volume": 1000,
        },
        # Low is higher than Open
        {
            "Open": 100, "High": 115, "Low": 105,
            "Close": 110, "Volume": 1000,
        },
        # Low is higher than Close
        {
            "Open": 110, "High": 115, "Low": 105,
            "Close": 100, "Volume": 1000,
        },
        # High is lower than Low
        {
            "Open": 100, "High": 95, "Low": 98,
            "Close": 100, "Volume": 1000,
        },
        # Negative volume
        {
            "Open": 100, "High": 115, "Low": 95,
            "Close": 110, "Volume": -100,
        },
    ],
)
def test_validate_ohlc_invalid(data):
    instance = ConnectBinance.__new__(ConnectBinance)
    instance.data = pd.DataFrame([data])

    assert instance._validate_ohlc() is False


def test_validate_timestamps_valid():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    open_time = index.asi8 // 1_000_000

    close_time = (
        (index + pd.Timedelta(hours=1))
        .asi8 // 1_000_000
    ) - 1

    instance.data = pd.DataFrame(
        {
            "Open Time": open_time,
            "Close Time": close_time,
        },
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    assert instance._validate_timestamps() is True


def test_validate_timestamps_invalid_open_time():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    open_time = index.asi8 // 1_000_000
    close_time = (
        (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
    ) - 1

    # Deliberately corrupt one Open Time value
    open_time[1] += 1000

    instance.data = pd.DataFrame(
        {
            "Open Time": open_time,
            "Close Time": close_time,
        },
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    assert instance._validate_timestamps() is False


def test_validate_timestamps_invalid_close_time():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    open_time = index.asi8 // 1_000_000
    close_time = (
        (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
    ) - 1

    # Deliberately corrupt one Close Time value
    close_time[1] += 1000

    instance.data = pd.DataFrame(
        {
            "Open Time": open_time,
            "Close Time": close_time,
        },
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    assert instance._validate_timestamps() is False


def test_validate_timestamps_non_finite():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    open_time = (index.asi8 // 1_000_000).astype(float)
    close_time = (
        (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
    ) - 1

    open_time[1] = float("inf")

    instance.data = pd.DataFrame(
        {
            "Open Time": open_time,
            "Close Time": close_time,
        },
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    assert instance._validate_timestamps() is False


def test_validate_timestamps_missing_value():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    open_time = (index.asi8 // 1_000_000).astype(float)
    close_time = (
        (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
    ) - 1

    open_time[1] = float("nan")

    instance.data = pd.DataFrame(
        {
            "Open Time": open_time,
            "Close Time": close_time,
        },
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    assert instance._validate_timestamps() is False


def test_validate_timestamps_fractional_value():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    open_time = (index.asi8 // 1_000_000).astype(float)
    close_time = (
        (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
    ) - 1

    open_time[1] += 0.5

    instance.data = pd.DataFrame(
        {
            "Open Time": open_time,
            "Close Time": close_time,
        },
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    assert instance._validate_timestamps() is False


def test_validate_timestamps_monthly():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="MS",
        tz="UTC",
        name="Date",
    )

    open_time = index.asi8 // 1_000_000

    close_time = (
        index + pd.DateOffset(months=1) - pd.Timedelta(milliseconds=1)
    ).asi8 // 1_000_000

    instance.data = pd.DataFrame(
        {
            "Open Time": open_time,
            "Close Time": close_time,
        },
        index=index,
    )

    instance._timeframe_label = "1m"
    instance._timeframe = "1m"

    assert instance._validate_timestamps() is True


def test_validate_timestamps_missing_close_time():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    open_time = index.asi8 // 1_000_000
    close_time = (
        (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
    ).astype(float) - 1

    close_time[1] = float("nan")

    instance.data = pd.DataFrame(
        {
            "Open Time": open_time,
            "Close Time": close_time,
        },
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    assert instance._validate_timestamps() is False


def test_validate_timestamps_non_finite_close_time():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    open_time = index.asi8 // 1_000_000

    close_time = (
        (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
    ).astype(float) - 1

    close_time[1] = float("inf")

    instance.data = pd.DataFrame(
        {
            "Open Time": open_time,
            "Close Time": close_time,
        },
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    assert instance._validate_timestamps() is False


def test_find_missing_candles_empty_data():
    instance = ConnectBinance.__new__(ConnectBinance)
    instance.data = pd.DataFrame()

    result = instance._find_missing_candles()

    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_find_missing_candles_none_data():
    instance = ConnectBinance.__new__(ConnectBinance)
    instance.data = None

    result = instance._find_missing_candles()

    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_find_missing_candles_single_row():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=1,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    instance.data = pd.DataFrame(
        {"Open": [100]},
        index=index,
    )

    result = instance._find_missing_candles()

    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_find_missing_candles_no_gaps():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=5,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    instance.data = pd.DataFrame(
        {"Open": [100, 101, 102, 103, 104]},
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    result = instance._find_missing_candles()

    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_find_missing_candles_with_gap():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.DatetimeIndex(
        [
            "2024-01-01 10:00:00",
            "2024-01-01 12:00:00",
        ],
        tz="UTC",
        name="Date",
    )

    instance.data = pd.DataFrame(
        {"Open": [100, 102]},
        index=index,
    )

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    result = instance._find_missing_candles()

    assert len(result) == 1

    assert result.iloc[0]["Previous Candle"] == index[0]
    assert result.iloc[0]["Next Candle"] == index[1]
    assert result.iloc[0]["Expected Candle"] == index[0] + pd.Timedelta(hours=1)
    assert result.iloc[0]["Actual Gap"] == pd.Timedelta(hours=2)


def test_find_missing_candles_monthly_no_gaps():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=4,
        freq="MS",
        tz="UTC",
        name="Date",
    )

    instance.data = pd.DataFrame(
        {"Open": [100, 101, 102, 103]},
        index=index,
    )

    instance._timeframe_label = "1m"
    instance._timeframe = "1m"

    result = instance._find_missing_candles()

    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_find_missing_candles_monthly_with_gap():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.DatetimeIndex(
        [
            "2024-01-01",
            "2024-03-01",
        ],
        tz="UTC",
        name="Date",
    )

    instance.data = pd.DataFrame(
        {"Open": [100, 102]},
        index=index,
    )

    instance._timeframe_label = "1m"
    instance._timeframe = "1m"

    result = instance._find_missing_candles()

    assert len(result) == 1
    assert result.iloc[0]["Previous Candle"] == index[0]
    assert result.iloc[0]["Next Candle"] == index[1]
    assert result.iloc[0]["Expected Candle"] == pd.Timestamp(
        "2024-02-01", tz="UTC"
    )
    assert result.iloc[0]["Actual Gap"] == pd.Timedelta(days=60)


def test_validate_data_none():
    instance = ConnectBinance.__new__(ConnectBinance)

    instance.data = None
    instance.indicator_data = None

    assert instance._validate_data() is False


def test_validate_data_empty():
    instance = ConnectBinance.__new__(ConnectBinance)
    instance.data = pd.DataFrame()
    instance.indicator_data = None

    assert instance._validate_data() is False


def test_validate_data_invalid_index_type():
    instance = ConnectBinance.__new__(ConnectBinance)

    instance.data = pd.DataFrame({
        "Open": [100],
    }, index=[0])

    instance.indicator_data = None

    assert instance._validate_data() is False


def test_validate_data_non_utc_timezone():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        "2024-01-01",
        periods=2,
        freq="1h",
        tz="Asia/Tehran",
    )

    instance.data = pd.DataFrame(
        {"Open": [100, 101]},
        index=index,
    )

    instance.indicator_data = None

    assert instance._validate_data() is False


def test_validate_data_missing_columns():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        "2024-01-01",
        periods=2,
        freq="1h",
        tz="UTC",
    )

    instance.data = pd.DataFrame(
        {"Open": [100, 101]},
        index=index,
    )

    instance.indicator_data = None

    assert instance._validate_data() is False


def test_validate_data_infinite_values():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        "2024-01-01", periods=2, freq="1h", tz="UTC"
    )

    instance.data = pd.DataFrame({
        "Open Time": [1704067200000, 1704070800000],
        "Open": [100, float("inf")],
        "High": [105, 106],
        "Low": [95, 96],
        "Close": [102, 103],
        "Volume": [10, 12],
        "Close Time": [1704070799999, 1704074399999],
    }, index=index)

    instance.indicator_data = None

    assert instance._validate_data() is False


@pytest.mark.parametrize("price", [0, -10])
def test_validate_data_non_positive_prices(price):
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        "2024-01-01", periods=2, freq="1h", tz="UTC"
    )

    instance.data = pd.DataFrame({
        "Open Time": index.asi8 // 1_000_000,
        "Open": [100, price],
        "High": [105, 106],
        "Low": [95, 96],
        "Close": [102, 103],
        "Volume": [10, 12],
        "Close Time": (
            (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
        ) - 1,
    }, index=index)

    instance.indicator_data = None

    assert instance._validate_data() is False


def test_validate_data_duplicate_timestamps():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.DatetimeIndex(
        [
            "2024-01-01 00:00:00",
            "2024-01-01 00:00:00",
        ],
        tz="UTC",
    )

    instance.data = pd.DataFrame({
        "Open Time": [1704067200000, 1704067200000],
        "Open": [100, 101],
        "High": [105, 106],
        "Low": [95, 96],
        "Close": [102, 103],
        "Volume": [10, 12],
        "Close Time": [1704070799999, 1704074399999],
    }, index=index)

    instance.indicator_data = None

    assert instance._validate_data() is False


def test_validate_data_unsorted_index():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.DatetimeIndex(
        [
            "2024-01-01 01:00:00",
            "2024-01-01 00:00:00",
        ],
        tz="UTC",
    )

    instance.data = pd.DataFrame({
        "Open Time": [1704070800000, 1704067200000],
        "Open": [101, 100],
        "High": [106, 105],
        "Low": [96, 95],
        "Close": [103, 102],
        "Volume": [12, 10],
        "Close Time": [1704074399999, 1704070799999],
    }, index=index)

    instance.indicator_data = None

    assert instance._validate_data() is False


def _make_valid_connect_binance_data():
    index = pd.date_range(
        start="2024-01-01",
        periods=3,
        freq="1h",
        tz="UTC",
        name="Date",
    )

    return pd.DataFrame(
        {
            "Open Time": index.asi8 // 1_000_000,
            "Open": [100, 101, 102],
            "High": [105, 106, 107],
            "Low": [95, 96, 97],
            "Close": [102, 103, 104],
            "Volume": [10, 12, 15],
            "Close Time": (
                (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
            ) - 1,
        },
        index=index,
    )


def test_validate_data_invalid_timestamps(monkeypatch):
    instance = ConnectBinance.__new__(ConnectBinance)

    instance.data = _make_valid_connect_binance_data()
    instance.indicator_data = None

    monkeypatch.setattr(
        instance,
        "_validate_timestamps",
        lambda: False,
    )

    assert instance._validate_data() is False


def test_validate_data_invalid_ohlc(monkeypatch):
    instance = ConnectBinance.__new__(ConnectBinance)

    instance.data = _make_valid_connect_binance_data()
    instance.indicator_data = None

    monkeypatch.setattr(
        instance,
        "_validate_timestamps",
        lambda: True,
    )

    monkeypatch.setattr(
        instance,
        "_validate_ohlc",
        lambda: False,
    )

    assert instance._validate_data() is False


def test_validate_data_valid(monkeypatch):
    instance = ConnectBinance.__new__(ConnectBinance)

    instance.data = _make_valid_connect_binance_data()
    instance.indicator_data = None

    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    assert instance._validate_data() is True

    assert instance.indicator_data is not None
    assert instance.indicator_data.equals(instance.data)
    assert instance.indicator_data is not instance.data


def test_validate_data_preserves_indicator_data():
    instance = ConnectBinance.__new__(ConnectBinance)

    instance.data = _make_valid_connect_binance_data()
    instance._timeframe_label = "1h"
    instance._timeframe = "1h"

    existing_indicator_data = pd.DataFrame(
        {"RSI": [40, 50, 60]},
        index=instance.data.index,
    )

    instance.indicator_data = existing_indicator_data

    assert instance._validate_data() is True
    assert instance.indicator_data is existing_indicator_data


def _prepare_symbol_validation(currency="BTCUSDT"):
    ConnectBinance._SYMBOL_CACHE.clear()
    ConnectBinance._SYMBOL_LOCKS.clear()

    instance = ConnectBinance.__new__(ConnectBinance)
    instance._currency = currency

    return instance


def test_validate_symbol_valid(monkeypatch):
    instance = _prepare_symbol_validation()

    class FakeClient:
        def get_symbol_info(self, symbol):
            assert symbol == "BTCUSDT"
            return {"symbol": "BTCUSDT", "status": "TRADING"}

    monkeypatch.setattr(
        instance,
        "_get_client",
        lambda: FakeClient(),
    )

    assert instance._validate_symbol() is True

    assert "BTCUSDT" in ConnectBinance._SYMBOL_CACHE
    assert "BTCUSDT" not in ConnectBinance._SYMBOL_LOCKS


def test_validate_symbol_uses_cache(monkeypatch):
    instance = _prepare_symbol_validation()

    call_count = 0

    class FakeClient:
        def get_symbol_info(self, symbol):
            nonlocal call_count
            call_count += 1
            return {"symbol": symbol, "status": "TRADING"}

    monkeypatch.setattr(
        instance,
        "_get_client",
        lambda: FakeClient(),
    )

    assert instance._validate_symbol() is True
    assert instance._validate_symbol() is True

    assert call_count == 1


def test_validate_symbol_not_found(monkeypatch):
    instance = _prepare_symbol_validation()

    class FakeClient:
        def get_symbol_info(self, symbol):
            return None

    monkeypatch.setattr(
        instance,
        "_get_client",
        lambda: FakeClient(),
    )

    assert instance._validate_symbol() is False

    assert "BTCUSDT" not in ConnectBinance._SYMBOL_CACHE
    assert "BTCUSDT" not in ConnectBinance._SYMBOL_LOCKS


@pytest.mark.parametrize(
    "exchange_info",
    [
        "invalid",
        {},
        {"symbol": "BTCUSDT"},
        {"symbol": "BTCUSDT", "status": None},
        {"symbol": "BTCUSDT", "status": ""},
    ],
)
def test_validate_symbol_invalid_information(monkeypatch, exchange_info):
    instance = _prepare_symbol_validation()

    class FakeClient:
        def get_symbol_info(self, symbol):
            return exchange_info

    monkeypatch.setattr(
        instance,
        "_get_client",
        lambda: FakeClient(),
    )

    assert instance._validate_symbol() is False

    assert "BTCUSDT" not in ConnectBinance._SYMBOL_CACHE
    assert "BTCUSDT" not in ConnectBinance._SYMBOL_LOCKS


@pytest.mark.parametrize(
    "status",
    [
        "BREAK",
        "HALT",
        "PENDING_TRADING",
    ],
)
def test_validate_symbol_not_trading(monkeypatch, status):
    instance = _prepare_symbol_validation()

    class FakeClient:
        def get_symbol_info(self, symbol):
            return {"symbol": symbol, "status": status}

    monkeypatch.setattr(
        instance,
        "_get_client",
        lambda: FakeClient(),
    )

    assert instance._validate_symbol() is False

    # Exchange information is cached even when status is not TRADING.
    assert "BTCUSDT" in ConnectBinance._SYMBOL_CACHE
    assert "BTCUSDT" not in ConnectBinance._SYMBOL_LOCKS


def test_validate_symbol_connection_error(monkeypatch):
    instance = _prepare_symbol_validation()

    class FakeClient:
        def get_symbol_info(self, symbol):
            raise strategies.ConnectionError("Network unavailable")

    monkeypatch.setattr(
        instance,
        "_get_client",
        lambda: FakeClient(),
    )

    assert instance._validate_symbol() is False

    assert "BTCUSDT" not in ConnectBinance._SYMBOL_CACHE
    assert "BTCUSDT" not in ConnectBinance._SYMBOL_LOCKS


def _make_remove_incomplete_instance():
    instance = ConnectBinance.__new__(ConnectBinance)

    index = pd.date_range(
        start="2024-01-01",
        periods=5,
        freq="1h",
        tz="UTC",
        name="Date"
    )

    instance.indicator_data = pd.DataFrame(
        {
            "Open Time": index.asi8 // 1_000_000,
            "Close Time": (
                (index + pd.Timedelta(hours=1)).asi8 // 1_000_000
            ) - 1,
        },
        index=index
    )

    instance.data = None
    instance._requested_start = pd.Timestamp("2024-01-01 01:00", tz="UTC")
    instance._requested_stop = pd.Timestamp("2024-01-01 04:00", tz="UTC")

    return instance


def _mock_current_time(monkeypatch, current_time):
    class FakeTimestamp:
        @staticmethod
        def now(tz=None):
            return current_time

    class FakePandas:
        Timestamp = FakeTimestamp

    monkeypatch.setattr(strategies, "pd", FakePandas)


def test_remove_incomplete_candle_no_indicator_data():
    instance = _make_remove_incomplete_instance()
    instance.indicator_data = None

    assert instance._remove_incomplete_candle() is False


def test_remove_incomplete_candle_empty_indicator_data():
    instance = _make_remove_incomplete_instance()
    instance.indicator_data = pd.DataFrame()

    assert instance._remove_incomplete_candle() is False


def test_remove_incomplete_candle_all_completed(monkeypatch):
    instance = _make_remove_incomplete_instance()

    _mock_current_time(
        monkeypatch,
        pd.Timestamp("2024-01-02", tz="UTC")
    )

    assert instance._remove_incomplete_candle() is True

    # indicator_data must retain all five candles.
    assert len(instance.indicator_data) == 5

    # data must contain only the requested time range.
    assert len(instance.data) == 3

    assert instance.data.index[0] == pd.Timestamp(
        "2024-01-01 01:00", tz="UTC"
    )

    assert instance.data.index[-1] == pd.Timestamp(
        "2024-01-01 03:00", tz="UTC"
    )


def test_remove_incomplete_candle_removes_incomplete_and_following(
    monkeypatch,
    capsys
):
    instance = _make_remove_incomplete_instance()

    _mock_current_time(
        monkeypatch,
        pd.Timestamp("2024-01-01 03:00", tz="UTC")
    )

    assert instance._remove_incomplete_candle() is True

    # The candles at 03:00 and 04:00 must be removed.
    assert len(instance.indicator_data) == 3

    assert instance.indicator_data.index[-1] == pd.Timestamp(
        "2024-01-01 02:00", tz="UTC"
    )

    # Only candles inside the requested range remain in data.
    assert len(instance.data) == 2

    output = capsys.readouterr().out
    assert "Removed 2 incomplete candle(s)." in output


def test_remove_incomplete_candle_all_incomplete(monkeypatch):
    instance = _make_remove_incomplete_instance()

    _mock_current_time(
        monkeypatch,
        pd.Timestamp("2024-01-01 00:00", tz="UTC")
    )

    assert instance._remove_incomplete_candle() is False

    assert instance.indicator_data.empty


def test_remove_incomplete_candle_no_data_in_requested_range(
    monkeypatch
):
    instance = _make_remove_incomplete_instance()

    instance._requested_start = pd.Timestamp(
        "2024-01-01 06:00", tz="UTC"
    )
    instance._requested_stop = pd.Timestamp(
        "2024-01-01 07:00", tz="UTC"
    )

    _mock_current_time(
        monkeypatch,
        pd.Timestamp("2024-01-02", tz="UTC")
    )

    assert instance._remove_incomplete_candle() is False

    # The original completed indicator data must remain intact.
    assert len(instance.indicator_data) == 5
    assert instance.data.empty


def _make_fetch_klines_instance():
    instance = ConnectBinance.__new__(ConnectBinance)

    instance._currency = "BTCUSDT"
    instance._start_time = "2024-01-01 00:00:00"
    instance._stop_time = "2024-01-01 03:00:00"
    instance._timeframe_label = "1h"
    instance._timeframe = ConnectBinance._TIMEFRAMES["1h"]
    instance._warmup_candles = 0

    return instance


def _make_kline(open_time, close_time=None):
    if close_time is None:
        close_time = open_time + 3_599_999

    return [
        open_time,
        "100",
        "105",
        "95",
        "102",
        "10",
        close_time,
        "1000",
        100,
        "5",
        "500",
        "0"
    ]


def test_fetch_klines_single_batch(monkeypatch):
    instance = _make_fetch_klines_instance()

    klines = [
        _make_kline(1704067200000),
        _make_kline(1704070800000),
    ]

    calls = []

    def fake_request(start_ms, stop_ms):
        calls.append((start_ms, stop_ms))

        if len(calls) == 1:
            return klines

        return []

    monkeypatch.setattr(instance, "_request_klines", fake_request)

    result = instance._fetch_klines()

    expected_start = pd.Timestamp(
        "2024-01-01", tz="UTC"
    ).value // 1_000_000

    expected_stop = (
        pd.Timestamp("2024-01-01 03:00:00", tz="UTC").value
        // 1_000_000
    ) - 1

    assert result == klines
    assert calls == [
        (expected_start, expected_stop),
        (1704074400000, expected_stop)
    ]


def test_fetch_klines_multiple_batches(monkeypatch):
    instance = _make_fetch_klines_instance()

    first_batch = [
        _make_kline(1704067200000),
        _make_kline(1704070800000),
    ]

    second_batch = [
        _make_kline(1704074400000),
    ]

    batches = [first_batch, second_batch]
    calls = []

    def fake_request(start_ms, stop_ms):
        calls.append((start_ms, stop_ms))
        return batches.pop(0)

    monkeypatch.setattr(instance, "_request_klines", fake_request)

    result = instance._fetch_klines()

    assert result == first_batch + second_batch
    assert len(calls) == 2

    # The second request must start after the first batch's last close.
    assert calls[1][0] == first_batch[-1][6] + 1


def test_fetch_klines_empty_response(monkeypatch):
    instance = _make_fetch_klines_instance()

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: []
    )

    assert instance._fetch_klines() == []


def test_fetch_klines_empty_response_after_data(monkeypatch):
    instance = _make_fetch_klines_instance()

    first_batch = [
        _make_kline(1704067200000),
    ]

    responses = [first_batch, []]

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: responses.pop(0)
    )

    assert instance._fetch_klines() == first_batch


def test_fetch_klines_request_failure(monkeypatch):
    instance = _make_fetch_klines_instance()

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: None
    )

    assert instance._fetch_klines() is None


def test_fetch_klines_failure_after_first_batch(monkeypatch):
    instance = _make_fetch_klines_instance()

    first_batch = [
        _make_kline(1704067200000),
    ]

    responses = [first_batch, None]

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: responses.pop(0)
    )

    assert instance._fetch_klines() is None


def test_fetch_klines_more_than_1000_candles(monkeypatch):
    instance = _make_fetch_klines_instance()

    batch = [
        _make_kline(1704067200000 + i * 3_600_000)
        for i in range(1001)
    ]

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: batch
    )

    assert instance._fetch_klines() is None


@pytest.mark.parametrize(
    "invalid_kline",
    [
        [1704067200000],
        "invalid",
        None,
        tuple(range(11)),
        tuple(range(13)),
    ]
)
def test_fetch_klines_invalid_structure(monkeypatch, invalid_kline):
    instance = _make_fetch_klines_instance()

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: [invalid_kline]
    )

    assert instance._fetch_klines() is None


@pytest.mark.parametrize(
    "invalid_timestamp",
    [
        None,
        True,
        1704067200000.5,
        "1704067200000.5",
        "invalid",
    ]
)
def test_fetch_klines_invalid_open_timestamp(
    monkeypatch,
    invalid_timestamp
):
    instance = _make_fetch_klines_instance()

    kline = _make_kline(1704067200000)
    kline[0] = invalid_timestamp

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: [kline]
    )

    assert instance._fetch_klines() is None


@pytest.mark.parametrize(
    "timestamps",
    [
        [1704067200000, 1704070800000, 1704070800000],
        [1704067200000, 1704074400000, 1704070800000],
    ]
)
def test_fetch_klines_unordered_or_duplicate_batch(
    monkeypatch,
    timestamps
):
    instance = _make_fetch_klines_instance()

    batch = [_make_kline(timestamp) for timestamp in timestamps]

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: batch
    )

    assert instance._fetch_klines() is None


def test_fetch_klines_candle_beyond_requested_range(monkeypatch):
    instance = _make_fetch_klines_instance()

    batch = [
        _make_kline(1704067200000),
        _make_kline(1704078000000),
    ]

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: batch
    )

    assert instance._fetch_klines() is None


def test_fetch_klines_candle_before_requested_range(monkeypatch):
    instance = _make_fetch_klines_instance()

    batch = [
        _make_kline(1704063600000),
    ]

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: batch
    )

    assert instance._fetch_klines() is None


def test_fetch_klines_overlapping_batches(monkeypatch):
    instance = _make_fetch_klines_instance()

    first_batch = [
        _make_kline(1704067200000),
        _make_kline(1704070800000),
    ]

    second_batch = [
        _make_kline(1704074400000 - 1_000_000),
    ]

    responses = [first_batch, second_batch]

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: responses.pop(0)
    )

    assert instance._fetch_klines() is None


@pytest.mark.parametrize(
    "close_time",
    [
        None,
        True,
        1704070799999.5,
        "invalid",
    ]
)
def test_fetch_klines_invalid_close_timestamp(
    monkeypatch,
    close_time
):
    instance = _make_fetch_klines_instance()

    kline = _make_kline(1704067200000)
    kline[6] = close_time

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: [kline]
    )

    assert instance._fetch_klines() is None


def test_fetch_klines_close_before_open(monkeypatch):
    instance = _make_fetch_klines_instance()

    batch = [
        _make_kline(
            1704067200000,
            close_time=1704067199999
        )
    ]

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: batch
    )

    assert instance._fetch_klines() is None


def test_fetch_klines_unordered_close_times(monkeypatch):
    instance = _make_fetch_klines_instance()

    batch = [
        _make_kline(1704067200000, 1704070799999),
        _make_kline(1704070800000, 1704070799998),
    ]

    monkeypatch.setattr(
        instance,
        "_request_klines",
        lambda start_ms, stop_ms: batch
    )

    assert instance._fetch_klines() is None


def test_debug_fetch_klines_timeframe():
    instance = _make_fetch_klines_instance()

    print("\n_TIMEFRAMES['1h']:", ConnectBinance._TIMEFRAMES["1h"])
    print("_TIMEFRAME_DELTAS keys:", ConnectBinance._TIMEFRAME_DELTAS.keys())
    print("instance._timeframe:", repr(instance._timeframe))
    print("instance._timeframe_label:", repr(instance._timeframe_label))
    print("timeframe in deltas:", instance._timeframe in ConnectBinance._TIMEFRAME_DELTAS)
















