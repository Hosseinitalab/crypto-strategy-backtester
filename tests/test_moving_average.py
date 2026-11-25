import pytest
import pandas as pd

from types import SimpleNamespace
from strategies import Strategy, MovingAverage
from strategies import PositionSide, ExitReason



@pytest.fixture
def moving_average_strategy():
    instance = MovingAverage.__new__(MovingAverage)

    instance._trade_df = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0, 100.0],
            "High": [101.0, 101.0, 101.0, 101.0],
            "Low": [99.0, 99.0, 99.0, 99.0],
            "Close": [100.0, 100.0, 100.0, 100.0],
            "SMA-Close-5": [10.0, 10.0, 9.0, 9.0],
            "SMA-Close-20": [10.0, 9.0, 10.0, 10.0],
        }
    )

    instance._price_data = {
        column: instance._trade_df[column].to_numpy()
        for column in ("Open", "High", "Low", "Close")
    }

    instance._statistics = {
        "tp": 0.05,
        "sl": 0.02,
    }

    instance._price = "Close"
    instance._windows = (5, 20)
    instance.position = None

    return instance


def test_get_exit_signal_delegates_to_tp_sl_method(
    moving_average_strategy,
):
    expected = ExitReason.STOP_LOSS
    calls = []

    def mock_tp_sl(i, tp, sl):
        calls.append((i, tp, sl))
        return expected

    moving_average_strategy._get_tp_sl_exit_signal = mock_tp_sl

    result = moving_average_strategy._get_exit_signal(
        2, 0.05, 0.02
    )

    assert result == expected
    assert calls == [(2, 0.05, 0.02)]


@pytest.mark.parametrize(
    "side, reason, open_price, expected_price",
    [
        # Long Take Profit
        (PositionSide.LONG, ExitReason.TAKE_PROFIT, 100.0, 105.0),
        (PositionSide.LONG, ExitReason.TAKE_PROFIT, 110.0, 110.0),

        # Long Stop Loss
        (PositionSide.LONG, ExitReason.STOP_LOSS, 100.0, 98.0),
        (PositionSide.LONG, ExitReason.STOP_LOSS, 90.0, 90.0),

        # Short Take Profit
        (PositionSide.SHORT, ExitReason.TAKE_PROFIT, 100.0, 95.0),
        (PositionSide.SHORT, ExitReason.TAKE_PROFIT, 90.0, 90.0),

        # Short Stop Loss
        (PositionSide.SHORT, ExitReason.STOP_LOSS, 100.0, 102.0),
        (PositionSide.SHORT, ExitReason.STOP_LOSS, 110.0, 110.0),
    ],
)
def test_get_exit_price_for_tp_and_sl(
    moving_average_strategy,
    side,
    reason,
    open_price,
    expected_price,
):
    moving_average_strategy.position = SimpleNamespace(
        side=side,
        entry_price=100.0,
        liquidation_price=50.0 if side == PositionSide.LONG else 150.0,
    )

    moving_average_strategy._trade_df.loc[2, "Open"] = open_price

    result = moving_average_strategy._get_exit_price(2, reason)

    assert result == pytest.approx(expected_price)


@pytest.mark.parametrize(
    "side, liquidation_price",
    [
        (PositionSide.LONG, 50.25),
        (PositionSide.SHORT, 149.75),
    ],
)
def test_get_exit_price_for_liquidation(
    moving_average_strategy,
    side,
    liquidation_price,
):
    moving_average_strategy.position = SimpleNamespace(
        side=side,
        liquidation_price=liquidation_price,
    )

    result = moving_average_strategy._get_exit_price(
        2, ExitReason.LIQUIDATION
    )

    assert result == liquidation_price


def test_get_exit_price_raises_for_unsupported_reason(
    moving_average_strategy,
):
    moving_average_strategy.position = SimpleNamespace(
        side=PositionSide.LONG,
        entry_price=100.0,
        liquidation_price=50.0,
    )

    with pytest.raises(ValueError, match="Unsupported exit reason"):
        moving_average_strategy._get_exit_price(
            2, ExitReason.FINAL_PRICE
        )


@pytest.mark.parametrize(
    "side, old_short, old_long, new_short, new_long, expected",
    [
        (
            PositionSide.LONG,
            10.0, 9.0,
            8.0, 9.0,
            ExitReason.MAVG_INVERSE_CROSSOVER,
        ),
        (
            PositionSide.SHORT,
            8.0, 9.0,
            10.0, 9.0,
            ExitReason.MAVG_CROSSOVER,
        ),
    ],
)
def test_pre_open_exit_signal_detects_inverse_crossover(
    moving_average_strategy,
    side,
    old_short,
    old_long,
    new_short,
    new_long,
    expected,
):
    moving_average_strategy.position = SimpleNamespace(side=side)

    moving_average_strategy._trade_df.loc[
        1, "SMA-Close-5"
    ] = old_short
    moving_average_strategy._trade_df.loc[
        1, "SMA-Close-20"
    ] = old_long

    moving_average_strategy._trade_df.loc[
        2, "SMA-Close-5"
    ] = new_short
    moving_average_strategy._trade_df.loc[
        2, "SMA-Close-20"
    ] = new_long

    result = moving_average_strategy._get_pre_open_exit_signal(2)

    assert result == expected


@pytest.mark.parametrize(
    "side",
    [PositionSide.LONG, PositionSide.SHORT],
)
def test_pre_open_exit_signal_returns_none_without_crossover(
    moving_average_strategy,
    side,
):
    moving_average_strategy.position = SimpleNamespace(side=side)

    moving_average_strategy._trade_df.loc[
        1, ["SMA-Close-5", "SMA-Close-20"]
    ] = [8.0, 10.0]

    moving_average_strategy._trade_df.loc[
        2, ["SMA-Close-5", "SMA-Close-20"]
    ] = [9.0, 10.0]

    result = moving_average_strategy._get_pre_open_exit_signal(2)

    assert result is None


def test_pre_open_exit_signal_returns_none_without_position(
    moving_average_strategy,
):
    moving_average_strategy.position = None

    result = moving_average_strategy._get_pre_open_exit_signal(2)

    assert result is None

@pytest.fixture
def moving_average_backtest_runner():
    instance = MovingAverage.__new__(MovingAverage)

    instance._trade_df = pd.DataFrame(
        {
            "Open": [100, 100, 100, 100, 100],
            "High": [101, 101, 101, 101, 101],
            "Low": [99, 99, 99, 99, 99],
            "Close": [100, 101, 102, 103, 104],

            # SMA values will be adjusted in individual tests.
            "SMA-Close-5": [10, 10, 10, 10, 10],
            "SMA-Close-20": [9, 9, 9, 9, 9],
        },
        index=pd.date_range(
            "2024-01-01",
            periods=5,
            freq="h",
            tz="UTC",
        ),
    )

    instance._price_data = {
        column: instance._trade_df[column].to_numpy()
        for column in ("Open", "High", "Low", "Close")
    }

    instance.position = None
    instance._equity_curve = [1000.0, 1000.0]
    instance._trades_info = []

    instance._statistics = {
        "capital": 1000.0,
        "initial-capital": 1000.0,
        "tp": 0.05,
        "sl": 0.02,
        "commission-rate": 0.001,
    }

    instance._ready = True
    instance._price = "Close"
    instance._windows = (5, 20)

    instance.recorded_entries = []
    instance.recorded_trades = []
    instance.closed_positions = []
    instance.finalized = False

    instance._is_consecutive_candles = lambda i: True

    # Keep the real MovingAverage pre-open exit logic.
    # Isolate this test from intrabar TP/SL and open-gap exits.
    instance._get_open_exit_signal = lambda i, tp, sl: None
    instance._get_exit_signal = lambda i, tp, sl: None

    # instance._get_entry_signal = lambda i: None
    instance._get_entry_candle_exit_signal = lambda i, tp, sl: None

    def open_position(side, price, margin_portion, commission_rate):
        return SimpleNamespace(
            side=side,
            entry_price=price,
            liquidation_price=50.0 if side == PositionSide.LONG else 150.0,
        )

    instance._open_position = open_position

    def record_entry(price, date, side):
        instance.recorded_entries.append((price, date, side))

    instance._record_entry = record_entry

    def close_position(price, reason):
        instance.closed_positions.append((price, reason))
        instance.position = None

        return SimpleNamespace(
            exit_price=price,
            reason=reason,
        )

    instance._close_position = close_position

    def record_trade(result, date):
        instance.recorded_trades.append((result, date))

    instance._record_trade = record_trade

    def update_equity(price):
        instance._equity_curve.append(1000.0 + price)

    instance._update_equity = update_equity

    def finalize_backtest():
        instance.finalized = True

    instance._finalize_backtest = finalize_backtest

    return instance


def test_backtest_closes_long_on_inverse_crossover(
    moving_average_backtest_runner,
):
    strategy = moving_average_backtest_runner
    strategy._get_entry_signal = lambda i: None

    strategy.position = SimpleNamespace(
        side=PositionSide.LONG,
        entry_price=100.0,
        liquidation_price=50.0,
    )

    # Previous candle: short SMA above long SMA.
    strategy._trade_df.loc[
        strategy._trade_df.index[0],
        ["SMA-Close-5", "SMA-Close-20"]
    ] = [11.0, 10.0]

    # Current candle: short SMA crosses below long SMA.
    strategy._trade_df.loc[
        strategy._trade_df.index[1],
        ["SMA-Close-5", "SMA-Close-20"]
    ] = [9.0, 10.0]

    result = strategy._run_backtest(
        margin_portion=0.2,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    )

    assert result is True
    assert len(strategy.closed_positions) == 1

    exit_price, exit_reason = strategy.closed_positions[0]

    assert exit_price == 100.0
    assert exit_reason == ExitReason.MAVG_INVERSE_CROSSOVER

    assert len(strategy.recorded_trades) == 1
    assert strategy.position is None
    assert strategy.finalized is True


def test_backtest_closes_short_on_crossover(
    moving_average_backtest_runner,
):
    strategy = moving_average_backtest_runner

    strategy.position = SimpleNamespace(
        side=PositionSide.SHORT,
        entry_price=100.0,
        liquidation_price=150.0,
    )

    # Previous candle: short SMA below long SMA.
    strategy._trade_df.loc[
        strategy._trade_df.index[0],
        ["SMA-Close-5", "SMA-Close-20"]
    ] = [9.0, 10.0]

    # Current candle: short SMA crosses above long SMA.
    strategy._trade_df.loc[
        strategy._trade_df.index[1],
        ["SMA-Close-5", "SMA-Close-20"]
    ] = [11.0, 10.0]

    result = strategy._run_backtest(
        margin_portion=0.2,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    )

    assert result is True
    assert len(strategy.closed_positions) == 1

    exit_price, exit_reason = strategy.closed_positions[0]

    assert exit_price == 100.0
    assert exit_reason == ExitReason.MAVG_CROSSOVER

    assert len(strategy.recorded_trades) == 1
    assert strategy.position is None
    assert strategy.finalized is True


def test_backtest_opens_and_closes_consecutive_positions(
    moving_average_backtest_runner,
):
    strategy = moving_average_backtest_runner

    # No initial position.
    strategy.position = None

    # Add one more candle so the second position can be opened
    # before the final candle.
    last_index = strategy._trade_df.index[-1] + pd.Timedelta(hours=1)

    strategy._trade_df.loc[last_index] = strategy._trade_df.iloc[-1].copy()
    strategy._trade_df.loc[last_index, "Close"] = 105.0

    # Synchronize price arrays with the updated DataFrame.
    strategy._price_data = {
        column: strategy._trade_df[column].to_numpy()
        for column in ("Open", "High", "Low", "Close")
    }

    # Candle 0 -> 1: bullish crossover (LONG entry).
    strategy._trade_df.loc[
        strategy._trade_df.index[0],
        ["SMA-Close-5", "SMA-Close-20"],
    ] = [9.0, 10.0]

    strategy._trade_df.loc[
        strategy._trade_df.index[1],
        ["SMA-Close-5", "SMA-Close-20"],
    ] = [11.0, 10.0]

    # Candle 1 -> 2: bearish crossover (close LONG).
    strategy._trade_df.loc[
        strategy._trade_df.index[2],
        ["SMA-Close-5", "SMA-Close-20"],
    ] = [9.0, 10.0]

    # Candle 2 -> 3: bullish crossover (open another LONG).
    strategy._trade_df.loc[
        strategy._trade_df.index[3],
        ["SMA-Close-5", "SMA-Close-20"],
    ] = [11.0, 10.0]

    # Avoid final-candle entry.
    strategy._trade_df.loc[
        strategy._trade_df.index[4],
        ["SMA-Close-5", "SMA-Close-20"],
    ] = [11.0, 10.0]

    result = strategy._run_backtest(
        margin_portion=0.2,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    )

    assert result is True

    # First LONG and second LONG should both be recorded.
    assert len(strategy.recorded_entries) == 2
    assert all(
        entry[2] == PositionSide.LONG
        for entry in strategy.recorded_entries
    )

    # First position closes through inverse crossover.
    # Second position closes at the final candle.
    assert len(strategy.closed_positions) == 2

    assert strategy.closed_positions[0] == (
        100.0,
        ExitReason.MAVG_INVERSE_CROSSOVER,
    )

    assert strategy.closed_positions[1] == (
        105.0,
        ExitReason.FINAL_PRICE,
    )

    assert len(strategy.recorded_trades) == 2
    assert strategy.position is None
    assert strategy.finalized is True


@pytest.fixture
def sma_strategy():
    instance = MovingAverage.__new__(MovingAverage)

    instance._data = pd.DataFrame(
        {
            "Open": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "High": [11.0, 21.0, 31.0, 41.0, 51.0, 61.0],
            "Low": [9.0, 19.0, 29.0, 39.0, 49.0, 59.0],
            "Close": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        },
        index=pd.date_range(
            "2024-01-01",
            periods=6,
            freq="h",
            tz="UTC",
        ),
    )

    instance._sma = {
        "Low": [],
        "High": [],
        "Open": [],
        "Close": [],
    }

    instance._PRICE_TYPE = ("Low", "High", "Open", "Close")
    instance._ready = True
    instance._timeframe = "1h"
    instance._timeframe_delta = pd.Timedelta(hours=1)

    return instance


def test_add_sma_rejects_non_dict(sma_strategy):
    assert sma_strategy.add_sma(None) is False


def test_add_sma_rejects_when_data_not_ready(sma_strategy):
    sma_strategy._ready = False

    assert sma_strategy.add_sma({"Close": [3]}) is False


def test_add_sma_rejects_unsupported_price(sma_strategy):
    assert sma_strategy.add_sma({"Volume": [3]}) is False


@pytest.mark.parametrize(
    "windows",
    [
        5,
        "5",
        None,
    ],
)
def test_add_sma_rejects_invalid_window_container(
    sma_strategy,
    windows,
):
    assert sma_strategy.add_sma({"Close": windows}) is False


@pytest.mark.parametrize(
    "window",
    [
        0,
        -1,
        2.5,
        float("inf"),
        float("nan"),
        True,
        "invalid",
        None,
    ],
)
def test_add_sma_rejects_invalid_window(sma_strategy, window):
    assert sma_strategy.add_sma({"Close": [window]}) is False


def test_add_sma_creates_new_column(sma_strategy):
    result = sma_strategy.add_sma({"Close": [3]})

    assert result is True
    assert "SMA-Close-3" in sma_strategy._data.columns
    assert sma_strategy._sma["Close"] == [3]

    expected = pd.Series(
        [float("nan"), float("nan"), 20.0, 30.0, 40.0, 50.0],
        index=sma_strategy._data.index,
    )

    pd.testing.assert_series_equal(
        sma_strategy._data["SMA-Close-3"],
        expected.rename("SMA-Close-3"),
    )


def test_add_sma_creates_multiple_columns(sma_strategy):
    result = sma_strategy.add_sma(
        {
            "Close": [5, 2],
            "Open": [3],
            "High": [2],
        }
    )

    assert result is True

    assert "SMA-Close-2" in sma_strategy._data.columns
    assert "SMA-Close-5" in sma_strategy._data.columns
    assert "SMA-Open-3" in sma_strategy._data.columns
    assert "SMA-High-2" in sma_strategy._data.columns

    assert sma_strategy._sma["Close"] == [2, 5]
    assert sma_strategy._sma["Open"] == [3]
    assert sma_strategy._sma["High"] == [2]


def test_add_sma_does_not_duplicate_existing_column(sma_strategy):
    assert sma_strategy.add_sma({"Close": [3]}) is True

    original_values = sma_strategy._data["SMA-Close-3"].copy()

    result = sma_strategy.add_sma({"Close": [3]})

    assert result is False
    assert sma_strategy._sma["Close"] == [3]

    pd.testing.assert_series_equal(
        sma_strategy._data["SMA-Close-3"],
        original_values,
    )


def test_add_sma_returns_false_when_all_columns_exist(sma_strategy):
    sma_strategy._data["SMA-Close-3"] = 123.0

    result = sma_strategy.add_sma({"Close": [3]})

    assert result is False
    assert sma_strategy._data["SMA-Close-3"].eq(123.0).all()
    assert sma_strategy._sma["Close"] == []


def test_add_sma_deduplicates_windows(sma_strategy):
    result = sma_strategy.add_sma({"Close": [3, 3, 3]})

    assert result is True
    assert sma_strategy._sma["Close"] == [3]
    assert list(sma_strategy._data.columns).count("SMA-Close-3") == 1


def test_add_sma_does_not_partially_modify_data_on_invalid_input(
    sma_strategy,
):
    original_data = sma_strategy._data.copy(deep=True)
    original_sma = {
        price: windows.copy()
        for price, windows in sma_strategy._sma.items()
    }

    result = sma_strategy.add_sma(
        {
            "Close": [3],
            "Open": [0],
        }
    )

    assert result is False

    pd.testing.assert_frame_equal(sma_strategy._data, original_data)
    assert sma_strategy._sma == original_sma


def test_calculate_sma_returns_correct_rolling_average(sma_strategy):
    result = sma_strategy._MovingAverage__calculate_sma(
        sma_strategy._data["Close"],
        3,
    )

    expected = pd.Series(
        [float("nan"), float("nan"), 20.0, 30.0, 40.0, 50.0],
        index=sma_strategy._data.index,
        name="Close",
    )

    pd.testing.assert_series_equal(result, expected)


def test_calculate_sma_resets_after_time_gap(sma_strategy):
    # Introduce a two-hour gap between the third and fourth candles.
    sma_strategy._data.index = pd.DatetimeIndex(
        [
            "2024-01-01 00:00:00+00:00",
            "2024-01-01 01:00:00+00:00",
            "2024-01-01 02:00:00+00:00",
            "2024-01-01 04:00:00+00:00",
            "2024-01-01 05:00:00+00:00",
            "2024-01-01 06:00:00+00:00",
        ]
    )

    result = sma_strategy._MovingAverage__calculate_sma(
        sma_strategy._data["Close"],
        3,
    )

    expected = pd.Series(
        [
            float("nan"),
            float("nan"),
            20.0,
            float("nan"),
            float("nan"),
            50.0,
        ],
        index=sma_strategy._data.index,
        name="Close",
    )

    pd.testing.assert_series_equal(result, expected)


def test_calculate_sma_uses_month_offset_for_one_month_timeframe(
    sma_strategy,
):
    sma_strategy._timeframe = "1M"

    sma_strategy._data.index = pd.DatetimeIndex(
        [
            "2024-01-31 00:00:00+00:00",
            "2024-02-29 00:00:00+00:00",
            "2024-03-29 00:00:00+00:00",
            "2024-04-29 00:00:00+00:00",
            "2024-05-29 00:00:00+00:00",
            "2024-06-29 00:00:00+00:00",
        ]
    )

    result = sma_strategy._MovingAverage__calculate_sma(
        sma_strategy._data["Close"],
        2,
    )

    expected = pd.Series(
        [
            float("nan"),
            15.0,
            25.0,
            35.0,
            45.0,
            55.0,
        ],
        index=sma_strategy._data.index,
        name="Close",
    )

    pd.testing.assert_series_equal(result, expected)


@pytest.mark.parametrize(
    "price, windows",
    [
        ("Close", (5, 20)),
        ("Open", (10, 30)),
        ("High", (20, 5)),  # ترتیب ورودی مهم نیست
        ("Low", (5.0, 20.0)),
    ],
)
def test_test_crossover_accepts_valid_inputs(sma_strategy, price, windows):
    short_window, long_window = sorted(windows)

    sma_strategy._data[f"SMA-{price}-{short_window}"] = 1.0
    sma_strategy._data[f"SMA-{price}-{long_window}"] = 2.0

    result = sma_strategy._MovingAverage__test_crossover(price, windows)

    assert result is True


@pytest.mark.parametrize(
    "price",
    [
        None,
        123,
        "",
        "Volume",
        "close",
    ],
)
def test_test_crossover_rejects_invalid_price(sma_strategy, price):
    result = sma_strategy._MovingAverage__test_crossover(
        price,
        (5, 20),
    )

    assert result is False


@pytest.mark.parametrize(
    "windows",
    [
        [5, 20],
        "5,20",
        5,
        None,
    ],
)
def test_test_crossover_rejects_non_tuple_windows(sma_strategy, windows):
    result = sma_strategy._MovingAverage__test_crossover(
        "Close",
        windows,
    )

    assert result is False


@pytest.mark.parametrize(
    "windows",
    [
        (),
        (5,),
        (5, 10, 20),
    ],
)
def test_test_crossover_rejects_invalid_number_of_windows(
    sma_strategy,
    windows,
):
    result = sma_strategy._MovingAverage__test_crossover(
        "Close",
        windows,
    )

    assert result is False


@pytest.mark.parametrize(
    "windows",
    [
        (0, 20),
        (-5, 20),
        (5, -20),
        (2.5, 20),
        (5, 20.5),
        (True, 20),
        (5, False),
        (float("inf"), 20),
        (float("nan"), 20),
        ("5", 20),
        (None, 20),
    ],
)
def test_test_crossover_rejects_invalid_window_values(
    sma_strategy,
    windows,
):
    result = sma_strategy._MovingAverage__test_crossover(
        "Close",
        windows,
    )

    assert result is False


@pytest.mark.parametrize(
    "windows",
    [
        (5, 5),
        (20, 20),
        (5.0, 5),
    ],
)
def test_test_crossover_rejects_equal_windows(sma_strategy, windows):
    result = sma_strategy._MovingAverage__test_crossover(
        "Close",
        windows,
    )

    assert result is False


def test_test_crossover_rejects_missing_short_sma_column(sma_strategy):
    sma_strategy._data["SMA-Close-20"] = 1.0

    result = sma_strategy._MovingAverage__test_crossover(
        "Close",
        (5, 20),
    )

    assert result is False


def test_test_crossover_rejects_missing_long_sma_column(sma_strategy):
    sma_strategy._data["SMA-Close-5"] = 1.0

    result = sma_strategy._MovingAverage__test_crossover(
        "Close",
        (5, 20),
    )

    assert result is False


def test_test_crossover_rejects_when_both_sma_columns_are_missing(
    sma_strategy,
):
    result = sma_strategy._MovingAverage__test_crossover(
        "Close",
        (5, 20),
    )

    assert result is False


@pytest.fixture
def init_backtest_strategy():
    instance = MovingAverage.__new__(MovingAverage)

    instance._ready = True

    instance._data = pd.DataFrame(
        {
            "Open": [10.0, 20.0, 30.0, 40.0, 50.0],
            "High": [11.0, 21.0, 31.0, 41.0, 51.0],
            "Low": [9.0, 19.0, 29.0, 39.0, 49.0],
            "Close": [10.0, 20.0, 30.0, 40.0, 50.0],
            "SMA-Close-5": [float("nan"), 15.0, 25.0, 35.0, 45.0],
            "SMA-Close-20": [float("nan"), float("nan"), 20.0, 30.0, 40.0],
        },
        index=pd.date_range(
            "2024-01-01",
            periods=5,
            freq="h",
            tz="UTC",
        ),
    )

    instance._statistics = {}

    instance.crossover_valid = True
    instance.init_valid = True
    instance.trade_data_valid = True

    instance.crossover_calls = []
    instance.init_calls = []
    instance.trade_data_calls = []

    instance._MovingAverage__test_crossover = (
        lambda price, windows: (
            instance.crossover_calls.append((price, windows))
            or instance.crossover_valid
        )
    )

    instance._init_backtest = (
        lambda *args: (
            instance.init_calls.append(args)
            or instance.init_valid
        )
    )

    def set_trade_data(data):
        instance.trade_data_calls.append(data.copy())

        if instance.trade_data_valid:
            instance._trade_df = data.copy()

        return instance.trade_data_valid

    instance._set_trade_data = set_trade_data

    return instance


def test_init_backtest_rejects_when_data_is_not_ready(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy
    strategy._ready = False

    result = strategy._MovingAverage__init_backtest(
        1000, "Close", (5, 20), 0.05, 0.02, 0.001, 1, 1
    )

    assert result is False
    assert strategy.crossover_calls == []
    assert strategy.init_calls == []
    assert strategy.trade_data_calls == []


def test_init_backtest_rejects_invalid_crossover(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy
    strategy.crossover_valid = False

    result = strategy._MovingAverage__init_backtest(
        1000, "Close", (5, 20), 0.05, 0.02, 0.001, 1, 1
    )

    assert result is False
    assert strategy.crossover_calls == [("Close", (5, 20))]
    assert strategy.init_calls == []
    assert strategy.trade_data_calls == []


def test_init_backtest_rejects_failed_base_initialization(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy
    strategy.init_valid = False

    result = strategy._MovingAverage__init_backtest(
        1000, "Close", (5, 20), 0.05, 0.02, 0.001, 2, 3
    )

    assert result is False
    assert strategy.crossover_calls == [("Close", (5, 20))]
    assert strategy.init_calls == [
        (1000, 0.05, 0.02, 0.001, 2, 3)
    ]
    assert strategy.trade_data_calls == []


def test_init_backtest_rejects_failed_trade_data_setup(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy
    strategy.trade_data_valid = False

    result = strategy._MovingAverage__init_backtest(
        1000, "Close", (5, 20), 0.05, 0.02, 0.001, 1, 1
    )

    assert result is False
    assert len(strategy.trade_data_calls) == 1

    assert strategy._windows is not None if hasattr(strategy, "_windows") else True
    assert strategy._price is not None if hasattr(strategy, "_price") else True


def test_init_backtest_sorts_sma_windows(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy

    result = strategy._MovingAverage__init_backtest(
        1000, "Close", (20, 5), 0.05, 0.02, 0.001, 1, 1
    )

    assert result is True
    assert strategy._windows == (5, 20)
    assert strategy._price == "Close"


def test_init_backtest_sets_crossover_statistic(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy

    result = strategy._MovingAverage__init_backtest(
        1000, "Close", (5, 20), 0.05, 0.02, 0.001, 1, 1
    )

    assert result is True
    assert strategy._statistics["crossover"] == "Close 5-20"


def test_init_backtest_drops_rows_with_nan_sma(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy

    result = strategy._MovingAverage__init_backtest(
        1000, "Close", (5, 20), 0.05, 0.02, 0.001, 1, 1
    )

    assert result is True

    trade_data = strategy.trade_data_calls[0]

    assert len(trade_data) == 3
    assert trade_data.index.equals(strategy._data.index[2:])
    assert not trade_data[["SMA-Close-5", "SMA-Close-20"]].isna().any().any()


def test_init_backtest_passes_correct_data_to_set_trade_data(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy

    result = strategy._MovingAverage__init_backtest(
        1000, "Close", (5, 20), 0.05, 0.02, 0.001, 1, 1
    )

    expected = strategy._data.dropna(
        subset=["SMA-Close-5", "SMA-Close-20"]
    )

    assert result is True
    pd.testing.assert_frame_equal(
        strategy.trade_data_calls[0],
        expected,
    )


def test_init_backtest_initializes_all_base_parameters(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy

    result = strategy._MovingAverage__init_backtest(
        2000, "Close", (5, 20), 0.10, 0.03, 0.002, 2, 3
    )

    assert result is True
    assert strategy.init_calls == [
        (2000, 0.10, 0.03, 0.002, 2, 3)
    ]


def test_init_backtest_calls_dependencies_in_correct_order(
    init_backtest_strategy,
):
    strategy = init_backtest_strategy
    calls = []

    strategy._MovingAverage__test_crossover = (
        lambda price, windows: calls.append("crossover") or True
    )

    strategy._init_backtest = (
        lambda *args: calls.append("base_init") or True
    )

    strategy._set_trade_data = (
        lambda data: calls.append("set_trade_data") or True
    )

    result = strategy._MovingAverage__init_backtest(
        1000, "Close", (5, 20), 0.05, 0.02, 0.001, 1, 1
    )

    assert result is True
    assert calls == [
        "crossover",
        "base_init",
        "set_trade_data",
    ]


@pytest.fixture
def trade_strategy():
    instance = MovingAverage.__new__(MovingAverage)

    instance.inputs_valid = True
    instance.init_valid = True
    instance.backtest_valid = True

    instance.input_calls = []
    instance.init_calls = []
    instance.backtest_calls = []

    instance.check_inputs = (
        lambda *args: (
            instance.input_calls.append(args)
            or instance.inputs_valid
        )
    )

    instance._MovingAverage__init_backtest = (
        lambda *args: (
            instance.init_calls.append(args)
            or instance.init_valid
        )
    )

    instance._run_backtest = (
        lambda *args: (
            instance.backtest_calls.append(args)
            or instance.backtest_valid
        )
    )

    return instance


def test_trade_returns_false_when_input_validation_fails(trade_strategy):
    strategy = trade_strategy
    strategy.inputs_valid = False

    result = strategy.trade("Close", (5, 20))

    assert result is False
    assert len(strategy.input_calls) == 1
    assert strategy.init_calls == []
    assert strategy.backtest_calls == []


def test_trade_returns_false_when_backtest_initialization_fails(
    trade_strategy,
):
    strategy = trade_strategy
    strategy.init_valid = False

    result = strategy.trade("Close", (5, 20))

    assert result is False
    assert len(strategy.input_calls) == 1
    assert len(strategy.init_calls) == 1
    assert strategy.backtest_calls == []


def test_trade_returns_false_when_backtest_execution_fails(
    trade_strategy,
):
    strategy = trade_strategy
    strategy.backtest_valid = False

    result = strategy.trade("Close", (5, 20))

    assert result is False
    assert len(strategy.input_calls) == 1
    assert len(strategy.init_calls) == 1
    assert len(strategy.backtest_calls) == 1


def test_trade_returns_true_when_all_stages_succeed(trade_strategy):
    strategy = trade_strategy

    result = strategy.trade("Close", (5, 20))

    assert result is True
    assert len(strategy.input_calls) == 1
    assert len(strategy.init_calls) == 1
    assert len(strategy.backtest_calls) == 1


def test_trade_passes_correct_parameters_to_check_inputs(trade_strategy):
    strategy = trade_strategy

    strategy.trade(
        price="Close",
        windows=(5, 20),
        margin_portion=0.3,
        initial_capital=2000,
        tp=0.08,
        sl=0.03,
        commission_rate=0.002,
        long_leverage=2,
        short_leverage=3,
    )

    assert strategy.input_calls == [
        (2000, 0.3, 0.08, 0.03, 0.002, 2, 3)
    ]


def test_trade_passes_correct_parameters_to_init_backtest(trade_strategy):
    strategy = trade_strategy

    strategy.trade(
        price="High",
        windows=(10, 30),
        margin_portion=0.3,
        initial_capital=2000,
        tp=0.08,
        sl=0.03,
        commission_rate=0.002,
        long_leverage=2,
        short_leverage=3,
    )

    assert strategy.init_calls == [
        (2000, "High", (10, 30), 0.08, 0.03, 0.002, 2, 3)
    ]


def test_trade_passes_correct_parameters_to_run_backtest(trade_strategy):
    strategy = trade_strategy

    strategy.trade(
        price="Close",
        windows=(5, 20),
        margin_portion=0.4,
        initial_capital=3000,
        tp=0.10,
        sl=0.04,
        commission_rate=0.003,
        long_leverage=2,
        short_leverage=4,
    )

    assert strategy.backtest_calls == [
        (0.4, 0.10, 0.04, 0.003)
    ]


def test_trade_uses_default_parameters(trade_strategy):
    strategy = trade_strategy

    result = strategy.trade("Close", (5, 20))

    assert result is True

    assert strategy.input_calls == [
        (1000, 0.2, 0.05, 0.02, 0.001, 1.0, 1.0)
    ]

    assert strategy.init_calls == [
        (1000, "Close", (5, 20), 0.05, 0.02, 0.001, 1.0, 1.0)
    ]

    assert strategy.backtest_calls == [
        (0.2, 0.05, 0.02, 0.001)
    ]


def test_trade_calls_stages_in_correct_order(trade_strategy):
    strategy = trade_strategy
    calls = []

    strategy.check_inputs = (
        lambda *args: calls.append("check_inputs") or True
    )

    strategy._MovingAverage__init_backtest = (
        lambda *args: calls.append("init_backtest") or True
    )

    strategy._run_backtest = (
        lambda *args: calls.append("run_backtest") or True
    )

    result = strategy.trade("Close", (5, 20))

    assert result is True

    assert calls == [
        "check_inputs",
        "init_backtest",
        "run_backtest",
    ]


@pytest.mark.parametrize(
    "i, expected",
    [
        (1, PositionSide.LONG),
        (2, PositionSide.SHORT),
        (3, None),
    ],
)
def test_get_entry_signal_returns_expected_signal(
    moving_average_strategy,
    i,
    expected,
):
    result = moving_average_strategy._get_entry_signal(i)

    assert result == expected


def test_get_entry_signal_detects_bullish_crossover(
    moving_average_strategy,
):
    strategy = moving_average_strategy

    result = strategy._get_entry_signal(1)

    assert result == PositionSide.LONG


def test_get_entry_signal_detects_bearish_crossover(
    moving_average_strategy,
):
    strategy = moving_average_strategy

    result = strategy._get_entry_signal(2)

    assert result == PositionSide.SHORT


def test_get_entry_signal_returns_none_without_crossover(
    moving_average_strategy,
):
    strategy = moving_average_strategy

    strategy._trade_df.loc[1, "SMA-Close-5"] = 8.0
    strategy._trade_df.loc[1, "SMA-Close-20"] = 10.0
    strategy._trade_df.loc[2, "SMA-Close-5"] = 9.0
    strategy._trade_df.loc[2, "SMA-Close-20"] = 10.0

    result = strategy._get_entry_signal(2)

    assert result is None


def test_get_entry_signal_returns_none_when_sma_values_remain_equal(
    moving_average_strategy,
):
    strategy = moving_average_strategy

    strategy._trade_df.loc[1, "SMA-Close-5"] = 10.0
    strategy._trade_df.loc[1, "SMA-Close-20"] = 10.0
    strategy._trade_df.loc[2, "SMA-Close-5"] = 10.0
    strategy._trade_df.loc[2, "SMA-Close-20"] = 10.0

    result = strategy._get_entry_signal(2)

    assert result is None


def test_get_entry_signal_uses_configured_price_and_windows(
    moving_average_strategy,
):
    strategy = moving_average_strategy

    strategy._price = "Open"
    strategy._windows = (10, 30)

    strategy._trade_df["SMA-Open-10"] = [10.0, 8.0, 12.0, 12.0]
    strategy._trade_df["SMA-Open-30"] = [10.0, 10.0, 10.0, 10.0]

    result = strategy._get_entry_signal(1)

    assert result == PositionSide.SHORT


def test_init_sma_returns_empty_lists_for_all_price_types():
    instance = MovingAverage.__new__(MovingAverage)

    result = instance._MovingAverage__init_sma()

    assert result == {
        "Low": [],
        "High": [],
        "Open": [],
        "Close": [],
    }


def test_sma_property_returns_current_sma_values():
    instance = MovingAverage.__new__(MovingAverage)

    instance._sma = {
        "Low": [5, 10],
        "High": [20],
        "Open": [5, 15, 30],
        "Close": [10, 50],
    }

    assert instance.sma == {
        "Low": [5, 10],
        "High": [20],
        "Open": [5, 15, 30],
        "Close": [10, 50],
    }


def test_sma_property_returns_independent_lists():
    instance = MovingAverage.__new__(MovingAverage)

    instance._sma = {
        "Low": [5, 10],
        "High": [20],
        "Open": [],
        "Close": [10],
    }

    result = instance.sma

    result["Low"].append(30)
    result["High"].clear()
    result["Close"].append(50)

    assert instance._sma == {
        "Low": [5, 10],
        "High": [20],
        "Open": [],
        "Close": [10],
    }


def test_sma_property_returns_new_dictionary_each_time():
    instance = MovingAverage.__new__(MovingAverage)

    instance._sma = {
        "Low": [5],
        "High": [10],
        "Open": [20],
        "Close": [30],
    }

    first_result = instance.sma
    second_result = instance.sma

    assert first_result == second_result
    assert first_result is not second_result

    for price in instance._sma:
        assert first_result[price] is not second_result[price]


def test_init_calls_parent_constructor(monkeypatch):
    info = object()
    recorded_calls = []

    def fake_parent_init(self, received_info):
        recorded_calls.append(received_info)

    monkeypatch.setattr(
        Strategy,
        "__init__",
        fake_parent_init,
    )

    instance = MovingAverage(info)

    assert recorded_calls == [info]


def test_init_creates_empty_sma_dictionary(monkeypatch):
    monkeypatch.setattr(
        Strategy,
        "__init__",
        lambda self, info: None,
    )

    instance = MovingAverage(object())

    assert instance._sma == {
        "Low": [],
        "High": [],
        "Open": [],
        "Close": [],
    }


def test_init_calls_init_sma_once(monkeypatch):
    calls = []

    def fake_init_sma(self):
        calls.append(self)

        return {
            "Low": [],
            "High": [],
            "Open": [],
            "Close": [],
        }

    monkeypatch.setattr(
        Strategy,
        "__init__",
        lambda self, info: None,
    )

    monkeypatch.setattr(
        MovingAverage,
        "_MovingAverage__init_sma",
        fake_init_sma,
    )

    instance = MovingAverage(object())

    assert calls == [instance]


def test_init_creates_independent_sma_dictionaries(monkeypatch):
    monkeypatch.setattr(
        Strategy,
        "__init__",
        lambda self, info: None,
    )

    first_instance = MovingAverage(object())
    second_instance = MovingAverage(object())

    first_instance._sma["Close"].append(20)

    assert first_instance._sma["Close"] == [20]
    assert second_instance._sma["Close"] == []

