
import pytest
import pandas as pd
from strategies import *
from settings import PositionSide, ExitReason
from types import SimpleNamespace


def initialize_backtest(strategy, initial_capital=1000):
    assert strategy._init_backtest(
        initial_capital=initial_capital,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
        long_leverage=2,
        short_leverage=3,
    )


def test_open_long_position(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    position = strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    assert position.side == PositionSide.LONG
    assert position.entry_price == pytest.approx(100)
    assert position.margin == pytest.approx(200)
    assert position.leverage == pytest.approx(2)
    assert position.notional_value == pytest.approx(400)
    assert position.size == pytest.approx(4)
    assert position.entry_commission == pytest.approx(0.4)

    assert strategy.statistics["capital"] == pytest.approx(799.6)
    assert strategy.statistics["commission-paid"] == pytest.approx(0.4)
    assert strategy.statistics["total-fees-paid"] == pytest.approx(0.4)
    assert strategy.in_position is False


def test_open_short_position(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    position = strategy._open_position(
        side=PositionSide.SHORT,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    assert position.side == PositionSide.SHORT
    assert position.margin == pytest.approx(200)
    assert position.leverage == pytest.approx(3)
    assert position.notional_value == pytest.approx(600)
    assert position.size == pytest.approx(6)
    assert position.entry_commission == pytest.approx(0.6)

    assert strategy.statistics["capital"] == pytest.approx(799.4)
    assert strategy.statistics["commission-paid"] == pytest.approx(0.6)
    assert strategy.statistics["total-fees-paid"] == pytest.approx(0.6)


def test_open_position_does_not_modify_original_capital(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    original_capital = strategy.statistics["capital"]

    strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    assert original_capital == pytest.approx(1000)
    assert strategy.statistics["capital"] < original_capital


def test_close_long_position(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    strategy.position = strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    result = strategy._close_position(
        exit_price=110,
        exit_reason=ExitReason.TAKE_PROFIT,
    )

    assert result.gross_pnl == pytest.approx(40)
    assert result.entry_commission == pytest.approx(0.4)
    assert result.exit_commission == pytest.approx(0.44)
    assert result.net_pnl == pytest.approx(39.16)

    assert strategy.statistics["capital"] == pytest.approx(1039.16)
    assert strategy.statistics["commission-paid"] == pytest.approx(0.84)
    assert strategy.statistics["total-fees-paid"] == pytest.approx(0.84)
    assert strategy.position is None


def test_close_short_position(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    strategy.position = strategy._open_position(
        side=PositionSide.SHORT,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    result = strategy._close_position(
        exit_price=90,
        exit_reason=ExitReason.TAKE_PROFIT,
    )

    assert result.gross_pnl == pytest.approx(60)
    assert result.entry_commission == pytest.approx(0.6)
    assert result.exit_commission == pytest.approx(0.54)
    assert result.net_pnl == pytest.approx(58.86)

    assert strategy.statistics["capital"] == pytest.approx(1058.86)
    assert strategy.statistics["commission-paid"] == pytest.approx(1.14)
    assert strategy.statistics["total-fees-paid"] == pytest.approx(1.14)
    assert strategy.position is None


def test_close_long_position_with_loss(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    strategy.position = strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    result = strategy._close_position(
        exit_price=90,
        exit_reason=ExitReason.STOP_LOSS,
    )

    assert result.gross_pnl == pytest.approx(-40)
    assert result.entry_commission == pytest.approx(0.4)
    assert result.exit_commission == pytest.approx(0.36)
    assert result.net_pnl == pytest.approx(-40.76)

    assert strategy.statistics["capital"] == pytest.approx(959.24)
    assert strategy.statistics["commission-paid"] == pytest.approx(0.76)
    assert strategy.statistics["total-fees-paid"] == pytest.approx(0.76)

    assert strategy.statistics["losing-trade"] == 1
    assert strategy.statistics["winning-trade"] == 0
    assert strategy.position is None


def test_close_short_position_with_loss(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    strategy.position = strategy._open_position(
        side=PositionSide.SHORT,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    result = strategy._close_position(
        exit_price=110,
        exit_reason=ExitReason.STOP_LOSS,
    )

    assert result.gross_pnl == pytest.approx(-60)
    assert result.entry_commission == pytest.approx(0.6)
    assert result.exit_commission == pytest.approx(0.66)
    assert result.net_pnl == pytest.approx(-61.26)

    assert strategy.statistics["capital"] == pytest.approx(938.74)
    assert strategy.statistics["commission-paid"] == pytest.approx(1.26)
    assert strategy.statistics["total-fees-paid"] == pytest.approx(1.26)

    assert strategy.statistics["losing-trade"] == 1
    assert strategy.statistics["winning-trade"] == 0
    assert strategy.position is None


def test_liquidation_long_position_exceeding_margin(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    strategy.position = strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    liquidation_price = strategy.position.liquidation_price

    assert liquidation_price == pytest.approx(
        200 / (4 * 0.995)
    )

    result = strategy._close_position(
        exit_price=40,
        exit_reason=ExitReason.LIQUIDATION,
    )

    assert result.gross_pnl == pytest.approx(-240)
    assert result.exit_commission == pytest.approx(0.16)
    assert result.liquidation_fee == pytest.approx(0.8)
    assert result.net_pnl == pytest.approx(-241.36)

    assert strategy.statistics["capital"] == pytest.approx(799.6)
    assert strategy.statistics["commission-paid"] == pytest.approx(0.56)
    assert strategy.statistics["liquidation-fee-paid"] == pytest.approx(0.8)
    assert strategy.statistics["total-fees-paid"] == pytest.approx(1.36)

    assert strategy.statistics["losing-trade"] == 1
    assert strategy.statistics["winning-trade"] == 0
    assert strategy.position is None


def test_liquidation_short_position_exceeding_margin(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    strategy.position = strategy._open_position(
        side=PositionSide.SHORT,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    liquidation_price = strategy.position.liquidation_price

    assert liquidation_price == pytest.approx(
        800 / (6 * 1.005)
    )

    result = strategy._close_position(
        exit_price=160,
        exit_reason=ExitReason.LIQUIDATION,
    )

    assert result.gross_pnl == pytest.approx(-360)
    assert result.exit_commission == pytest.approx(0.96)
    assert result.liquidation_fee == pytest.approx(4.8)
    assert result.net_pnl == pytest.approx(-366.36)

    assert strategy.statistics["capital"] == pytest.approx(799.4)
    assert strategy.statistics["commission-paid"] == pytest.approx(1.56)
    assert strategy.statistics["liquidation-fee-paid"] == pytest.approx(4.8)
    assert strategy.statistics["total-fees-paid"] == pytest.approx(6.36)

    assert strategy.statistics["losing-trade"] == 1
    assert strategy.statistics["winning-trade"] == 0
    assert strategy.position is None


def test_liquidation_long_position_with_remaining_margin(dummy_strategy):

    strategy = dummy_strategy
    initialize_backtest(strategy)

    strategy.position = strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    result = strategy._close_position(
        exit_price=51,
        exit_reason=ExitReason.LIQUIDATION,
    )

    assert result.gross_pnl == pytest.approx(-196)
    assert result.exit_commission == pytest.approx(0.204)
    assert result.liquidation_fee == pytest.approx(1.02)
    assert result.net_pnl == pytest.approx(-197.624)

    assert strategy.statistics["capital"] == pytest.approx(802.376)

    assert strategy.statistics["commission-paid"] == pytest.approx(0.604)
    assert strategy.statistics["liquidation-fee-paid"] == pytest.approx(1.02)
    assert strategy.statistics["total-fees-paid"] == pytest.approx(1.624)

    assert strategy.statistics["losing-trade"] == 1
    assert strategy.position is None


def test_liquidation_price_is_independent_of_fees():

    position = Position(
        side=PositionSide.LONG,
        entry_price=100,
        size=4,
        margin=200,
        entry_commission=0.4,
        leverage=2,
        maintenance_margin_rate=0.005,
        liquidation_fee_rate=0.005,
        exit_commission_rate=0.001,
    )

    expected = 200 / (4 * (1 - 0.005))

    assert position.liquidation_price == pytest.approx(expected)

    position.liquidation_fee_rate = 0.02
    position.exit_commission_rate = 0.03

    assert position.liquidation_price == pytest.approx(expected)


def test_finalize_backtest_without_trades(dummy_strategy):

    initialize_backtest(dummy_strategy, initial_capital=1000)

    dummy_strategy._finalize_backtest()

    assert dummy_strategy._statistics["total-trade"] == 0
    assert dummy_strategy._statistics["total-return"] == pytest.approx(0)
    assert dummy_strategy._statistics["win-rate"] == pytest.approx(0)


def test_finalize_backtest_performance_metrics(dummy_strategy):

    initialize_backtest(dummy_strategy, initial_capital=1000)

    dummy_strategy._statistics["total-trade"] = 3
    dummy_strategy._statistics["winning-trade"] = 2
    dummy_strategy._statistics["losing-trade"] = 1
    dummy_strategy._statistics["breakeven-trade"] = 0

    dummy_strategy._trades_info = [{}, {}, {}]
    dummy_strategy._statistics["capital"] = 1200

    dummy_strategy._finalize_backtest()

    assert dummy_strategy._statistics["total-return"] == pytest.approx(20)
    assert dummy_strategy._statistics["win-rate"] == pytest.approx(200 / 3)


def test_finalize_backtest_with_open_position(dummy_strategy):

    initialize_backtest(dummy_strategy)

    dummy_strategy.position = dummy_strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    with pytest.raises(
        RuntimeError,
        match="Cannot finalize backtest with an open position",
    ):
        dummy_strategy._finalize_backtest()


def test_finalize_backtest_with_inconsistent_trade_counters(dummy_strategy):

    initialize_backtest(dummy_strategy)

    dummy_strategy._statistics["total-trade"] = 3
    dummy_strategy._statistics["winning-trade"] = 2
    dummy_strategy._statistics["losing-trade"] = 0
    dummy_strategy._statistics["breakeven-trade"] = 0

    with pytest.raises(
        RuntimeError,
        match="Total trade count does not match trade outcomes",
    ):
        dummy_strategy._finalize_backtest()


def test_finalize_backtest_with_inconsistent_trade_records(dummy_strategy):

    initialize_backtest(dummy_strategy)

    dummy_strategy._statistics["total-trade"] = 2
    dummy_strategy._statistics["winning-trade"] = 1
    dummy_strategy._statistics["losing-trade"] = 1
    dummy_strategy._statistics["breakeven-trade"] = 0

    dummy_strategy._trades_info = [{}]

    with pytest.raises(
        RuntimeError,
        match="Trade statistics do not match recorded trades",
    ):
        dummy_strategy._finalize_backtest()


@pytest.mark.parametrize(
    "counter, value",
    [
        ("total-trade", 1.5),
        ("winning-trade", 1.5),
        ("losing-trade", 1.5),
        ("breakeven-trade", 1.5),
        ("total-trade", True),
    ],
)
def test_finalize_backtest_rejects_invalid_trade_counters(
    dummy_strategy, counter, value
):

    initialize_backtest(dummy_strategy)

    dummy_strategy._statistics[counter] = value

    with pytest.raises(
        RuntimeError,
        match="Trade counters must be integers",
    ):
        dummy_strategy._finalize_backtest()


@pytest.mark.parametrize(
    "counter",
    [
        "total-trade",
        "winning-trade",
        "losing-trade",
        "breakeven-trade",
    ],
)
def test_finalize_backtest_rejects_negative_trade_counters(
    dummy_strategy, counter
):

    initialize_backtest(dummy_strategy)

    dummy_strategy._statistics[counter] = -1

    with pytest.raises(
        RuntimeError,
        match="Trade counters cannot be negative",
    ):
        dummy_strategy._finalize_backtest()


@pytest.mark.parametrize(
    "initial_capital",
    [
        0,
        -100,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
    ],
)
def test_finalize_backtest_rejects_invalid_initial_capital(
    dummy_strategy, initial_capital
):

    initialize_backtest(dummy_strategy)

    dummy_strategy._statistics["initial-capital"] = initial_capital

    with pytest.raises(
        RuntimeError,
        match="Initial capital must be a finite positive number",
    ):
        dummy_strategy._finalize_backtest()


@pytest.mark.parametrize(
    "final_capital",
    [
        -1,
        float("inf"),
        float("-inf"),
        float("nan"),
        True,
    ],
)
def test_finalize_backtest_rejects_invalid_final_capital(
    dummy_strategy, final_capital
):

    initialize_backtest(dummy_strategy)

    dummy_strategy._statistics["capital"] = final_capital

    with pytest.raises(
        RuntimeError,
        match="Final capital must be a finite non-negative number",
    ):
        dummy_strategy._finalize_backtest()


def test_finalize_backtest_with_zero_final_capital(dummy_strategy):

    initialize_backtest(dummy_strategy, initial_capital=1000)

    dummy_strategy._statistics["total-trade"] = 1
    dummy_strategy._statistics["winning-trade"] = 0
    dummy_strategy._statistics["losing-trade"] = 1
    dummy_strategy._statistics["breakeven-trade"] = 0

    dummy_strategy._trades_info = [{}]
    dummy_strategy._statistics["capital"] = 0

    dummy_strategy._finalize_backtest()

    assert dummy_strategy._statistics["total-return"] == pytest.approx(-100)
    assert dummy_strategy._statistics["win-rate"] == pytest.approx(0)


def test_run_backtest_with_none_data(dummy_strategy):

    assert dummy_strategy._run_backtest(
        margin_portion=0.2,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    ) is False


@pytest.mark.parametrize("data_length", [0, 1, 2])
def test_run_backtest_with_insufficient_data(dummy_strategy, data_length):

    dummy_strategy._trade_df = pd.DataFrame(
        index=range(data_length)
    )

    assert dummy_strategy._run_backtest(
        margin_portion=0.2,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    ) is False


def test_run_backtest_without_entry_signals(dummy_strategy):

    initialize_backtest(dummy_strategy)

    dates = pd.date_range(
        start="2023-01-01",
        periods=5,
        freq="1h",
        tz="UTC",
    )

    dummy_strategy._trade_df = pd.DataFrame(
        {
            "Open": [100, 101, 102, 103, 104],
            "High": [101, 102, 103, 104, 105],
            "Low": [99, 100, 101, 102, 103],
            "Close": [100, 101, 102, 103, 104],
            "Volume": [1000, 1100, 1200, 1300, 1400],
        },
        index=dates,
    )

    assert dummy_strategy._run_backtest(
        margin_portion=0.2,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    ) is True

    assert dummy_strategy._statistics["total-trade"] == 0
    assert dummy_strategy._statistics["capital"] == pytest.approx(1000)
    assert dummy_strategy._statistics["total-return"] == pytest.approx(0)
    assert dummy_strategy._statistics["win-rate"] == pytest.approx(0)

    assert dummy_strategy._trade_df["Equity"].tolist() == pytest.approx(
        [1000] * 5
    )


def test_run_backtest_with_long_entry(signal_strategy):

    initialize_backtest(signal_strategy)

    dates = pd.date_range(
        start="2023-01-01",
        periods=5,
        freq="1h",
        tz="UTC",
    )

    signal_strategy._trade_df = pd.DataFrame(
        {
            "Open":  [100, 100, 100, 100, 100],
            "High":  [102, 102, 102, 102, 102],
            "Low":   [99, 99, 99, 99, 99],
            "Close": [100, 100, 100, 100, 101],
            "Volume": [1000, 1000, 1000, 1000, 1000],
        },
        index=dates,
    )

    signal_strategy._price_data = {
        column: signal_strategy._trade_df[column].to_numpy()
        for column in ("Open", "High", "Low", "Close")
    }

    signal_strategy.entry_signals = {
        1: PositionSide.LONG,
    }

    signal_strategy._get_entry_signal = lambda i: (
        signal_strategy.entry_signals.get(i)
    )

    signal_strategy._get_exit_signal = lambda i, tp, sl: None

    signal_strategy._get_exit_price = lambda i, reason: (
        signal_strategy._trade_df["Close"].iloc[i]
    )

    assert signal_strategy._run_backtest(
        margin_portion=0.2,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    ) is True

    assert signal_strategy._statistics["total-trade"] == 1
    assert signal_strategy._statistics["winning-trade"] == 1
    assert signal_strategy._statistics["losing-trade"] == 0

    assert signal_strategy.position is None

    assert signal_strategy._statistics["capital"] == pytest.approx(1003.196)

    assert signal_strategy._statistics["capital"] == pytest.approx(1003.196)


@pytest.fixture
def strategy():
    instance = Strategy.__new__(Strategy)
    instance._statistics = {
        "initial-capital": 1000.0,
        "capital": 1000.0,
    }
    instance._trades_info = []
    instance._trade_df = None
    instance.position = None
    return instance


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"initial_capital": 1000},
        {"margin_portion": 0.2},
        {"tp": 0.05, "sl": 0.02},
        {"commission_rate": 0.001},
        {"long_leverage": 1, "short_leverage": 1},
        {"long_leverage": 5, "short_leverage": 10},
        {"margin_portion": 0.1, "long_leverage": 10},
        {"margin_portion": 0.2, "commission_rate": 0.001},
    ],
)
def test_check_inputs_valid(kwargs):
    defaults = {
        "initial_capital": 1000,
        "margin_portion": 0.2,
        "tp": 0.05,
        "sl": 0.02,
        "commission_rate": 0.001,
        "long_leverage": 1.0,
        "short_leverage": 1.0,
    }
    defaults.update(kwargs)

    assert Strategy.check_inputs(**defaults) is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("initial_capital", True),
        ("margin_portion", False),
        ("tp", "0.05"),
        ("sl", None),
        ("commission_rate", complex(0, 1)),
        ("long_leverage", float("nan")),
        ("short_leverage", float("inf")),
        ("initial_capital", float("-inf")),
    ],
)
def test_check_inputs_rejects_invalid_numeric_values(field, value):
    kwargs = {
        "initial_capital": 1000,
        "margin_portion": 0.2,
        "tp": 0.05,
        "sl": 0.02,
        "commission_rate": 0.001,
        "long_leverage": 1.0,
        "short_leverage": 1.0,
    }
    kwargs[field] = value

    assert Strategy.check_inputs(**kwargs) is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("initial_capital", 0),
        ("initial_capital", -1),
        ("margin_portion", 0),
        ("margin_portion", -0.1),
        ("margin_portion", 1.01),
        ("tp", 0),
        ("tp", 1),
        ("tp", -0.1),
        ("sl", 0),
        ("sl", 1),
        ("sl", -0.1),
        ("commission_rate", -0.001),
        ("commission_rate", 0.99),
        ("long_leverage", 0.99),
        ("short_leverage", 0.99),
    ],
)
def test_check_inputs_rejects_out_of_range_values(field, value):
    kwargs = {
        "initial_capital": 1000,
        "margin_portion": 0.2,
        "tp": 0.05,
        "sl": 0.02,
        "commission_rate": 0.001,
        "long_leverage": 1.0,
        "short_leverage": 1.0,
    }
    kwargs[field] = value

    assert Strategy.check_inputs(**kwargs) is False


def test_check_inputs_rejects_margin_exceeding_leverage_limit():
    assert Strategy.check_inputs(
        initial_capital=1000,
        margin_portion=0.92,
        tp=0.05,
        sl=0.02,
        commission_rate=0.01,
        long_leverage=10,
        short_leverage=5,
    ) is False


def test_check_inputs_accepts_margin_at_leverage_limit():
    max_margin_portion = 1 / (1 + 10 * 0.01)

    assert Strategy.check_inputs(
        initial_capital=1000,
        margin_portion=max_margin_portion,
        tp=0.05,
        sl=0.02,
        commission_rate=0.01,
        long_leverage=10,
        short_leverage=5,
    ) is True


def test_in_position_returns_false_when_position_is_none(strategy):
    assert strategy.in_position is False


def test_in_position_returns_true_when_position_exists(strategy):
    strategy.position = object()

    assert strategy.in_position is True


def test_statistics_returns_copy(strategy):
    result = strategy.statistics

    result["capital"] = 500

    assert strategy._statistics["capital"] == 1000


def test_trades_info_returns_empty_dataframe(strategy):
    result = strategy.trades_info

    assert isinstance(result, pd.DataFrame)
    assert result.empty


def test_trades_info_returns_recorded_trades(strategy):
    strategy._trades_info = [
        {"entry-price": 100, "exit-price": 110},
        {"entry-price": 200, "exit-price": 190},
    ]

    result = strategy.trades_info

    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    assert result.iloc[0]["entry-price"] == 100
    assert result.iloc[1]["exit-price"] == 190


def test_reset_backtest_resets_statistics(strategy):
    strategy._statistics = {"capital": 500, "total-trade": 10}

    strategy._reset_backtest()

    expected_keys = {
        "initial-capital",
        "capital",
        "tp",
        "sl",
        "commission-rate",
        "commission-paid",
        "liquidation-fee-paid",
        "total-fees-paid",
        "win-rate",
        "total-trade",
        "winning-trade",
        "losing-trade",
        "breakeven-trade",
        "total-return",
    }

    assert set(strategy._statistics) == expected_keys
    assert all(value == 0 for value in strategy._statistics.values())


def test_reset_backtest_clears_equity_curve(strategy):
    strategy._equity_curve = [1000, 1050, 1100]

    strategy._reset_backtest()

    assert strategy._equity_curve == []


def test_reset_backtest_clears_trade_records(strategy):
    strategy._trades_info = [{"net-pnl": 100}]

    strategy._reset_backtest()

    assert strategy._trades_info == []


def test_reset_backtest_resets_current_trade(strategy):
    strategy._reset_backtest()

    assert strategy._current_trade == strategy._TRADE
    assert strategy._current_trade is not strategy._TRADE


def test_reset_backtest_clears_position(strategy):
    strategy.position = object()

    strategy._reset_backtest()

    assert strategy.position is None


def test_reset_backtest_creates_independent_current_trade(strategy):
    strategy._reset_backtest()

    strategy._current_trade["entry-price"] = 100

    assert strategy._TRADE["entry-price"] == 0.0


def test_init_backtest_returns_false_when_data_not_ready(strategy, capsys):
    strategy._ready = False
    strategy._equity_curve = [1000]
    strategy._trades_info = [{"net-pnl": 100}]

    result = strategy._init_backtest(
        initial_capital=1000,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    )

    captured = capsys.readouterr()

    assert result is False
    assert "Data is not ready" in captured.out

    # Initialization must not reset existing state.
    assert strategy._equity_curve == [1000]
    assert strategy._trades_info == [{"net-pnl": 100}]


def test_init_backtest_initializes_statistics(strategy):
    strategy._ready = True

    result = strategy._init_backtest(
        initial_capital=5000,
        tp=0.06,
        sl=0.03,
        commission_rate=0.002,
        long_leverage=5,
        short_leverage=3,
    )

    assert result is True

    assert strategy._statistics["initial-capital"] == 5000
    assert strategy._statistics["capital"] == 5000
    assert strategy._statistics["tp"] == 0.06
    assert strategy._statistics["sl"] == 0.03
    assert strategy._statistics["commission-rate"] == 0.002
    assert strategy._statistics["long-leverage"] == 5
    assert strategy._statistics["short-leverage"] == 3


def test_init_backtest_initializes_equity_curve(strategy):
    strategy._ready = True

    strategy._init_backtest(
        initial_capital=2500,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    )

    assert strategy._equity_curve == [2500, 2500]


def test_init_backtest_resets_previous_backtest_data(strategy):
    strategy._ready = True

    strategy._equity_curve = [1000, 1100]
    strategy._trades_info = [{"net-pnl": 100}]
    strategy.position = object()

    strategy._init_backtest(
        initial_capital=2000,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    )

    assert strategy._equity_curve == [2000, 2000]
    assert strategy._trades_info == []
    assert strategy.position is None


def test_init_backtest_uses_default_leverage(strategy):
    strategy._ready = True

    strategy._init_backtest(
        initial_capital=1000,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    )

    assert strategy._statistics["long-leverage"] == 1.0
    assert strategy._statistics["short-leverage"] == 1.0


def test_init_backtest_resets_statistics_before_initialization(strategy):
    strategy._ready = True
    strategy._statistics = {
        "initial-capital": 100,
        "capital": 50,
        "total-trade": 10,
        "winning-trade": 5,
    }

    strategy._init_backtest(
        initial_capital=1000,
        tp=0.05,
        sl=0.02,
        commission_rate=0.001,
    )

    assert strategy._statistics["total-trade"] == 0
    assert strategy._statistics["winning-trade"] == 0
    assert strategy._statistics["capital"] == 1000


@pytest.fixture
def trading_strategy():
    instance = Strategy.__new__(Strategy)

    instance._statistics = {
        "initial-capital": 1000.0,
        "capital": 1000.0,
        "commission-paid": 0.0,
        "liquidation-fee-paid": 0.0,
        "total-fees-paid": 0.0,
        "winning-trade": 0,
        "losing-trade": 0,
        "breakeven-trade": 0,
        "long-leverage": 2.0,
        "short-leverage": 3.0,
    }

    instance.position = None

    return instance


def test_open_long_position_calculations(trading_strategy):
    position = trading_strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    assert position.side == PositionSide.LONG
    assert position.entry_price == 100
    assert position.margin == 200
    assert position.leverage == 2
    assert position.size == 4
    assert position.entry_commission == pytest.approx(0.4)

    assert trading_strategy._statistics["capital"] == pytest.approx(799.6)


def test_open_short_position_uses_short_leverage(trading_strategy):
    position = trading_strategy._open_position(
        side=PositionSide.SHORT,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    assert position.side == PositionSide.SHORT
    assert position.leverage == 3
    assert position.margin == 200
    assert position.size == 6
    assert position.entry_commission == pytest.approx(0.6)

    assert trading_strategy._statistics["capital"] == pytest.approx(799.4)


def test_open_position_updates_commission_statistics(trading_strategy):
    trading_strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    assert trading_strategy._statistics["commission-paid"] == pytest.approx(0.4)
    assert trading_strategy._statistics["total-fees-paid"] == pytest.approx(0.4)


def test_open_position_does_not_modify_initial_capital(trading_strategy):
    trading_strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    assert trading_strategy._statistics["initial-capital"] == 1000


def test_open_position_with_zero_commission(trading_strategy):
    position = trading_strategy._open_position(
        side=PositionSide.LONG,
        price=100,
        margin_portion=0.2,
        commission_rate=0,
    )

    assert position.entry_commission == 0
    assert trading_strategy._statistics["capital"] == pytest.approx(800)


def test_open_position_rejects_invalid_price(trading_strategy):
    with pytest.raises((TypeError, ValueError, ArithmeticError)):
        trading_strategy._open_position(
            side=PositionSide.LONG,
            price=0,
            margin_portion=0.2,
            commission_rate=0.001,
        )


def test_open_position_rejects_invalid_side(trading_strategy):
    with pytest.raises(TypeError):
        trading_strategy._open_position(
            side="LONG",
            price=100,
            margin_portion=0.2,
            commission_rate=0.001,
        )


def test_open_position_rejects_invalid_calculations(trading_strategy):
    trading_strategy._statistics["capital"] = float("inf")

    with pytest.raises(ArithmeticError):
        trading_strategy._open_position(
            side=PositionSide.LONG,
            price=100,
            margin_portion=0.2,
            commission_rate=0.001,
        )


def test_open_position_rejects_negative_new_capital(trading_strategy):
    trading_strategy._statistics["capital"] = 100
    trading_strategy._statistics["long-leverage"] = 1

    with pytest.raises(ArithmeticError):
        trading_strategy._open_position(
            side=PositionSide.LONG,
            price=100,
            margin_portion=1,
            commission_rate=0.01,
        )


def open_test_position(strategy, side=PositionSide.LONG):
    position = strategy._open_position(
        side=side,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    strategy.position = position

    return position


def test_close_long_position_with_profit(trading_strategy):
    position = open_test_position(trading_strategy)

    result = trading_strategy._close_position(
        exit_price=110,
        exit_reason=ExitReason.TAKE_PROFIT,
    )

    assert result.gross_pnl == pytest.approx(40)
    assert result.entry_commission == pytest.approx(0.4)
    assert result.exit_commission == pytest.approx(0.44)
    assert result.liquidation_fee == 0
    assert result.net_pnl == pytest.approx(39.16)

    assert result.trade_return == pytest.approx(19.58)
    assert result.account_impact == pytest.approx(3.916)

    assert trading_strategy._statistics["capital"] == pytest.approx(
        1039.16
    )
    assert trading_strategy.position is None


def test_close_short_position_with_profit(trading_strategy):
    open_test_position(trading_strategy, PositionSide.SHORT)

    result = trading_strategy._close_position(
        exit_price=90,
        exit_reason=ExitReason.TAKE_PROFIT,
    )

    assert result.gross_pnl == pytest.approx(60)
    assert result.entry_commission == pytest.approx(0.6)
    assert result.exit_commission == pytest.approx(0.54)
    assert result.net_pnl == pytest.approx(58.86)

    assert trading_strategy._statistics["capital"] == pytest.approx(
        1058.86
    )


def test_close_long_position_with_loss(trading_strategy):
    open_test_position(trading_strategy)

    result = trading_strategy._close_position(
        exit_price=90,
        exit_reason=ExitReason.STOP_LOSS,
    )

    assert result.gross_pnl == pytest.approx(-40)
    assert result.net_pnl == pytest.approx(-40.76)

    assert trading_strategy._statistics["capital"] == pytest.approx(
        959.24
    )


def test_close_position_updates_fee_statistics(trading_strategy):
    open_test_position(trading_strategy)

    trading_strategy._close_position(
        exit_price=110,
        exit_reason=ExitReason.TAKE_PROFIT,
    )

    assert trading_strategy._statistics["commission-paid"] == pytest.approx(
        0.84
    )
    assert trading_strategy._statistics["liquidation-fee-paid"] == 0
    assert trading_strategy._statistics["total-fees-paid"] == pytest.approx(
        0.84
    )


def test_close_position_updates_winning_trade_counter(trading_strategy):
    open_test_position(trading_strategy)

    trading_strategy._close_position(
        exit_price=110,
        exit_reason=ExitReason.TAKE_PROFIT,
    )

    assert trading_strategy._statistics["winning-trade"] == 1
    assert trading_strategy._statistics["losing-trade"] == 0
    assert trading_strategy._statistics["breakeven-trade"] == 0


def test_close_position_updates_losing_trade_counter(trading_strategy):
    open_test_position(trading_strategy)

    trading_strategy._close_position(
        exit_price=90,
        exit_reason=ExitReason.STOP_LOSS,
    )

    assert trading_strategy._statistics["losing-trade"] == 1
    assert trading_strategy._statistics["winning-trade"] == 0


def test_close_position_rejects_when_no_position_is_open(trading_strategy):
    with pytest.raises(RuntimeError):
        trading_strategy._close_position(
            exit_price=110,
            exit_reason=ExitReason.TAKE_PROFIT,
        )


def test_close_position_rejects_invalid_exit_reason(trading_strategy):
    open_test_position(trading_strategy)

    with pytest.raises(TypeError):
        trading_strategy._close_position(
            exit_price=110,
            exit_reason="TAKE_PROFIT",
        )


def test_close_position_rejects_invalid_exit_price(trading_strategy):
    open_test_position(trading_strategy)

    with pytest.raises((TypeError, ValueError)):
        trading_strategy._close_position(
            exit_price=0,
            exit_reason=ExitReason.TAKE_PROFIT,
        )


def test_close_liquidated_position_caps_remaining_margin(trading_strategy):
    open_test_position(trading_strategy)

    result = trading_strategy._close_position(
        exit_price=40,
        exit_reason=ExitReason.LIQUIDATION,
    )

    assert result.liquidation_fee == pytest.approx(0.8)
    assert trading_strategy._statistics["capital"] == pytest.approx(
        799.6
    )
    assert trading_strategy.position is None


def test_close_liquidated_position_with_remaining_margin(trading_strategy):
    open_test_position(trading_strategy)

    result = trading_strategy._close_position(
        exit_price=80,
        exit_reason=ExitReason.LIQUIDATION,
    )

    assert result.gross_pnl == pytest.approx(-80)
    assert result.liquidation_fee == pytest.approx(1.6)

    assert trading_strategy._statistics["capital"] == pytest.approx(
        917.68
    )


def test_close_position_updates_total_fees(trading_strategy):
    open_test_position(trading_strategy)

    trading_strategy._close_position(
        exit_price=110,
        exit_reason=ExitReason.LIQUIDATION,
    )

    expected_fees = 0.4 + 0.44 + 2.2

    assert trading_strategy._statistics["total-fees-paid"] == pytest.approx(
        expected_fees
    )
    assert trading_strategy._statistics["liquidation-fee-paid"] == pytest.approx(
        2.2
    )


def test_record_entry_stores_position_information(trading_strategy):
    position = open_test_position(trading_strategy)

    trading_strategy._statistics["total-trade"] = 0
    trading_strategy._current_trade = Strategy._TRADE.copy()

    date = pd.Timestamp("2024-01-01 10:00:00")

    trading_strategy._record_entry(
        entry_price=100,
        date=date,
        side=PositionSide.LONG,
    )

    trade = trading_strategy._current_trade

    assert trading_strategy._statistics["total-trade"] == 1
    assert trade["entry-date"] == date
    assert trade["entry-price"] == 100
    assert trade["position-type"] == PositionSide.LONG.value
    assert trade["position-size"] == pytest.approx(position.size)
    assert trade["margin"] == pytest.approx(position.margin)
    assert trade["leverage"] == pytest.approx(position.leverage)
    assert trade["notional-value"] == pytest.approx(
        position.notional_value
    )


def test_record_entry_increments_trade_counter(trading_strategy):
    open_test_position(trading_strategy)

    trading_strategy._statistics["total-trade"] = 3

    trading_strategy._current_trade = Strategy._TRADE.copy()
    trading_strategy._record_entry(
        entry_price=100,
        date=pd.Timestamp("2024-01-01"),
        side=PositionSide.LONG,
    )

    assert trading_strategy._statistics["total-trade"] == 4


def test_record_trade_stores_result_information(trading_strategy):
    trading_strategy._TRADE = Strategy._TRADE
    trading_strategy._current_trade = trading_strategy._TRADE.copy()
    trading_strategy._trades_info = []

    result = TradeResult(
        exit_price=105,
        gross_pnl=10,
        entry_commission=1,
        exit_commission=2,
        liquidation_fee=0.5,
        net_pnl=6.5,
        trade_return=3.25,
        account_impact=0.65,
        reason=ExitReason.LIQUIDATION,
    )

    date = pd.Timestamp("2024-01-01 12:00:00")

    trading_strategy._record_trade(result, date)

    trade = trading_strategy._trades_info[0]

    assert trade["exit-date"] == date
    assert trade["exit-price"] == 105
    assert trade["reason"] == ExitReason.LIQUIDATION.value

    assert trade["gross-pnl"] == pytest.approx(10)
    assert trade["entry-commission"] == pytest.approx(1)
    assert trade["exit-commission"] == pytest.approx(2)
    assert trade["liquidation-fee"] == pytest.approx(0.5)

    assert trade["total-commission"] == pytest.approx(3)
    assert trade["total-fees"] == pytest.approx(3.5)

    assert trade["net-pnl"] == pytest.approx(6.5)
    assert trade["trade-return"] == pytest.approx(3.25)
    assert trade["account-impact"] == pytest.approx(0.65)


def test_record_trade_rejects_invalid_result(trading_strategy):
    trading_strategy._TRADE = Strategy._TRADE
    trading_strategy._current_trade = trading_strategy._TRADE.copy()
    trading_strategy._trades_info = []

    with pytest.raises(TypeError, match="result must be a TradeResult"):
        trading_strategy._record_trade(
            result={"net-pnl": 100},
            date=pd.Timestamp("2024-01-01"),
        )

    assert trading_strategy._trades_info == []


def test_record_trade_appends_independent_trade_copy(trading_strategy):
    trading_strategy._TRADE = Strategy._TRADE
    trading_strategy._current_trade = trading_strategy._TRADE.copy()
    trading_strategy._trades_info = []

    result = TradeResult(
        exit_price=105,
        gross_pnl=10,
        entry_commission=1,
        exit_commission=2,
        liquidation_fee=0,
        net_pnl=7,
        trade_return=3.5,
        account_impact=0.7,
        reason=ExitReason.TAKE_PROFIT,
    )

    trading_strategy._record_trade(
        result,
        pd.Timestamp("2024-01-01"),
    )

    recorded_trade = trading_strategy._trades_info[0]

    assert recorded_trade["net-pnl"] == pytest.approx(7)
    assert trading_strategy._current_trade is not recorded_trade
    assert (
        trading_strategy._current_trade["exit-price"]
        == Strategy._TRADE["exit-price"]
    )

def test_record_trade_resets_current_trade(trading_strategy):
    trading_strategy._TRADE = Strategy._TRADE
    trading_strategy._current_trade = trading_strategy._TRADE.copy()
    trading_strategy._trades_info = []

    trading_strategy._current_trade["entry-price"] = 100

    result = TradeResult(
        exit_price=110,
        gross_pnl=10,
        entry_commission=0,
        exit_commission=0,
        liquidation_fee=0,
        net_pnl=10,
        trade_return=5,
        account_impact=1,
        reason=ExitReason.TAKE_PROFIT,
    )

    trading_strategy._record_trade(
        result,
        pd.Timestamp("2024-01-01"),
    )

    assert trading_strategy._trades_info[0]["entry-price"] == 100
    assert trading_strategy._current_trade == trading_strategy._TRADE


def test_update_equity_without_open_position(trading_strategy):
    trading_strategy._equity_curve = []
    trading_strategy._statistics["capital"] = 850

    trading_strategy._update_equity(current_price=100)

    assert trading_strategy._equity_curve == [850]


def test_update_equity_with_open_long_position(trading_strategy):
    open_test_position(trading_strategy)
    trading_strategy._equity_curve = []

    trading_strategy._update_equity(current_price=110)

    expected_equity = (
        trading_strategy._statistics["capital"]
        + trading_strategy.position.margin
        + trading_strategy.position.unrealized_pnl(110)
    )

    assert trading_strategy._equity_curve[-1] == pytest.approx(
        expected_equity
    )


def test_update_equity_with_open_short_position(trading_strategy):
    trading_strategy._statistics["short-leverage"] = 3.0

    position = trading_strategy._open_position(
        side=PositionSide.SHORT,
        price=100,
        margin_portion=0.2,
        commission_rate=0.001,
    )

    trading_strategy.position = position
    trading_strategy._equity_curve = []

    trading_strategy._update_equity(current_price=90)

    expected_equity = (
        trading_strategy._statistics["capital"]
        + position.margin
        + position.unrealized_pnl(90)
    )

    assert trading_strategy._equity_curve[-1] == pytest.approx(
        expected_equity
    )


def test_update_equity_rejects_negative_equity(trading_strategy):
    trading_strategy._equity_curve = []
    trading_strategy._statistics["capital"] = -100

    with pytest.raises(ArithmeticError, match="Invalid equity value"):
        trading_strategy._update_equity(current_price=100)

    assert trading_strategy._equity_curve == []


def test_update_equity_rejects_non_finite_equity(trading_strategy):
    trading_strategy._equity_curve = []
    trading_strategy._statistics["capital"] = float("nan")

    with pytest.raises(ArithmeticError, match="Invalid equity value"):
        trading_strategy._update_equity(current_price=100)

    assert trading_strategy._equity_curve == []


@pytest.fixture
def signal_strategy(trading_strategy):
    trading_strategy._ready = True

    trading_strategy._trade_df = pd.DataFrame(
        {
            "Open": [100, 100, 100, 100],
            "High": [101, 101, 101, 101],
            "Low": [99, 99, 99, 99],
            "Close": [100, 100, 100, 100],
        },
        index=pd.date_range(
            "2024-01-01",
            periods=4,
            freq="h"
        )
    )

    trading_strategy._timeframe = "1h"
    trading_strategy._timeframe_delta = pd.Timedelta(hours=1)

    trading_strategy._price_data = {
        column: trading_strategy._trade_df[column].to_numpy()
        for column in ("Open", "High", "Low", "Close")
    }

    trading_strategy._trade_groups = (
        Strategy._get_candle_groups(
            trading_strategy,
            trading_strategy._trade_df.index,
        ).to_numpy()
    )

    return trading_strategy


def set_test_position(strategy, side, entry_price=100, liquidation_price=50):
    strategy.position = SimpleNamespace(
        side=side,
        entry_price=entry_price,
        liquidation_price=liquidation_price
    )


def test_is_consecutive_candles_returns_true(signal_strategy):
    assert signal_strategy._is_consecutive_candles(1) is True


def test_is_consecutive_candles_returns_false_for_gap(signal_strategy):
    signal_strategy._trade_df.index = pd.DatetimeIndex([
        "2024-01-01 00:00",
        "2024-01-01 01:00",
        "2024-01-01 03:00",
        "2024-01-01 04:00",
    ])

    signal_strategy._trade_groups = (
        signal_strategy._get_candle_groups(
            signal_strategy._trade_df.index
        ).to_numpy()
    )

    assert signal_strategy._is_consecutive_candles(2) is False


def test_is_consecutive_candles_uses_month_offset(signal_strategy):
    signal_strategy._timeframe = "1M"
    signal_strategy._trade_df.index = pd.DatetimeIndex([
        "2024-01-01",
        "2024-02-01",
        "2024-03-01",
        "2024-04-01",
    ])

    assert signal_strategy._is_consecutive_candles(2) is True


def test_is_consecutive_candles_detects_missing_month(signal_strategy):
    signal_strategy._timeframe = "1M"
    signal_strategy._trade_df.index = pd.DatetimeIndex([
        "2024-01-01",
        "2024-02-01",
        "2024-04-01",
        "2024-05-01",
    ])

    signal_strategy._trade_groups = (
        signal_strategy._get_candle_groups(
            signal_strategy._trade_df.index
        ).to_numpy()
    )

    assert signal_strategy._is_consecutive_candles(2) is False


def test_liquidation_signal_returns_none_without_position(signal_strategy):
    assert signal_strategy._get_liquidation_signal(1) is None


def test_long_position_liquidated_by_low_price(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=90
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Low"
    ] = 89

    assert (
        signal_strategy._get_liquidation_signal(1)
        == ExitReason.LIQUIDATION
    )


def test_long_position_not_liquidated_above_threshold(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=90
    )

    assert signal_strategy._get_liquidation_signal(1) is None


def test_short_position_liquidated_by_high_price(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.SHORT,
        liquidation_price=110
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "High"
    ] = 111

    assert (
        signal_strategy._get_liquidation_signal(1)
        == ExitReason.LIQUIDATION
    )


def test_short_position_not_liquidated_below_threshold(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.SHORT,
        liquidation_price=110
    )

    assert signal_strategy._get_liquidation_signal(1) is None


def test_long_position_liquidated_at_open(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=90
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Open"
    ] = 89

    assert (
        signal_strategy._get_liquidation_signal(1, check_open=True)
        == ExitReason.LIQUIDATION
    )


def test_short_position_liquidated_at_open(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.SHORT,
        liquidation_price=110
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Open"
    ] = 111

    assert (
        signal_strategy._get_liquidation_signal(1, check_open=True)
        == ExitReason.LIQUIDATION
    )


def test_liquidation_at_exact_threshold(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=90
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Low"
    ] = 90

    assert (
        signal_strategy._get_liquidation_signal(1)
        == ExitReason.LIQUIDATION
    )


def test_open_exit_signal_returns_none_without_position(signal_strategy):
    assert signal_strategy._get_open_exit_signal(1, 0.05, 0.02) is None


def test_long_open_exit_signal_triggers_stop_loss(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=50
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Open"
    ] = 97

    assert (
        signal_strategy._get_open_exit_signal(1, 0.05, 0.02)
        == ExitReason.STOP_LOSS
    )


def test_long_open_exit_signal_triggers_take_profit(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=50
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Open"
    ] = 106

    assert (
        signal_strategy._get_open_exit_signal(1, 0.05, 0.02)
        == ExitReason.TAKE_PROFIT
    )


def test_short_open_exit_signal_triggers_stop_loss(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.SHORT,
        liquidation_price=150
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Open"
    ] = 103

    assert (
        signal_strategy._get_open_exit_signal(1, 0.05, 0.02)
        == ExitReason.STOP_LOSS
    )


def test_short_open_exit_signal_triggers_take_profit(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.SHORT,
        liquidation_price=150
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Open"
    ] = 94

    assert (
        signal_strategy._get_open_exit_signal(1, 0.05, 0.02)
        == ExitReason.TAKE_PROFIT
    )


def test_open_exit_signal_prioritizes_liquidation(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=95
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Open"
    ] = 90

    assert (
        signal_strategy._get_open_exit_signal(1, 0.05, 0.02)
        == ExitReason.LIQUIDATION
    )


def test_open_exit_signal_returns_none_without_trigger(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=50
    )

    assert signal_strategy._get_open_exit_signal(1, 0.05, 0.02) is None


def test_tp_sl_signal_returns_none_without_position(signal_strategy):
    assert signal_strategy._get_tp_sl_exit_signal(1, 0.05, 0.02) is None


def test_long_tp_sl_signal_triggers_take_profit(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=50
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "High"
    ] = 106

    assert (
        signal_strategy._get_tp_sl_exit_signal(1, 0.05, 0.02)
        == ExitReason.TAKE_PROFIT
    )


def test_long_tp_sl_signal_triggers_stop_loss(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=50
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Low"
    ] = 97

    assert (
        signal_strategy._get_tp_sl_exit_signal(1, 0.05, 0.02)
        == ExitReason.STOP_LOSS
    )


def test_short_tp_sl_signal_triggers_take_profit(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.SHORT,
        liquidation_price=150
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Low"
    ] = 94

    assert (
        signal_strategy._get_tp_sl_exit_signal(1, 0.05, 0.02)
        == ExitReason.TAKE_PROFIT
    )


def test_short_tp_sl_signal_triggers_stop_loss(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.SHORT,
        liquidation_price=150
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "High"
    ] = 103

    assert (
        signal_strategy._get_tp_sl_exit_signal(1, 0.05, 0.02)
        == ExitReason.STOP_LOSS
    )


def test_tp_sl_signal_prioritizes_liquidation(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=95
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Low"
    ] = 94
    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "High"
    ] = 106

    assert (
        signal_strategy._get_tp_sl_exit_signal(1, 0.05, 0.02)
        == ExitReason.LIQUIDATION
    )


def test_tp_sl_signal_prioritizes_stop_loss_when_tp_and_sl_hit(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=50
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "Low"
    ] = 97
    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[1], "High"
    ] = 106

    assert (
        signal_strategy._get_tp_sl_exit_signal(1, 0.05, 0.02)
        == ExitReason.STOP_LOSS
    )


def test_tp_sl_signal_returns_none_without_trigger(signal_strategy):
    set_test_position(
        signal_strategy,
        PositionSide.LONG,
        liquidation_price=50
    )

    assert signal_strategy._get_tp_sl_exit_signal(1, 0.05, 0.02) is None


def test_pre_open_exit_signal_returns_none(signal_strategy):
    assert signal_strategy._get_pre_open_exit_signal(1) is None


def test_entry_candle_exit_signal_delegates_to_tp_sl(
    signal_strategy,
    monkeypatch
):
    expected_signal = ExitReason.TAKE_PROFIT
    calls = []

    def mock_tp_sl(i, tp, sl):
        calls.append((i, tp, sl))
        return expected_signal

    monkeypatch.setattr(
        signal_strategy,
        "_get_tp_sl_exit_signal",
        mock_tp_sl
    )

    result = signal_strategy._get_entry_candle_exit_signal(2, 0.05, 0.02)

    assert result == expected_signal
    assert calls == [(2, 0.05, 0.02)]


@pytest.fixture
def set_trade_data_strategy():
    instance = Strategy.__new__(Strategy)

    instance._requested_start = pd.Timestamp(
        "2024-01-01 00:00:00",
        tz="UTC"
    )

    instance._requested_stop = pd.Timestamp(
        "2024-01-01 03:00:00",
        tz="UTC"
    )

    instance._trade_df = pd.DataFrame()

    instance._timeframe = "1h"
    instance._timeframe_delta = pd.Timedelta(hours=1)

    return instance


def make_trade_data(rows):
    data = pd.DataFrame(
        [
            {
                "Open Time": int(
                    pd.Timestamp(open_time, tz="UTC").value // 1_000_000
                ),
                "Close Time": int(
                    pd.Timestamp(close_time, tz="UTC").value // 1_000_000
                ),
                "Open": open_price,
                "High": open_price + 2,
                "Low": open_price - 2,
                "Close": open_price + 1,
                "Volume": 1000,
            }
            for open_time, close_time, open_price in rows
        ]
    )

    data.index = pd.to_datetime(
        data["Open Time"],
        unit="ms",
        utc=True,
    )

    return data


def test_set_trade_data_returns_false_for_none(
    set_trade_data_strategy,
):
    assert set_trade_data_strategy._set_trade_data(None) is False


def test_set_trade_data_returns_false_for_empty_dataframe(
    set_trade_data_strategy,
):
    data = pd.DataFrame(
        columns=["Open Time", "Close Time", "Open", "Close"]
    )

    assert set_trade_data_strategy._set_trade_data(data) is False


def test_set_trade_data_selects_rows_within_requested_range(
    set_trade_data_strategy,
):
    data = make_trade_data([
        ("2024-01-01 00:00:00", "2024-01-01 01:00:00", 100),
        ("2024-01-01 01:00:00", "2024-01-01 02:00:00", 110),
        ("2024-01-01 02:00:00", "2024-01-01 02:59:00", 120),
    ])

    result = set_trade_data_strategy._set_trade_data(data)

    assert result is True
    assert len(set_trade_data_strategy._trade_df) == 3
    assert set_trade_data_strategy._trade_df["Open"].tolist() == [
        100, 110, 120
    ]


def test_set_trade_data_includes_start_boundary(
    set_trade_data_strategy,
):
    data = make_trade_data([
        ("2024-01-01 00:00:00", "2024-01-01 01:00:00", 100),
    ])

    result = set_trade_data_strategy._set_trade_data(data)

    assert result is True
    assert len(set_trade_data_strategy._trade_df) == 1


def test_set_trade_data_excludes_stop_boundary(
    set_trade_data_strategy,
):
    data = make_trade_data([
        ("2024-01-01 02:00:00", "2024-01-01 03:00:00", 100),
    ])

    result = set_trade_data_strategy._set_trade_data(data)

    assert result is False
    assert set_trade_data_strategy._trade_df.empty


def test_set_trade_data_returns_false_when_no_rows_are_valid(
    set_trade_data_strategy,
):
    data = make_trade_data([
        ("2023-12-31 22:00:00", "2023-12-31 23:00:00", 100),
        ("2024-01-01 03:00:00", "2024-01-01 04:00:00", 110),
    ])

    assert set_trade_data_strategy._set_trade_data(data) is False
    assert set_trade_data_strategy._trade_df.empty


def test_set_trade_data_creates_independent_copy(
    set_trade_data_strategy,
):
    data = make_trade_data([
        ("2024-01-01 00:00:00", "2024-01-01 01:00:00", 100),
    ])

    assert set_trade_data_strategy._set_trade_data(data) is True

    data.iloc[0, data.columns.get_loc("Close")] = 999

    assert set_trade_data_strategy._trade_df["Close"].iloc[0] != 999


@pytest.fixture
def reporting_strategy():
    instance = Strategy.__new__(Strategy)

    instance._ready = True
    instance._STRATEGY_NAME = "Test"

    instance._statistics = {
        "initial-capital": 1000.0,
        "capital": 1150.0,
        "total-return": 15.0,
        "total-trade": 10,
        "winning-trade": 7,
        "losing-trade": 3,
        "win-rate": 70.0,
        "commission-paid": 2.5,
        "liquidation-fee-paid": 0.5,
        "total-fees-paid": 3.0,
    }

    instance._trade_df = pd.DataFrame(
        {
            "Equity": [1000.0, 1050.0, 1100.0, 1150.0]
        },
        index=pd.date_range(
            "2024-01-01",
            periods=4,
            freq="h"
        )
    )

    return instance


def test_report_returns_false_when_not_ready(reporting_strategy):
    reporting_strategy._ready = False

    assert reporting_strategy.report() is False


def test_report_returns_false_without_statistics(reporting_strategy):
    reporting_strategy._statistics = {}

    assert reporting_strategy.report() is False


def test_report_returns_false_without_trade_data(reporting_strategy):
    reporting_strategy._trade_df = None

    assert reporting_strategy.report() is False


def test_report_returns_false_without_equity_column(reporting_strategy):
    reporting_strategy._trade_df = pd.DataFrame(
        {"Close": [100, 101, 102]}
    )

    assert reporting_strategy.report() is False


def test_report_calls_details_and_displays_graph(
    reporting_strategy,
    monkeypatch
):
    calls = {
        "details": 0,
        "show": 0,
    }

    class MockFigure:
        def show(self):
            calls["show"] += 1

    def mock_details():
        calls["details"] += 1
        return True

    def mock_graph():
        return MockFigure()

    monkeypatch.setattr(
        reporting_strategy,
        "_report_details",
        mock_details
    )

    monkeypatch.setattr(
        reporting_strategy,
        "_report_graph",
        mock_graph
    )

    assert reporting_strategy.report() is True
    assert calls == {"details": 1, "show": 1}


def test_report_graph_returns_false_when_results_are_unavailable(
    reporting_strategy
):
    reporting_strategy._ready = False

    assert reporting_strategy._report_graph() is False


def test_report_graph_returns_valid_figure(reporting_strategy):
    import matplotlib.pyplot as plt

    fig = reporting_strategy._report_graph()

    try:
        assert isinstance(fig, plt.Figure)
        assert len(fig.axes) == 1

        ax = fig.axes[0]

        assert ax.get_title() == "Equity Curve of Test Strategy"
        assert ax.get_xlabel() == "Date"
        assert ax.get_ylabel() == "Equity ($)"

        assert len(ax.lines) == 2

        assert ax.lines[0].get_label() == "Equity Curve"
        assert ax.lines[1].get_label() == "Initial Capital"

        assert list(ax.lines[0].get_ydata()) == [
            1000.0, 1050.0, 1100.0, 1150.0
        ]

        assert list(ax.lines[1].get_ydata()) == [
            1000.0, 1000.0
        ]

    finally:
        plt.close(fig)


def test_report_details_returns_false_when_results_are_unavailable(
    reporting_strategy
):
    reporting_strategy._ready = False

    assert reporting_strategy._report_details() is False


def test_report_details_prints_backtest_statistics(
    reporting_strategy,
    capsys
):
    result = reporting_strategy._report_details()

    output = capsys.readouterr().out

    assert result is True

    assert "Test Strategy" in output
    assert "Initial Capital: 1000.00 $" in output
    assert "Final Capital: 1150.00 $" in output
    assert "Profit-Loss: 150.00 $" in output
    assert "Total Return: 15.00 %" in output
    assert "Total Trades: 10" in output
    assert "Winning: 7" in output
    assert "Losing: 3" in output
    assert "Win-Rate: 70.00 %" in output
    assert "Commission Paid: 2.5000 $" in output
    assert "Liquidation Fees Paid: 0.5000 $" in output
    assert "Total Fees Paid: 3.0000 $" in output


@pytest.fixture
def backtest_runner():
    instance = Strategy.__new__(Strategy)

    instance._trade_df = pd.DataFrame(
        {
            "Open": [100, 100, 100, 100, 100],
            "High": [101, 101, 101, 101, 101],
            "Low": [99, 99, 99, 99, 99],
            "Close": [100, 101, 102, 103, 104],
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

    instance.entry_signals = {}
    instance.exit_signals = {}
    instance.entry_candle_exit_signals = {}

    instance.recorded_entries = []
    instance.recorded_trades = []
    instance.closed_positions = []

    instance.finalized = False

    instance._is_consecutive_candles = lambda i: True

    instance._get_entry_signal = lambda i: (
        instance.entry_signals.get(i)
    )

    instance._get_exit_signal = lambda i, tp, sl: (
        instance.exit_signals.get(i)
    )

    instance._get_pre_open_exit_signal = lambda i: None

    instance._get_open_exit_signal = lambda i, tp, sl: None

    instance._get_entry_candle_exit_signal = lambda i, tp, sl: (
        instance.entry_candle_exit_signals.get(i)
    )

    instance._get_exit_price = lambda i, reason: (
        instance._trade_df["Close"].iloc[i]
    )

    def open_position(side, price, margin_portion, commission_rate):
        return SimpleNamespace(
            side=side,
            liquidation_price=50.0,
        )

    instance._open_position = open_position

    def record_entry(price, date, side):
        instance.recorded_entries.append(
            (price, date, side)
        )

    instance._record_entry = record_entry

    def close_position(price, reason):
        instance.closed_positions.append(
            (price, reason)
        )
        instance.position = None

        return SimpleNamespace(
            exit_price=price,
            reason=reason,
        )

    instance._close_position = close_position

    def record_trade(result, date):
        instance.recorded_trades.append(
            (result, date)
        )

    instance._record_trade = record_trade

    def update_equity(price):
        instance._equity_curve.append(
            1000.0 + price
        )

    instance._update_equity = update_equity

    def finalize_backtest():
        instance.finalized = True

    instance._finalize_backtest = finalize_backtest

    return instance


def test_run_backtest_returns_false_for_none_data(backtest_runner):
    backtest_runner._trade_df = None

    assert backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    ) is False


def test_run_backtest_returns_false_for_insufficient_data(backtest_runner):
    backtest_runner._trade_df = backtest_runner._trade_df.iloc[:2]

    assert backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    ) is False


def test_run_backtest_without_entry_signals(backtest_runner):
    result = backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    )

    assert result is True
    assert backtest_runner.recorded_entries == []
    assert backtest_runner.recorded_trades == []
    assert backtest_runner.position is None


def test_run_backtest_does_not_enter_on_final_candle(backtest_runner):
    backtest_runner.entry_signals = {
        3: PositionSide.LONG,
    }

    backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    )

    # Signal at index 3 is evaluated at candle 4,
    # but the final candle itself cannot generate a new entry.
    assert len(backtest_runner.recorded_entries) == 0


def test_run_backtest_opens_position_on_valid_signal(backtest_runner):
    backtest_runner.entry_signals = {
        2: PositionSide.LONG,
    }

    backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    )

    assert len(backtest_runner.recorded_entries) == 1

    price, date, side = backtest_runner.recorded_entries[0]

    assert price == 100
    assert date == backtest_runner._trade_df.index[3]
    assert side == PositionSide.LONG


def test_run_backtest_closes_position_on_entry_candle(
    backtest_runner,
):
    backtest_runner.entry_signals = {
        2: PositionSide.LONG,
    }

    backtest_runner.entry_candle_exit_signals = {
        3: ExitReason.TAKE_PROFIT,
    }

    backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    )

    assert len(backtest_runner.recorded_entries) == 1
    assert len(backtest_runner.closed_positions) == 1
    assert backtest_runner.closed_positions[0][1] == ExitReason.TAKE_PROFIT
    assert len(backtest_runner.recorded_trades) == 1
    assert backtest_runner.position is None


def test_run_backtest_ignores_entry_signal_when_candles_are_not_consecutive(
    backtest_runner,
):
    backtest_runner.entry_signals = {
        2: PositionSide.LONG,
    }

    backtest_runner._is_consecutive_candles = lambda i: (
        i != 3
    )

    backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    )

    assert backtest_runner.recorded_entries == []


def test_run_backtest_force_closes_open_position_on_final_candle(
    backtest_runner,
):
    backtest_runner.position = SimpleNamespace(
        side=PositionSide.LONG,
        liquidation_price=50.0,
    )

    backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    )

    assert len(backtest_runner.closed_positions) == 1

    exit_price, exit_reason = backtest_runner.closed_positions[0]

    assert exit_price == 104
    assert exit_reason == ExitReason.FINAL_PRICE
    assert backtest_runner.position is None


def test_run_backtest_updates_equity_for_every_candle(backtest_runner):
    backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    )

    assert len(backtest_runner._equity_curve) == len(
        backtest_runner._trade_df
    )

    assert backtest_runner._trade_df["Equity"].tolist() == (
        backtest_runner._equity_curve
    )


def test_run_backtest_finalizes_after_processing_all_candles(
    backtest_runner,
):
    result = backtest_runner._run_backtest(
        0.2, 0.05, 0.02, 0.001
    )

    assert result is True
    assert backtest_runner.finalized is True


@pytest.mark.parametrize(
    "side, open_price, expected_reason",
    [
        (PositionSide.LONG, 98.0, ExitReason.STOP_LOSS),
        (PositionSide.LONG, 102.0, ExitReason.TAKE_PROFIT),
        (PositionSide.SHORT, 102.0, ExitReason.STOP_LOSS),
        (PositionSide.SHORT, 98.0, ExitReason.TAKE_PROFIT),
    ],
)
def test_open_exit_signal_detects_gap_exit(
    signal_strategy,
    side,
    open_price,
    expected_reason,
):
    signal_strategy.position = SimpleNamespace(
        side=side,
        entry_price=100.0,
        liquidation_price=50.0 if side == PositionSide.LONG else 150.0,
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[2], "Open"
    ] = open_price

    signal_strategy._get_liquidation_signal = lambda i, check_open=False: None

    result = signal_strategy._get_open_exit_signal(
        2, tp=0.01, sl=0.01
    )

    assert result == expected_reason


@pytest.mark.parametrize(
    "side, open_price, expected_reason",
    [
        (PositionSide.LONG, 99.0, ExitReason.STOP_LOSS),
        (PositionSide.LONG, 101.0, ExitReason.TAKE_PROFIT),
        (PositionSide.SHORT, 101.0, ExitReason.STOP_LOSS),
        (PositionSide.SHORT, 99.0, ExitReason.TAKE_PROFIT),
    ],
)
def test_open_exit_signal_triggers_at_exact_threshold(
    signal_strategy,
    side,
    open_price,
    expected_reason,
):
    signal_strategy.position = SimpleNamespace(
        side=side,
        entry_price=100.0,
        liquidation_price=50.0 if side == PositionSide.LONG else 150.0,
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[2], "Open"
    ] = open_price

    signal_strategy._get_liquidation_signal = lambda i, check_open=False: None

    result = signal_strategy._get_open_exit_signal(
        2, tp=0.01, sl=0.01
    )

    assert result == expected_reason


@pytest.mark.parametrize(
    "side, open_price",
    [
        (PositionSide.LONG, 100.0),
        (PositionSide.SHORT, 100.0),
    ],
)
def test_open_exit_signal_returns_none_at_entry_price(
    signal_strategy,
    side,
    open_price,
):
    signal_strategy.position = SimpleNamespace(
        side=side,
        entry_price=100.0,
        liquidation_price=50.0 if side == PositionSide.LONG else 150.0,
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[2], "Open"
    ] = open_price

    signal_strategy._get_liquidation_signal = lambda i, check_open=False: None

    result = signal_strategy._get_open_exit_signal(
        2, tp=0.05, sl=0.05
    )

    assert result is None


def test_open_exit_signal_prioritizes_stop_loss_when_both_thresholds_are_crossed(
    signal_strategy,
):
    signal_strategy.position = SimpleNamespace(
        side=PositionSide.LONG,
        entry_price=100.0,
        liquidation_price=50.0,
    )

    signal_strategy._trade_df.loc[
        signal_strategy._trade_df.index[2], "Open"
    ] = 90.0

    signal_strategy._get_liquidation_signal = lambda i, check_open=False: None

    result = signal_strategy._get_open_exit_signal(
        2, tp=0.05, sl=0.05
    )

    assert result == ExitReason.STOP_LOSS


def test_open_exit_signal_checks_liquidation_before_tp_sl(
    signal_strategy,
):
    signal_strategy.position = SimpleNamespace(
        side=PositionSide.LONG,
        entry_price=100.0,
        liquidation_price=50.0,
    )

    calls = []

    def mock_liquidation(i, check_open=False):
        calls.append((i, check_open))
        return ExitReason.LIQUIDATION

    signal_strategy._get_liquidation_signal = mock_liquidation

    result = signal_strategy._get_open_exit_signal(
        2, tp=0.05, sl=0.05
    )

    assert result == ExitReason.LIQUIDATION
    assert calls == [(2, True)]






