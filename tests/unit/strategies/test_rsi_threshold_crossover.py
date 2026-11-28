
from datetime import datetime, timezone

import pytest

from backtester.core.signals import SignalType, PositionSide
from backtester.data.models import Bar
from backtester.indicators.models import SingleValueOutput
from backtester.strategies.rsi_threshold_crossover import (
    RSIThresholdCrossoverStrategy,
)


@pytest.fixture
def strategy():
    return RSIThresholdCrossoverStrategy()


@pytest.fixture
def bar():
    return Bar(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        open=100,
        high=105,
        low=95,
        close=102,
        volume=1000,
    )


def make_indicators(rsi):
    return {
        "rsi": (
            None if rsi is None else SingleValueOutput(value=rsi)
        )
    }


def test_no_signal_on_first_valid_value(strategy, bar):
    assert strategy.on_bar(bar, make_indicators(50)) is None


@pytest.mark.parametrize(
    ("previous", "current", "expected_side"),
    [
        (35, 25, PositionSide.SHORT),
        (25, 35, PositionSide.LONG),
        (65, 75, PositionSide.SHORT),
        (75, 65, PositionSide.LONG),
    ],
)
def test_rsi_threshold_crossovers(
    strategy,
    bar,
    previous,
    current,
    expected_side,
):
    strategy.on_bar(bar, make_indicators(previous))

    signal = strategy.on_bar(bar, make_indicators(current))

    assert signal is not None
    assert signal.signal_type == SignalType.ENTRY
    assert signal.side == expected_side
    assert signal.price == bar.close
    assert signal.timestamp == bar.timestamp


@pytest.mark.parametrize(
    ("previous", "current"),
    [
        (40, 35),
        (20, 15),
        (60, 65),
        (80, 85),
    ],
)
def test_no_signal_without_threshold_crossover(
    strategy,
    bar,
    previous,
    current,
):
    strategy.on_bar(bar, make_indicators(previous))

    signal = strategy.on_bar(bar, make_indicators(current))

    assert signal is None


def test_no_signal_during_warmup(strategy, bar):
    assert strategy.on_bar(bar, make_indicators(None)) is None


def test_warmup_resets_previous_value(strategy, bar):
    strategy.on_bar(bar, make_indicators(35))
    strategy.on_bar(bar, make_indicators(None))

    signal = strategy.on_bar(bar, make_indicators(25))

    assert signal is None


def test_reset_clears_previous_value(strategy, bar):
    strategy.on_bar(bar, make_indicators(35))
    strategy.reset()

    signal = strategy.on_bar(bar, make_indicators(25))

    assert signal is None


def test_missing_rsi_raises_error(strategy, bar):
    with pytest.raises(KeyError):
        strategy.on_bar(bar, {})


def test_invalid_rsi_output_raises_error(strategy, bar):
    with pytest.raises(TypeError):
        strategy.on_bar(bar, {"rsi": 50})


@pytest.mark.parametrize("value", [-1, 101])
def test_rsi_out_of_range_raises_error(strategy, bar, value):
    with pytest.raises(ValueError):
        strategy.on_bar(bar, make_indicators(value))


def test_invalid_bar_raises_error(strategy):
    with pytest.raises(TypeError):
        strategy.on_bar(None, make_indicators(50))


def test_default_parameters():
    strategy = RSIThresholdCrossoverStrategy()

    assert strategy.parameters == {
        "oversold_level": 30.0,
        "overbought_level": 70.0,
    }


def test_custom_parameters():
    strategy = RSIThresholdCrossoverStrategy(
        oversold_level=25,
        overbought_level=75,
    )

    assert strategy.parameters == {
        "oversold_level": 25.0,
        "overbought_level": 75.0,
    }


def test_custom_thresholds_are_used_for_signals(bar):
    strategy = RSIThresholdCrossoverStrategy(
        oversold_level=25,
        overbought_level=75,
    )

    strategy.on_bar(bar, make_indicators(30))
    signal = strategy.on_bar(bar, make_indicators(24))

    assert signal is not None
    assert signal.side == PositionSide.SHORT


def test_parameters_are_immutable():
    strategy = RSIThresholdCrossoverStrategy()

    with pytest.raises(TypeError):
        strategy.parameters["oversold_level"] = 20.0


@pytest.mark.parametrize(
    ("oversold", "overbought"),
    [
        (True, 70),
        (30, False),
        ("30", 70),
        (30, "70"),
    ],
)
def test_non_numeric_thresholds_raise_type_error(
    oversold,
    overbought,
):
    with pytest.raises(TypeError):
        RSIThresholdCrossoverStrategy(oversold, overbought)


@pytest.mark.parametrize(
    ("oversold", "overbought"),
    [
        (-1, 70),
        (30, 101),
        (float("inf"), 70),
        (30, float("nan")),
        (70, 30),
        (30, 30),
    ],
)
def test_invalid_thresholds_raise_value_error(
    oversold,
    overbought,
):
    with pytest.raises(ValueError):
        RSIThresholdCrossoverStrategy(oversold, overbought)

