from datetime import datetime, timezone

import pytest

from backtester.core.signals import SignalType, PositionSide
from backtester.data.models import Bar
from backtester.indicators.models import SingleValueOutput
from backtester.strategies.moving_average_crossover import (
    MovingAverageCrossoverStrategy,
)


@pytest.fixture
def strategy():
    return MovingAverageCrossoverStrategy()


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


def make_indicators(fast, slow):
    return {
        "fast_sma": (
            None if fast is None else SingleValueOutput(value=fast)
        ),
        "slow_sma": (
            None if slow is None else SingleValueOutput(value=slow)
        ),
    }


def test_no_signal_during_warmup(strategy, bar):
    indicators = make_indicators(100, None)

    assert strategy.on_bar(bar, indicators) is None


def test_no_signal_on_first_valid_values(strategy, bar):
    indicators = make_indicators(100, 105)

    assert strategy.on_bar(bar, indicators) is None


def test_bullish_crossover_generates_long_entry(strategy, bar):
    strategy.on_bar(bar, make_indicators(100, 105))

    signal = strategy.on_bar(
        bar,
        make_indicators(106, 105),
    )

    assert signal is not None
    assert signal.signal_type == SignalType.ENTRY
    assert signal.side == PositionSide.LONG
    assert signal.price == bar.close
    assert signal.timestamp == bar.timestamp


def test_bearish_crossover_generates_short_entry(strategy, bar):
    strategy.on_bar(bar, make_indicators(106, 105))

    signal = strategy.on_bar(
        bar,
        make_indicators(104, 105),
    )

    assert signal is not None
    assert signal.signal_type == SignalType.ENTRY
    assert signal.side == PositionSide.SHORT


def test_no_signal_without_crossover(strategy, bar):
    strategy.on_bar(bar, make_indicators(100, 105))

    signal = strategy.on_bar(
        bar,
        make_indicators(101, 105),
    )

    assert signal is None


def test_warmup_resets_previous_values(strategy, bar):
    strategy.on_bar(bar, make_indicators(100, 105))

    strategy.on_bar(bar, make_indicators(None, None))

    signal = strategy.on_bar(
        bar,
        make_indicators(110, 105),
    )

    assert signal is None


def test_reset_clears_previous_values(strategy, bar):
    strategy.on_bar(bar, make_indicators(100, 105))

    strategy.reset()

    signal = strategy.on_bar(
        bar,
        make_indicators(110, 105),
    )

    assert signal is None


def test_missing_indicator_raises_error(strategy, bar):
    with pytest.raises(KeyError):
        strategy.on_bar(
            bar,
            {"fast_sma": SingleValueOutput(value=100)},
        )


def test_invalid_indicator_output_raises_error(strategy, bar):
    with pytest.raises(TypeError):
        strategy.on_bar(
            bar,
            {
                "fast_sma": 100,
                "slow_sma": SingleValueOutput(value=105),
            },
        )


def test_invalid_bar_raises_error(strategy):
    with pytest.raises(TypeError):
        strategy.on_bar(
            None,
            make_indicators(100, 105),
        )
