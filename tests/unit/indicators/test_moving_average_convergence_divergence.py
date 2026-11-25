
from datetime import datetime, timedelta, timezone

import pytest

from backtester.core.exceptions import (
    InvalidBarError,
    InvalidStateError,
)
from backtester.data.models import Bar
from backtester.indicators.moving_average_convergence_divergence import (
    MACD,
    MACDParameters,
)


def create_bars(closes):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    return [
        Bar(
            timestamp=start + timedelta(hours=i),
            open=price,
            high=price,
            low=price,
            close=price,
            volume=100.0,
        )
        for i, price in enumerate(closes)
    ]


def test_macd_warmup():

    parameters = MACDParameters(
        fast_period=2,
        slow_period=3,
        signal_period=2,
    )

    macd = MACD(parameters)
    bars = create_bars([10, 11, 13, 12])

    results = macd.calculate(bars)

    assert results[:3] == [None, None, None]

    output = results[3]

    assert output is not None
    assert output.macd == pytest.approx(0.3888888889)
    assert output.signal == pytest.approx(0.6111111111)
    assert output.histogram == pytest.approx(-0.2222222222)


def test_macd_output_structure():

    macd = MACD(MACDParameters())
    bars = create_bars(range(100, 140))

    results = macd.calculate(bars)

    output = results[-1]

    assert output is not None
    assert output.histogram == pytest.approx(
        output.macd - output.signal
    )


def test_macd_batch_and_incremental_consistency():

    bars = create_bars([
        100, 102, 101, 104, 103, 105, 102,
        106, 108, 107, 110, 109, 112, 111,
        115, 113, 116, 114, 118, 120, 117,
        121, 119, 123, 122, 125, 124, 128,
        126, 130, 129, 132, 131, 135, 133,
        137, 136, 140,
    ])

    batch_macd = MACD(MACDParameters())
    batch_results = batch_macd.calculate(bars)

    incremental_macd = MACD(MACDParameters())
    incremental_results = [
        incremental_macd.update(bar)
        for bar in bars
    ]

    assert batch_results == incremental_results


def test_macd_state_restore():

    bars = create_bars(range(100, 150))

    original_macd = MACD(MACDParameters())

    for bar in bars[:35]:
        original_macd.update(bar)

    saved_state = original_macd.get_state()

    restored_macd = MACD(MACDParameters())
    restored_macd.set_state(saved_state)

    original_results = [
        original_macd.update(bar)
        for bar in bars[35:]
    ]

    restored_results = [
        restored_macd.update(bar)
        for bar in bars[35:]
    ]

    assert original_results == restored_results


def test_macd_rejects_state_with_different_parameters():

    first_macd = MACD(
        MACDParameters(fast_period=5, slow_period=10, signal_period=3)
    )

    second_macd = MACD(
        MACDParameters(fast_period=5, slow_period=12, signal_period=3)
    )

    state = first_macd.get_state()

    with pytest.raises(InvalidStateError):
        second_macd.set_state(state)


def test_macd_rejects_invalid_bar():

    macd = MACD(MACDParameters())

    with pytest.raises(InvalidBarError):
        macd.update("invalid")


def test_macd_reset():

    macd = MACD(MACDParameters())
    bars = create_bars(range(100, 140))

    macd.calculate(bars)

    macd.reset()

    state = macd.get_state()

    assert state.samples_count == 0
    assert state.fast_ema_state.samples_count == 0
    assert state.slow_ema_state.samples_count == 0
    assert state.signal_ema_state.samples_count == 0


def test_macd_invalid_parameters():

    with pytest.raises(ValueError):
        MACDParameters(fast_period=26, slow_period=26)

    with pytest.raises(ValueError):
        MACDParameters(signal_period=0)
