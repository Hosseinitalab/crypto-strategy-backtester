
from datetime import datetime, timedelta, timezone

import pytest

from backtester.core.exceptions import (
    InvalidBarError,
    InvalidStateError,
)
from backtester.data.models import Bar
from backtester.indicators.relative_strength_index import (
    RSI,
    RSIParameters,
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


def test_rsi_warmup():

    rsi = RSI(RSIParameters(period=3))
    bars = create_bars([10, 11, 12, 13])

    results = rsi.calculate(bars)

    assert results[:3] == [None, None, None]
    assert results[3].value == pytest.approx(100.0)


def test_rsi_in_uptrend():

    rsi = RSI(RSIParameters(period=3))
    bars = create_bars([10, 11, 12, 13, 14])

    results = rsi.calculate(bars)

    assert results[-1].value == pytest.approx(100.0)


def test_rsi_in_downtrend():

    rsi = RSI(RSIParameters(period=3))
    bars = create_bars([14, 13, 12, 11, 10])

    results = rsi.calculate(bars)

    assert results[-1].value == pytest.approx(0.0)


def test_rsi_in_flat_market():

    rsi = RSI(RSIParameters(period=3))
    bars = create_bars([10, 10, 10, 10, 10])

    results = rsi.calculate(bars)

    assert results[-1].value == pytest.approx(50.0)


def test_rsi_batch_and_incremental_consistency():

    bars = create_bars([10, 11, 10, 12, 11, 13, 12, 14])

    batch_rsi = RSI(RSIParameters(period=3))
    batch_results = batch_rsi.calculate(bars)

    incremental_rsi = RSI(RSIParameters(period=3))
    incremental_results = [
        incremental_rsi.update(bar)
        for bar in bars
    ]

    assert batch_results == incremental_results


def test_rsi_state_restore():

    bars = create_bars([10, 11, 10, 12, 11, 13, 12, 14])

    original_rsi = RSI(RSIParameters(period=3))

    for bar in bars[:5]:
        original_rsi.update(bar)

    saved_state = original_rsi.get_state()

    restored_rsi = RSI(RSIParameters(period=3))
    restored_rsi.set_state(saved_state)

    original_results = [
        original_rsi.update(bar)
        for bar in bars[5:]
    ]

    restored_results = [
        restored_rsi.update(bar)
        for bar in bars[5:]
    ]

    assert original_results == restored_results


def test_rsi_rejects_state_with_different_parameters():

    first_rsi = RSI(RSIParameters(period=3))
    second_rsi = RSI(RSIParameters(period=5))

    state = first_rsi.get_state()

    with pytest.raises(InvalidStateError):
        second_rsi.set_state(state)


def test_rsi_rejects_invalid_bar():

    rsi = RSI(RSIParameters(period=3))

    with pytest.raises(InvalidBarError):
        rsi.update("invalid")
