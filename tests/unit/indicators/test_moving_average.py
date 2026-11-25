from datetime import datetime, timedelta, timezone

from backtester.data.models import Bar
from backtester.indicators.moving_average import SMA, SMAParameters
from backtester.indicators.models import SingleValueOutput


def create_bars(values):

    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    return [
        Bar(
            timestamp=start + timedelta(hours=i),
            open=value,
            high=value,
            low=value,
            close=value,
            volume=100
        )
        for i, value in enumerate(values)
    ]


def test_sma_batch_calculation():

    sma = SMA(SMAParameters(period=3))
    bars = create_bars([10, 20, 30, 40, 50])

    results = sma.calculate(bars)

    assert results == [
        None,
        None,
        SingleValueOutput(20),
        SingleValueOutput(30),
        SingleValueOutput(40)
    ]


def test_sma_incremental_calculation():

    sma = SMA(SMAParameters(period=3))
    bars = create_bars([10, 20, 30, 40, 50])

    results = [sma.update(bar) for bar in bars]

    assert results == [
        None,
        None,
        SingleValueOutput(20),
        SingleValueOutput(30),
        SingleValueOutput(40)
    ]


def test_sma_batch_and_incremental_consistency():

    bars = create_bars([10, 20, 30, 40, 50])

    batch_sma = SMA(SMAParameters(period=3))
    incremental_sma = SMA(SMAParameters(period=3))

    batch_results = batch_sma.calculate(bars)
    incremental_results = [
        incremental_sma.update(bar) for bar in bars
    ]

    assert batch_results == incremental_results


def test_sma_state_restore():

    bars = create_bars([10, 20, 30, 40, 50])

    sma1 = SMA(SMAParameters(period=3))

    sma1.update(bars[0])
    sma1.update(bars[1])

    state = sma1.get_state()

    sma2 = SMA(SMAParameters(period=3))
    sma2.set_state(state)

    result1 = sma1.update(bars[2])
    result2 = sma2.update(bars[2])

    assert result1 == result2