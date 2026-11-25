
from datetime import datetime, timedelta, timezone

import pytest

from backtester.core.exceptions import InvalidStateError
from backtester.data.models import Bar
from backtester.indicators.donchian_channel import (
    DonchianChannel,
    DonchianParameters,
)


def make_bars(values):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    return [
        Bar(
            timestamp=start + timedelta(hours=i),
            open=value,
            high=value + 2,
            low=value - 2,
            close=value,
            volume=100,
        )
        for i, value in enumerate(values)
    ]


def test_donchian_warmup():

    indicator = DonchianChannel(
        DonchianParameters(period=3)
    )

    outputs = indicator.calculate(
        make_bars([10, 12])
    )

    assert outputs == [None, None]


def test_donchian_calculates_expected_values():

    indicator = DonchianChannel(
        DonchianParameters(period=3)
    )

    output = indicator.calculate(
        make_bars([10, 12, 14])
    )[-1]

    assert output.upper == pytest.approx(16)
    assert output.lower == pytest.approx(8)
    assert output.middle == pytest.approx(12)


def test_donchian_uses_rolling_window():

    indicator = DonchianChannel(
        DonchianParameters(period=3)
    )

    outputs = indicator.calculate(
        make_bars([10, 12, 14, 16])
    )

    output = outputs[-1]

    assert output.upper == pytest.approx(18)
    assert output.lower == pytest.approx(10)
    assert output.middle == pytest.approx(14)


def test_donchian_batch_incremental_consistency():

    bars = make_bars([10, 12, 14, 16, 13, 18])

    batch_indicator = DonchianChannel(
        DonchianParameters(period=3)
    )

    batch_outputs = batch_indicator.calculate(bars)

    incremental_indicator = DonchianChannel(
        DonchianParameters(period=3)
    )

    incremental_outputs = [
        incremental_indicator.update(bar)
        for bar in bars
    ]

    assert batch_outputs == incremental_outputs


def test_donchian_state_restore():

    bars = make_bars([10, 12, 14, 16, 13])

    original = DonchianChannel(
        DonchianParameters(period=3)
    )

    for bar in bars[:4]:
        original.update(bar)

    state = original.get_state()

    restored = DonchianChannel(
        DonchianParameters(period=3)
    )

    restored.set_state(state)

    assert original.update(bars[4]) == restored.update(bars[4])


def test_donchian_rejects_state_with_different_parameters():

    first = DonchianChannel(
        DonchianParameters(period=3)
    )

    second = DonchianChannel(
        DonchianParameters(period=5)
    )

    with pytest.raises(InvalidStateError):
        second.set_state(first.get_state())


def test_donchian_reset():

    indicator = DonchianChannel(
        DonchianParameters(period=3)
    )

    indicator.calculate(make_bars([10, 12, 14]))

    indicator.reset()

    state = indicator.get_state()

    assert state.samples_count == 0
    assert len(state.highs) == 0
    assert len(state.lows) == 0


def test_donchian_rejects_invalid_bar():

    indicator = DonchianChannel(
        DonchianParameters(period=3)
    )

    with pytest.raises(Exception):
        indicator.update(None)
