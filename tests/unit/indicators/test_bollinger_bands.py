
from datetime import datetime, timedelta, timezone
from math import isclose, sqrt

import pytest

from backtester.data.models import Bar
from backtester.indicators.bollinger_bands import (
    BollingerBands,
    BollingerParameters,
)


def make_bars(values):
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)

    return [
        Bar(
            timestamp=start + timedelta(hours=i),
            open=value,
            high=value,
            low=value,
            close=value,
            volume=100,
        )
        for i, value in enumerate(values)
    ]


def test_bollinger_warmup():
    indicator = BollingerBands(
        BollingerParameters(period=3)
    )

    outputs = indicator.calculate([*make_bars([10, 12])])

    assert outputs == [None, None]


def test_bollinger_calculates_expected_values():
    indicator = BollingerBands(
        BollingerParameters(period=3, std_dev=2)
    )

    output = indicator.calculate(make_bars([10, 12, 14]))[-1]

    expected_std = sqrt(8 / 3)

    assert output.middle == pytest.approx(12)
    assert output.upper == pytest.approx(12 + 2 * expected_std)
    assert output.lower == pytest.approx(12 - 2 * expected_std)


def test_bollinger_uses_rolling_window():
    indicator = BollingerBands(
        BollingerParameters(period=3)
    )

    outputs = indicator.calculate(
        make_bars([10, 12, 14, 16])
    )

    output = outputs[-1]
    expected_std = sqrt(8 / 3)

    assert output.middle == pytest.approx(14)
    assert output.upper == pytest.approx(14 + 2 * expected_std)
    assert output.lower == pytest.approx(14 - 2 * expected_std)


def test_bollinger_batch_incremental_consistency():
    bars = make_bars([10, 12, 14, 16, 13, 18, 20])

    batch_indicator = BollingerBands(
        BollingerParameters(period=3)
    )
    batch_outputs = batch_indicator.calculate(bars)

    incremental_indicator = BollingerBands(
        BollingerParameters(period=3)
    )
    incremental_outputs = [
        incremental_indicator.update(bar)
        for bar in bars
    ]

    assert batch_outputs == incremental_outputs


def test_bollinger_state_restore():
    bars = make_bars([10, 12, 14, 16, 13, 18])

    original = BollingerBands(
        BollingerParameters(period=3)
    )

    for bar in bars[:4]:
        original.update(bar)

    state = original.get_state()

    restored = BollingerBands(
        BollingerParameters(period=3)
    )
    restored.set_state(state)

    original_output = original.update(bars[4])
    restored_output = restored.update(bars[4])

    assert original_output == restored_output


def test_bollinger_rejects_state_with_different_parameters():
    first = BollingerBands(
        BollingerParameters(period=3)
    )
    second = BollingerBands(
        BollingerParameters(period=5)
    )

    state = first.get_state()

    with pytest.raises(Exception):
        second.set_state(state)


def test_bollinger_reset():
    indicator = BollingerBands(
        BollingerParameters(period=3)
    )

    indicator.calculate(make_bars([10, 12, 14]))

    indicator.reset()

    assert indicator.get_state().samples_count == 0
    assert len(indicator.get_state().values) == 0


def test_bollinger_large_values_numerical_stability():
    indicator = BollingerBands(
        BollingerParameters(period=3, std_dev=2)
    )

    output = indicator.calculate(
        make_bars([100_000_000, 100_000_001, 100_000_002])
    )[-1]

    assert output.upper > output.middle
    assert output.lower < output.middle
    assert output.upper - output.middle == pytest.approx(
        2 * sqrt(2 / 3),
        rel=1e-3,
    )
