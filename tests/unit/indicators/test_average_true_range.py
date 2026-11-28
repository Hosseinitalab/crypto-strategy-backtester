
from datetime import datetime, timedelta, timezone

import pytest

from backtester.data.models import Bar
from backtester.core.exceptions import InvalidBarError, InvalidStateError
from backtester.indicators.average_true_range import (
    ATR,
    ATRParameters,
    ATRState,
)


@pytest.fixture
def bars():
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)

    values = [
        (10, 12, 9, 11),
        (11, 14, 10, 13),
        (13, 15, 11, 12),
        (12, 14, 10, 11),
        (11, 13, 9, 12),
    ]

    return [
        Bar(
            timestamp=start + timedelta(hours=i),
            open=open_price,
            high=high,
            low=low,
            close=close,
            volume=100,
        )
        for i, (open_price, high, low, close) in enumerate(values)
    ]


def test_atr_batch_calculation(bars):
    atr = ATR(ATRParameters(period=3))

    outputs = atr.calculate(bars)

    assert len(outputs) == len(bars)

    assert outputs[0] is None
    assert outputs[1] is None

    initial_atr = 11 / 3
    second_atr = (2 * initial_atr + 4) / 3
    third_atr = (2 * second_atr + 4) / 3

    assert outputs[2].value == pytest.approx(initial_atr)
    assert outputs[3].value == pytest.approx(second_atr)
    assert outputs[4].value == pytest.approx(third_atr)


def test_atr_incremental_calculation(bars):
    atr = ATR(ATRParameters(period=3))

    outputs = [atr.update(bar) for bar in bars]

    assert outputs[0] is None
    assert outputs[1] is None

    assert outputs[2].value == pytest.approx(11 / 3)
    assert outputs[3].value == pytest.approx(34 / 9)
    assert outputs[4].value == pytest.approx(104 / 27)


def test_atr_batch_and_incremental_consistency(bars):
    batch_atr = ATR(ATRParameters(period=3))
    incremental_atr = ATR(ATRParameters(period=3))

    batch_outputs = batch_atr.calculate(bars)

    incremental_outputs = [
        incremental_atr.update(bar)
        for bar in bars
    ]

    for batch, incremental in zip(
        batch_outputs,
        incremental_outputs,
    ):
        if batch is None:
            assert incremental is None
        else:
            assert incremental.value == pytest.approx(
                batch.value
            )


def test_atr_period_one(bars):
    atr = ATR(ATRParameters(period=1))

    outputs = atr.calculate(bars)

    expected_true_ranges = [3, 4, 4, 4, 4]

    for output, expected in zip(outputs, expected_true_ranges):
        assert output.value == pytest.approx(expected)


def test_atr_state_restore(bars):
    original_atr = ATR(ATRParameters(period=3))

    for bar in bars[:4]:
        original_atr.update(bar)

    saved_state = original_atr.get_state()

    assert saved_state.period == 3
    assert saved_state.samples_count == 4
    assert saved_state.previous_atr == pytest.approx(34 / 9)
    assert saved_state.initial_sum == 0.0

    expected = original_atr.update(bars[4])

    restored_atr = ATR(ATRParameters(period=3))
    restored_atr.set_state(saved_state)

    actual = restored_atr.update(bars[4])

    assert actual.value == pytest.approx(expected.value)


def test_atr_state_restore_during_warmup(bars):
    original_atr = ATR(ATRParameters(period=3))

    original_atr.update(bars[0])
    original_atr.update(bars[1])

    saved_state = original_atr.get_state()

    assert saved_state.samples_count == 2
    assert saved_state.previous_atr is None
    assert saved_state.initial_sum == pytest.approx(7)

    restored_atr = ATR(ATRParameters(period=3))
    restored_atr.set_state(saved_state)

    original_output = original_atr.update(bars[2])
    restored_output = restored_atr.update(bars[2])

    assert original_output.value == pytest.approx(
        restored_output.value
    )


def test_atr_reset(bars):
    atr = ATR(ATRParameters(period=3))

    for bar in bars[:4]:
        atr.update(bar)

    atr.reset()

    state = atr.get_state()

    assert state.samples_count == 0
    assert state.initial_sum == 0.0
    assert state.previous_atr is None
    assert state.previous_close is None

    outputs = atr.calculate(bars)

    assert outputs[0] is None
    assert outputs[1] is None
    assert outputs[2].value == pytest.approx(11 / 3)


def test_atr_empty_input():
    atr = ATR(ATRParameters(period=3))

    outputs = atr.calculate([])

    assert outputs == []

    state = atr.get_state()

    assert state.samples_count == 0
    assert state.previous_atr is None


def test_atr_incomplete_warmup(bars):
    atr = ATR(ATRParameters(period=3))

    outputs = atr.calculate(bars[:2])

    assert outputs == [None, None]

    state = atr.get_state()

    assert state.samples_count == 2
    assert state.previous_atr is None
    assert state.initial_sum == pytest.approx(7)
    assert state.previous_close == pytest.approx(13)


def test_atr_invalid_period_zero():
    with pytest.raises(ValueError):
        ATRParameters(period=0)


def test_atr_invalid_period_negative():
    with pytest.raises(ValueError):
        ATRParameters(period=-5)


def test_atr_invalid_period_type():
    with pytest.raises(TypeError):
        ATRParameters(period=2.5)


def test_atr_rejects_boolean_period():
    with pytest.raises(TypeError):
        ATRParameters(period=True)


def test_atr_rejects_invalid_bar():
    atr = ATR(ATRParameters(period=3))

    with pytest.raises(InvalidBarError):
        atr.update("invalid")


def test_atr_rejects_invalid_bar_in_batch(bars):
    atr = ATR(ATRParameters(period=3))

    with pytest.raises(InvalidBarError):
        atr.calculate([bars[0], "invalid"])


def test_atr_rejects_non_sequence_input():
    atr = ATR(ATRParameters(period=3))

    with pytest.raises(TypeError):
        atr.calculate(iter([]))


def test_atr_rejects_invalid_parameters_type():
    with pytest.raises(TypeError):
        ATR(None)


def test_atr_rejects_invalid_state_type():
    atr = ATR(ATRParameters(period=3))

    with pytest.raises(InvalidStateError):
        atr.set_state(None)


def test_atr_rejects_negative_samples_count():
    atr = ATR(ATRParameters(period=3))

    invalid_state = ATRState(
        period=3,
        samples_count=-1,
    )

    with pytest.raises(InvalidStateError):
        atr.set_state(invalid_state)


def test_atr_rejects_missing_previous_atr():
    atr = ATR(ATRParameters(period=3))

    invalid_state = ATRState(
        period=3,
        samples_count=3,
        initial_sum=0.0,
        previous_atr=None,
        previous_close=12.0,
    )

    with pytest.raises(InvalidStateError):
        atr.set_state(invalid_state)


def test_atr_rejects_nonzero_initial_sum_after_warmup():
    atr = ATR(ATRParameters(period=3))

    invalid_state = ATRState(
        period=3,
        samples_count=3,
        initial_sum=10.0,
        previous_atr=11 / 3,
        previous_close=12.0,
    )

    with pytest.raises(InvalidStateError):
        atr.set_state(invalid_state)


def test_atr_rejects_state_with_different_period():
    atr = ATR(ATRParameters(period=3))

    invalid_state = ATRState(
        period=5,
        samples_count=0,
    )

    with pytest.raises(InvalidStateError):
        atr.set_state(invalid_state)


def test_atr_update_preserves_state_on_calculation_error(bars):
    atr = ATR(ATRParameters(period=1))

    atr.update(bars[0])
    state_before = atr.get_state()

    # This Bar is valid, but its True Range overflows float.
    invalid_calculation_bar = Bar(
        timestamp=bars[1].timestamp,
        open=0.0,
        high=1e308,
        low=-1e308,
        close=0.0,
        volume=100.0,
    )

    with pytest.raises(ValueError):
        atr.update(invalid_calculation_bar)

    assert atr.get_state() == state_before


def test_atr_batch_preserves_state_on_invalid_input(bars):
    atr = ATR(ATRParameters(period=3))

    atr.update(bars[0])
    state_before = atr.get_state()

    with pytest.raises(InvalidBarError):
        atr.calculate([bars[1], "invalid"])

    assert atr.get_state() == state_before


