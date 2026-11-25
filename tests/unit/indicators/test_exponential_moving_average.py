
from datetime import datetime, timedelta, timezone

import pytest

from backtester.data.models import Bar
from backtester.indicators.exponential_moving_average import (
    EMA,
    EMAParameters,
    EMAState,
)

from backtester.core.exceptions import InvalidStateError
from backtester.core.exceptions import InvalidBarError

@pytest.fixture
def bars():

    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    closes = [10, 20, 30, 40, 50]

    return [
        Bar(
            timestamp=start + timedelta(hours=i),
            open=value,
            high=value,
            low=value,
            close=value,
            volume=100
        )
        for i, value in enumerate(closes)
    ]


def test_ema_batch_calculation(bars):

    ema = EMA(EMAParameters(period=3))

    outputs = ema.calculate(bars)

    assert len(outputs) == len(bars)

    assert outputs[0] is None
    assert outputs[1] is None

    assert outputs[2].value == pytest.approx(20)
    assert outputs[3].value == pytest.approx(30)
    assert outputs[4].value == pytest.approx(40)


def test_ema_incremental_calculation(bars):

    ema = EMA(EMAParameters(period=3))

    outputs = [ema.update(bar) for bar in bars]

    assert outputs[0] is None
    assert outputs[1] is None

    assert outputs[2].value == pytest.approx(20)
    assert outputs[3].value == pytest.approx(30)
    assert outputs[4].value == pytest.approx(40)


def test_ema_batch_and_incremental_consistency(bars):

    batch_ema = EMA(EMAParameters(period=3))
    incremental_ema = EMA(EMAParameters(period=3))

    batch_outputs = batch_ema.calculate(bars)
    incremental_outputs = [
        incremental_ema.update(bar)
        for bar in bars
    ]

    for batch, incremental in zip(batch_outputs, incremental_outputs):

        if batch is None:
            assert incremental is None
        else:
            assert incremental.value == pytest.approx(batch.value)


def test_ema_state_restore(bars):

    ema = EMA(EMAParameters(period=3, source="close"))

    for bar in bars[:4]:
        ema.update(bar)

    saved_state = ema.get_state()

    assert saved_state.period == 3
    assert saved_state.source == "close"

    expected = ema.update(bars[4])

    restored_ema = EMA(EMAParameters(period=3, source="close"))
    restored_ema.set_state(saved_state)

    actual = restored_ema.update(bars[4])

    assert actual.value == pytest.approx(expected.value)


def test_ema_period_one(bars):

    ema = EMA(EMAParameters(period=1))

    outputs = ema.calculate(bars)

    assert len(outputs) == len(bars)

    for output, bar in zip(outputs, bars):
        assert output.value == pytest.approx(bar.close)


def test_ema_empty_input():

    ema = EMA(EMAParameters(period=3))

    outputs = ema.calculate([])

    assert outputs == []
    assert ema.get_state().samples_count == 0
    assert ema.get_state().previous_ema is None


def test_ema_incomplete_warmup(bars):

    ema = EMA(EMAParameters(period=3))

    outputs = ema.calculate(bars[:2])

    assert outputs == [None, None]

    state = ema.get_state()

    assert state.samples_count == 2
    assert state.previous_ema is None
    assert state.initial_sum == pytest.approx(30)


def test_ema_state_restore_during_warmup(bars):

    original_ema = EMA(EMAParameters(period=3))

    original_ema.update(bars[0])
    original_ema.update(bars[1])

    saved_state = original_ema.get_state()

    restored_ema = EMA(EMAParameters(period=3))
    restored_ema.set_state(saved_state)

    original_output = original_ema.update(bars[2])
    restored_output = restored_ema.update(bars[2])

    assert original_output.value == pytest.approx(
        restored_output.value
    )


def test_ema_invalid_period_zero():

    with pytest.raises(ValueError):
        EMAParameters(period=0)


def test_ema_invalid_period_type():

    with pytest.raises(TypeError):
        EMAParameters(period=2.5)


def test_ema_invalid_source():

    with pytest.raises(ValueError):
        EMAParameters(period=3, source="volume")


def test_ema_rejects_invalid_state_type():

    ema = EMA(EMAParameters(period=3))

    with pytest.raises(InvalidStateError):
        ema.set_state(None)


def test_ema_rejects_negative_samples_count():

    ema = EMA(EMAParameters(period=3))

    invalid_state = EMAState(
        period=3,
        source="close",
        samples_count=-1,
        initial_sum=0.0,
        previous_ema=None
    )

    with pytest.raises(InvalidStateError):
        ema.set_state(invalid_state)


def test_ema_rejects_missing_previous_ema():

    ema = EMA(EMAParameters(period=3))

    invalid_state = EMAState(
        period=3,
        source="close",
        samples_count=3,
        initial_sum=60.0,
        previous_ema=None
    )

    with pytest.raises(InvalidStateError):
        ema.set_state(invalid_state)


def test_ema_rejects_inconsistent_initial_ema():

    ema = EMA(EMAParameters(period=3))

    invalid_state = EMAState(
        period=3,
        source="close",
        samples_count=3,
        initial_sum=60.0,
        previous_ema=30.0
    )

    with pytest.raises(InvalidStateError):
        ema.set_state(invalid_state)


def test_ema_rejects_invalid_bar():

    ema = EMA(EMAParameters(period=3))

    with pytest.raises(InvalidBarError):
        ema.update("invalid")


def test_ema_rejects_invalid_bar_in_batch(bars):

    ema = EMA(EMAParameters(period=3))

    with pytest.raises(InvalidBarError):
        ema.calculate([bars[0], "invalid"])


def test_ema_rejects_state_with_different_parameters(bars):

    ema = EMA(EMAParameters(period=3, source="close"))

    for bar in bars[:4]:
        ema.update(bar)

    saved_state = ema.get_state()

    different_ema = EMA(
        EMAParameters(period=5, source="close")
    )

    with pytest.raises(InvalidStateError):
        different_ema.set_state(saved_state)
