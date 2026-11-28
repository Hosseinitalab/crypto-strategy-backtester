import pytest
from datetime import datetime, timezone
from backtester.data.models import Bar
from backtester.indicators.engine import IndicatorEngine
from backtester.indicators.moving_average import SMA, SMAParameters
from backtester.indicators.engine import IndicatorEngineState, FrozenMapping


def create_sma(period=3):
    return SMA(SMAParameters(period=period))


def create_bar(timestamp):
    return Bar(
        timestamp=datetime.fromtimestamp(timestamp, tz=timezone.utc),
        open=100.0,
        high=105.0,
        low=95.0,
        close=102.0,
        volume=10.0,
    )


def test_register_indicator():
    engine = IndicatorEngine()
    sma = create_sma()

    engine.register("sma_3", sma)

    assert engine._indicators["sma_3"] is sma
    assert engine.get("sma_3") is None


def test_register_rejects_duplicate_name():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())

    with pytest.raises(ValueError):
        engine.register("sma_3", create_sma())


def test_register_rejects_invalid_name():
    engine = IndicatorEngine()

    with pytest.raises(ValueError):
        engine.register("", create_sma())


def test_register_rejects_invalid_indicator():
    engine = IndicatorEngine()

    with pytest.raises(TypeError):
        engine.register("invalid", object())


def test_register_rejects_same_instance_twice():
    engine = IndicatorEngine()
    sma = create_sma()

    engine.register("sma_3", sma)

    with pytest.raises(ValueError):
        engine.register("another_sma", sma)


def test_unregister_indicator():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())
    engine.unregister("sma_3")

    assert "sma_3" not in engine._indicators
    assert "sma_3" not in engine.get_all()


def test_unregister_unknown_indicator():
    engine = IndicatorEngine()

    with pytest.raises(KeyError):
        engine.unregister("unknown")


def test_configurations_returns_registered_indicator_parameters():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma(period=3))
    engine.register("sma_5", create_sma(period=5))

    configurations = engine.configurations

    assert configurations["sma_3"] == SMAParameters(period=3)
    assert configurations["sma_5"] == SMAParameters(period=5)


def test_configurations_returns_empty_mapping_when_no_indicators_registered():
    engine = IndicatorEngine()

    assert len(engine.configurations) == 0


def test_configurations_returns_frozen_mapping():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())

    configurations = engine.configurations

    assert isinstance(configurations, FrozenMapping)

    with pytest.raises(TypeError):
        configurations["sma_5"] = SMAParameters(period=5)


def test_configurations_snapshot_is_independent_of_registration_changes():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma(period=3))

    configurations = engine.configurations

    engine.register("sma_5", create_sma(period=5))

    assert len(configurations) == 1
    assert "sma_3" in configurations
    assert "sma_5" not in configurations


def test_configurations_snapshot_is_independent_of_unregistration():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma(period=3))

    configurations = engine.configurations

    engine.unregister("sma_3")

    assert "sma_3" in configurations
    assert configurations["sma_3"] == SMAParameters(period=3)


def test_registration_is_locked_after_processing():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())
    engine.update(create_bar(1000), group_id="BTCUSDT_1h")

    with pytest.raises(RuntimeError):
        engine.register("sma_5", create_sma())

    with pytest.raises(RuntimeError):
        engine.unregister("sma_3")



def test_update_all_indicators():
    engine = IndicatorEngine()

    sma_3 = create_sma(period=3)
    sma_5 = create_sma(period=5)

    engine.register("sma_3", sma_3)
    engine.register("sma_5", sma_5)

    for timestamp in range(3):
        outputs = engine.update(create_bar(1000 + timestamp), group_id="BTCUSDT_1h")

    assert outputs["sma_3"].value == pytest.approx(102.0)
    assert outputs["sma_5"] is None



def test_get_returns_latest_output():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())

    for timestamp in range(3):
        engine.update(create_bar(1000 + timestamp), group_id="BTCUSDT_1h")

    assert engine.get("sma_3").value == pytest.approx(102.0)



def test_get_all_returns_independent_dictionary():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())

    outputs = engine.get_all()
    outputs["fake"] = None

    assert "fake" not in engine.get_all()



def test_get_unknown_indicator():
    engine = IndicatorEngine()

    with pytest.raises(KeyError):
        engine.get("unknown")



def test_update_rejects_invalid_bar():
    engine = IndicatorEngine()

    with pytest.raises(TypeError):
        engine.update(object(), group_id="BTCUSDT_1h")



def test_update_rejects_duplicate_timestamp():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())

    engine.update(create_bar(1000), group_id="BTCUSDT_1h")

    with pytest.raises(Exception):
        engine.update(create_bar(1000), group_id="BTCUSDT_1h")



def test_update_rejects_older_timestamp():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())

    engine.update(create_bar(1001), group_id="BTCUSDT_1h")

    with pytest.raises(Exception):
        engine.update(create_bar(1000), group_id="BTCUSDT_1h")



def test_update_rolls_back_all_indicators_on_failure(monkeypatch):
    engine = IndicatorEngine()

    sma_3 = create_sma()
    sma_5 = create_sma(period=5)

    engine.register("sma_3", sma_3)
    engine.register("sma_5", sma_5)

    engine.update(create_bar(1000), group_id="BTCUSDT_1h")

    first_state_before = sma_3.get_state()
    second_state_before = sma_5.get_state()
    outputs_before = engine.get_all()
    timestamp_before = engine.get_state().last_timestamp

    original_update = sma_5.update

    def failing_update(bar):
        original_update(bar)
        raise RuntimeError("Simulated indicator failure")

    monkeypatch.setattr(sma_5, "update", failing_update)

    with pytest.raises(RuntimeError, match="Simulated indicator failure"):
        engine.update(create_bar(1001), group_id="BTCUSDT_1h")

    assert sma_3.get_state() == first_state_before
    assert sma_5.get_state() == second_state_before
    assert engine.get_all() == outputs_before
    assert engine.get_state().last_timestamp == timestamp_before



def test_reset_clears_indicator_states_and_outputs():
    engine = IndicatorEngine()

    sma_3 = create_sma()
    engine.register("sma_3", sma_3)

    for timestamp in range(3):
        engine.update(create_bar(1000 + timestamp), group_id="BTCUSDT_1h")

    assert engine.get("sma_3") is not None

    engine.reset()

    assert engine.get("sma_3") is None
    assert engine.get_state().last_timestamp is None
    assert sma_3.get_state().samples_count == 0



def test_reset_allows_registration_again():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())
    engine.update(create_bar(1000), group_id="BTCUSDT_1h")

    engine.reset()

    engine.register("sma_5", create_sma(period=5))

    assert engine.get("sma_5") is None



def test_reset_allows_processing_older_timestamp():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())
    engine.update(create_bar(2000), group_id="BTCUSDT_1h")

    engine.reset()

    outputs = engine.update(create_bar(1000), group_id="BTCUSDT_1h")

    assert outputs["sma_3"] is None
    assert engine.get_state().last_timestamp == create_bar(1000).timestamp



def test_get_state_creates_snapshot():
    engine = IndicatorEngine()

    engine.register("sma_3", create_sma())

    engine.update(create_bar(1000), group_id="BTCUSDT_1h")

    state = engine.get_state()

    assert isinstance(state, IndicatorEngineState)
    assert "sma_3" in state.indicator_states
    assert "sma_3" in state.outputs
    assert state.last_timestamp == create_bar(1000).timestamp



def test_set_state_restores_previous_state():
    engine = IndicatorEngine()

    sma = create_sma()
    engine.register("sma_3", sma)

    for timestamp in range(3):
        engine.update(create_bar(1000 + timestamp), group_id="BTCUSDT_1h")

    saved_state = engine.get_state()

    engine.update(create_bar(1003), group_id="BTCUSDT_1h")

    engine.set_state(saved_state)

    assert engine.get_state().last_timestamp == saved_state.last_timestamp
    assert engine.get("sma_3") == saved_state.outputs["sma_3"]
    assert sma.get_state() == saved_state.indicator_states["sma_3"]
    assert engine.get_state().group_id == saved_state.group_id  



def test_set_state_rejects_different_registered_indicators():
    engine = IndicatorEngine()
    engine.register("sma_3", create_sma())

    another_engine = IndicatorEngine()
    another_engine.register("sma_5", create_sma(period=5))

    saved_state = another_engine.get_state()

    with pytest.raises(ValueError):
        engine.set_state(saved_state)



def test_set_state_rejects_invalid_state_type():
    engine = IndicatorEngine()

    with pytest.raises(TypeError):
        engine.set_state({})



def test_set_state_is_atomic_on_failure():
    engine = IndicatorEngine()

    sma_3 = create_sma()
    sma_5 = create_sma(period=5)

    engine.register("sma_3", sma_3)
    engine.register("sma_5", sma_5)

    engine.update(create_bar(1000), group_id="BTCUSDT_1h")

    previous_state = engine.get_state()

    invalid_state = engine.get_state()

    invalid_state = IndicatorEngineState(
        indicator_states=FrozenMapping(
            (
                ("sma_3", invalid_state.indicator_states["sma_3"]),
                ("sma_5", object()),
            )
        ),
        outputs=invalid_state.outputs,
        last_timestamp=invalid_state.last_timestamp,
    )

    with pytest.raises(Exception):
        engine.set_state(invalid_state)

    assert engine.get_state().last_timestamp == previous_state.last_timestamp
    assert engine.get_all() == previous_state.outputs
    assert sma_3.get_state() == previous_state.indicator_states["sma_3"]
    assert sma_5.get_state() == previous_state.indicator_states["sma_5"]



def test_group_transition_resets_all_indicators():
    engine = IndicatorEngine()
    sma = create_sma(period=3)

    engine.register("sma", sma)

    # Process three bars in the first group.
    for timestamp in range(3):
        engine.update(
            create_bar(100 + timestamp),
            group_id="BTCUSDT_1h"
        )

    assert engine.get("sma").value == 102.0

    # Start a new group.
    outputs = engine.update(
        create_bar(200),
        group_id="ETHUSDT_1h"
    )

    # SMA must start its warm-up period again.
    assert outputs["sma"] is None



def test_new_group_accepts_earlier_timestamp():
    engine = IndicatorEngine()
    sma = create_sma(period=3)

    engine.register("sma", sma)

    engine.update(
        create_bar(200),
        group_id="BTCUSDT_1h"
    )

    # Earlier timestamp is valid because this is a new group.
    outputs = engine.update(
        create_bar(100),
        group_id="ETHUSDT_1h"
    )

    assert outputs["sma"] is None



def test_group_transition_rolls_back_on_failure(monkeypatch):
    engine = IndicatorEngine()

    sma_3 = create_sma(period=3)
    sma_5 = create_sma(period=5)

    engine.register("sma_3", sma_3)
    engine.register("sma_5", sma_5)

    # Process a bar in the first group.
    engine.update(
        create_bar(1000),
        group_id="BTCUSDT_1h"
    )

    previous_state = engine.get_state()

    original_update = sma_5.update

    def failing_update(bar):
        original_update(bar)
        raise RuntimeError("Simulated indicator failure")

    monkeypatch.setattr(sma_5, "update", failing_update)

    # Transition to a new group and simulate a failure.
    with pytest.raises(RuntimeError, match="Simulated indicator failure"):
        engine.update(
            create_bar(2000),
            group_id="ETHUSDT_1h"
        )

    # The complete previous state must be restored.
    current_state = engine.get_state()

    assert current_state.group_id == previous_state.group_id
    assert current_state.last_timestamp == previous_state.last_timestamp
    assert current_state.outputs == previous_state.outputs
    assert current_state.indicator_states == previous_state.indicator_states

