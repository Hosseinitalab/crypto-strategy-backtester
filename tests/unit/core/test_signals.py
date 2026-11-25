
import pytest
from dataclasses import FrozenInstanceError
from datetime import datetime, timezone

from backtester.core.signals import Signal, SignalType, PositionSide


def create_valid_signal(**kwargs):
    defaults = {
        "signal_type": SignalType.ENTRY,
        "side": PositionSide.LONG,
        "timestamp": datetime.now(timezone.utc),
        "price": 50000.0,
        "stop_loss": 48000.0,
        "take_profit": 55000.0,
    }
    defaults.update(kwargs)
    return Signal(**defaults)


def test_signal_creation():
    signal = create_valid_signal()

    assert signal.signal_type is SignalType.ENTRY
    assert signal.side is PositionSide.LONG
    assert signal.price == 50000.0
    assert signal.stop_loss == 48000.0
    assert signal.take_profit == 55000.0


def test_signal_is_immutable():
    signal = create_valid_signal()

    with pytest.raises(FrozenInstanceError):
        signal.price = 60000.0


def test_signal_rejects_naive_timestamp():
    with pytest.raises(ValueError, match="timezone-aware"):
        create_valid_signal(timestamp=datetime.now())


@pytest.mark.parametrize("field_name", ["price", "stop_loss", "take_profit"])
def test_signal_rejects_non_positive_values(field_name):
    with pytest.raises(ValueError, match="greater than zero"):
        create_valid_signal(**{field_name: -100.0})


@pytest.mark.parametrize("field_name", ["price", "stop_loss", "take_profit"])
def test_signal_rejects_non_numeric_values(field_name):
    with pytest.raises(TypeError, match="real number"):
        create_valid_signal(**{field_name: "50000"})


@pytest.mark.parametrize("field_name", ["price", "stop_loss", "take_profit"])
def test_signal_rejects_non_finite_values(field_name):
    with pytest.raises(ValueError, match="must be finite"):
        create_valid_signal(**{field_name: float("nan")})


def test_signal_rejects_invalid_signal_type():
    with pytest.raises(TypeError, match="signal_type must be a SignalType"):
        create_valid_signal(signal_type="entry")


def test_signal_rejects_invalid_side():
    with pytest.raises(TypeError, match="side must be a PositionSide"):
        create_valid_signal(side="long")
