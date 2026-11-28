
import pytest

from backtester.strategies.base import BaseStrategy
from backtester.core.signals import Signal
from backtester.data.models import Bar
from backtester.indicators.models import IndicatorOutput


class IncompleteStrategy(BaseStrategy):
    """Strategy with no abstract methods implemented."""


class TestValidStrategy(BaseStrategy):

    def on_bar(self, bar, indicators) -> Signal | None:
        return None

    def reset(self) -> None:
        pass


def test_base_strategy_cannot_be_instantiated():
    with pytest.raises(TypeError, match="abstract"):
        BaseStrategy()


def test_incomplete_strategy_cannot_be_instantiated():
    with pytest.raises(TypeError, match="abstract"):
        IncompleteStrategy()


def test_valid_strategy_can_be_instantiated():
    strategy = TestValidStrategy()

    assert isinstance(strategy, BaseStrategy)


def test_on_bar_returns_none_when_no_signal():
    strategy = TestValidStrategy()

    result = strategy.on_bar(bar=None, indicators={})

    assert result is None


def test_reset_can_be_called():
    strategy = TestValidStrategy()

    strategy.reset()


def test_strategy_name_returns_class_name():
    strategy = TestValidStrategy()

    assert strategy.name == "TestValidStrategy"


def test_strategy_parameters_are_empty_by_default():
    strategy = TestValidStrategy()

    assert strategy.parameters == {}


def test_strategy_parameters_are_immutable():
    strategy = TestValidStrategy()

    with pytest.raises(TypeError):
        strategy.parameters["period"] = 20


def test_strategy_parameters_return_mapping():
    from collections.abc import Mapping

    strategy = TestValidStrategy()

    assert isinstance(strategy.parameters, Mapping)
