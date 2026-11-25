
from abc import ABC, abstractmethod
from typing import Generic, Sequence, TypeVar
from backtester.indicators.models import IndicatorOutput
from backtester.data.models import Bar


ParametersT = TypeVar("ParametersT")
OutputT = TypeVar("OutputT", bound=IndicatorOutput)


class BaseIndicator(ABC, Generic[ParametersT, OutputT]):

    def __init__(self, parameters: ParametersT):
        self._parameters = parameters

    @property
    def parameters(self) -> ParametersT:
        return self._parameters

    @abstractmethod
    def calculate(self, bars: Sequence[Bar]) -> list[OutputT | None]:
        """Calculate indicator outputs for historical bars."""
        raise NotImplementedError

    @abstractmethod
    def update(self, bar: Bar) -> OutputT | None:
        """Process a new bar and update internal state."""
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Reset indicator state."""
        raise NotImplementedError

    @abstractmethod
    def get_state(self):
        """Return an independent snapshot of the current state."""
        raise NotImplementedError

    @abstractmethod
    def validate_state(self, state) -> None:
        """Validate a state without modifying the current indicator."""
        raise NotImplementedError

    @abstractmethod
    def set_state(self, state) -> None:
        """Restore indicator state from a snapshot."""
        raise NotImplementedError
