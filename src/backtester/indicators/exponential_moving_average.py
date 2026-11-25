
from dataclasses import dataclass
from math import isclose, isfinite
from numbers import Real
from typing import Sequence

from backtester.core.exceptions import (
    InvalidBarError,
    InvalidStateError,
)
from backtester.data.models import Bar
from backtester.indicators.base import BaseIndicator
from backtester.indicators.models import SingleValueOutput


@dataclass(frozen=True)
class EMAParameters:
    period: int
    source: str = "close"

    def __post_init__(self):
        if isinstance(self.period, bool) or not isinstance(self.period, int):
            raise TypeError("period must be an integer")

        if self.period <= 0:
            raise ValueError("period must be positive")

        if not isinstance(self.source, str):
            raise TypeError("source must be a string")

        if self.source not in ("open", "high", "low", "close"):
            raise ValueError(
                "source must be one of: open, high, low, close"
            )


@dataclass(frozen=True)
class EMAState:
    """Immutable snapshot of EMA state."""

    period: int
    source: str
    samples_count: int = 0
    initial_sum: float = 0.0
    previous_ema: float | None = None


@dataclass
class _EMARuntimeState:
    """Mutable internal state used during incremental calculations."""

    period: int
    source: str
    samples_count: int = 0
    initial_sum: float = 0.0
    previous_ema: float | None = None

    @classmethod
    def create(cls, period: int, source: str):
        return cls(
            period=period,
            source=source
        )


class EMA(BaseIndicator[EMAParameters, SingleValueOutput]):

    def __init__(self, parameters: EMAParameters):
        super().__init__(parameters)
        self.reset()

    def reset(self) -> None:
        self._state = _EMARuntimeState.create(
            period=self.parameters.period,
            source=self.parameters.source
        )

    def update(self, bar: Bar) -> SingleValueOutput | None:

        if not isinstance(bar, Bar):
            raise InvalidBarError("bar must be a Bar instance")

        value = getattr(bar, self.parameters.source)

        return self.update_value(value)

    def update_value(self, value: Real) -> SingleValueOutput | None:

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("value must be a real number")

        if not isfinite(value):
            raise ValueError("value must be finite")

        value = float(value)

        self._state.samples_count += 1

        if self._state.samples_count <= self.parameters.period:

            self._state.initial_sum += value

            if self._state.samples_count < self.parameters.period:
                return None

            initial_ema = (
                self._state.initial_sum / self.parameters.period
            )

            self._state.previous_ema = initial_ema

            return SingleValueOutput(value=initial_ema)

        alpha = 2 / (self.parameters.period + 1)

        current_ema = (
            alpha * value
            + (1 - alpha) * self._state.previous_ema
        )

        self._state.previous_ema = current_ema

        return SingleValueOutput(value=current_ema)

    def get_state(self) -> EMAState:
        return EMAState(
            period=self._state.period,
            source=self._state.source,
            samples_count=self._state.samples_count,
            initial_sum=self._state.initial_sum,
            previous_ema=self._state.previous_ema
        )

    def validate_state(self, state: EMAState) -> None:

        if not isinstance(state, EMAState):
            raise InvalidStateError("Invalid EMA state")

        if (
            isinstance(state.period, bool)
            or not isinstance(state.period, int)
            or state.period != self.parameters.period
            or state.source != self.parameters.source
        ):
            raise InvalidStateError(
                "State parameters do not match indicator parameters"
            )

        if (
            isinstance(state.samples_count, bool)
            or not isinstance(state.samples_count, int)
            or state.samples_count < 0
        ):
            raise InvalidStateError("Invalid samples_count")

        if (
            isinstance(state.initial_sum, bool)
            or not isinstance(state.initial_sum, Real)
            or not isfinite(state.initial_sum)
        ):
            raise InvalidStateError("Invalid initial_sum")

        if state.samples_count == 0 and state.initial_sum != 0:
            raise InvalidStateError(
                "Invalid initial_sum for empty state"
            )

        if state.samples_count < self.parameters.period:

            if state.previous_ema is not None:
                raise InvalidStateError("EMA cannot be initialized yet")

        else:

            if (
                isinstance(state.previous_ema, bool)
                or not isinstance(state.previous_ema, Real)
                or not isfinite(state.previous_ema)
            ):
                raise InvalidStateError("Invalid previous_ema")

            if state.samples_count == self.parameters.period:

                expected_ema = (
                    state.initial_sum / self.parameters.period
                )

                if not isclose(
                    state.previous_ema,
                    expected_ema,
                    rel_tol=1e-9,
                    abs_tol=1e-12
                ):
                    raise InvalidStateError("Inconsistent EMA state")

    def set_state(self, state: EMAState) -> None:

        self.validate_state(state)

        self._state = _EMARuntimeState(
            period=state.period,
            source=state.source,
            samples_count=state.samples_count,
            initial_sum=state.initial_sum,
            previous_ema=state.previous_ema
        )

    def calculate(
        self,
        bars: Sequence[Bar]
    ) -> list[SingleValueOutput | None]:

        if not isinstance(bars, Sequence):
            raise TypeError("bars must be a Sequence")

        if any(not isinstance(bar, Bar) for bar in bars):
            raise InvalidBarError("All elements must be Bar instances")

        self.reset()

        return [self.update(bar) for bar in bars]
