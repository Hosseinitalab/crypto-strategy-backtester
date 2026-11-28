
from dataclasses import dataclass
from math import isfinite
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
class ATRParameters:
    period: int = 14

    def __post_init__(self):
        if isinstance(self.period, bool) or not isinstance(self.period, int):
            raise TypeError("period must be an integer")

        if self.period <= 0:
            raise ValueError("period must be positive")


@dataclass(frozen=True)
class ATRState:
    """Immutable snapshot of ATR state."""

    period: int
    samples_count: int = 0
    initial_sum: float = 0.0
    previous_atr: float | None = None
    previous_close: float | None = None


@dataclass
class _ATRRuntimeState:
    """Mutable internal state used during incremental calculations."""

    period: int
    samples_count: int = 0
    initial_sum: float = 0.0
    previous_atr: float | None = None
    previous_close: float | None = None

    @classmethod
    def create(cls, period: int):
        return cls(period=period)


class ATR(BaseIndicator[ATRParameters, SingleValueOutput]):

    def __init__(self, parameters: ATRParameters = ATRParameters()):
        if not isinstance(parameters, ATRParameters):
            raise TypeError("parameters must be an ATRParameters instance")

        super().__init__(parameters)
        self.reset()

    def reset(self) -> None:
        self._runtime_state = _ATRRuntimeState.create(
            period=self.parameters.period
        )

    def calculate(self, bars: Sequence[Bar]) -> list[SingleValueOutput | None]:
        if not isinstance(bars, Sequence):
            raise TypeError("bars must be a sequence")

        for bar in bars:
            if not isinstance(bar, Bar):
                raise InvalidBarError("all items must be Bar instances")

        self.reset()
        return [self.update(bar) for bar in bars]

    def update(self, bar: Bar) -> SingleValueOutput | None:
        if not isinstance(bar, Bar):
            raise InvalidBarError("bar must be a Bar instance")

        state = self._runtime_state

        true_range = self._calculate_true_range(bar)

        samples_count = state.samples_count + 1
        initial_sum = state.initial_sum
        previous_atr = state.previous_atr
        previous_close = float(bar.close)

        if previous_atr is None:
            initial_sum += true_range

            if samples_count < state.period:
                output = None
            else:
                atr_value = initial_sum / state.period

                if not isfinite(atr_value):
                    raise ValueError("calculated ATR must be finite")

                previous_atr = atr_value
                initial_sum = 0.0
                output = SingleValueOutput(value=atr_value)
        else:
            atr_value = (
                (state.period - 1) * previous_atr + true_range
            ) / state.period

            if not isfinite(atr_value):
                raise ValueError("calculated ATR must be finite")

            previous_atr = atr_value
            output = SingleValueOutput(value=atr_value)

        # Commit the new state only after successful calculations.
        state.samples_count = samples_count
        state.initial_sum = initial_sum
        state.previous_atr = previous_atr
        state.previous_close = previous_close

        return output

    def get_state(self) -> ATRState:
        state = self._runtime_state

        return ATRState(
            period=state.period,
            samples_count=state.samples_count,
            initial_sum=state.initial_sum,
            previous_atr=state.previous_atr,
            previous_close=state.previous_close,
        )

    def validate_state(self, state: ATRState) -> None:
        if not isinstance(state, ATRState):
            raise InvalidStateError("state must be an ATRState instance")

        if state.period != self.parameters.period:
            raise InvalidStateError(
                "state parameters do not match indicator parameters"
            )

        if (
            isinstance(state.samples_count, bool)
            or not isinstance(state.samples_count, int)
            or state.samples_count < 0
        ):
            raise InvalidStateError("invalid samples_count")

        if state.samples_count == 0:
            if (
                state.initial_sum != 0.0
                or state.previous_atr is not None
                or state.previous_close is not None
            ):
                raise InvalidStateError("invalid empty state")
            return

        if (
            isinstance(state.initial_sum, bool)
            or not isinstance(state.initial_sum, Real)
            or not isfinite(state.initial_sum)
            or state.initial_sum < 0
        ):
            raise InvalidStateError("invalid initial_sum")

        if (
            isinstance(state.previous_close, bool)
            or not isinstance(state.previous_close, Real)
            or not isfinite(state.previous_close)
        ):
            raise InvalidStateError("invalid previous_close")

        if state.samples_count < state.period:
            if (
                state.previous_atr is not None
                or state.initial_sum < 0
            ):
                raise InvalidStateError("invalid initialization state")
        else:
            if (
                state.previous_atr is None
                or isinstance(state.previous_atr, bool)
                or not isinstance(state.previous_atr, Real)
                or not isfinite(state.previous_atr)
                or state.previous_atr < 0
            ):
                raise InvalidStateError("invalid previous_atr")

            if state.initial_sum != 0.0:
                raise InvalidStateError(
                    "initial_sum must be zero after ATR initialization"
                )

    def set_state(self, state: ATRState) -> None:
        self.validate_state(state)

        self._runtime_state = _ATRRuntimeState(
            period=state.period,
            samples_count=state.samples_count,
            initial_sum=state.initial_sum,
            previous_atr=state.previous_atr,
            previous_close=state.previous_close,
        )

    def _calculate_true_range(self, bar: Bar) -> float:
        high = bar.high
        low = bar.low
        previous_close = self._runtime_state.previous_close

        if previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - previous_close),
                abs(low - previous_close),
            )

        if not isfinite(true_range):
            raise ValueError("calculated True Range must be finite")

        return float(true_range)
