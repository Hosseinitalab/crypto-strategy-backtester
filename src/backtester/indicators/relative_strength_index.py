
from dataclasses import dataclass
from math import isfinite, isclose
from numbers import Real
from typing import Sequence

from backtester.core.exceptions import InvalidBarError, InvalidStateError
from backtester.data.models import Bar
from backtester.indicators.base import BaseIndicator
from backtester.indicators.models import SingleValueOutput


@dataclass(frozen=True)
class RSIParameters:
    period: int = 14
    source: str = "close"

    def __post_init__(self):
        if (
            isinstance(self.period, bool)
            or not isinstance(self.period, int)
            or self.period <= 0
        ):
            raise ValueError("period must be a positive integer")

        if not isinstance(self.source, str):
            raise TypeError("source must be a string")

        if self.source not in ("open", "high", "low", "close"):
            raise ValueError(
                "source must be one of: open, high, low, close"
            )


@dataclass(frozen=True)
class RSIState:
    """Immutable snapshot of RSI state."""

    period: int
    source: str
    samples_count: int = 0
    previous_value: float | None = None
    changes_count: int = 0
    initial_gain_sum: float = 0.0
    initial_loss_sum: float = 0.0
    average_gain: float | None = None
    average_loss: float | None = None


@dataclass
class _RSIRuntimeState:
    """Mutable internal state used during incremental calculations."""

    period: int
    source: str
    samples_count: int = 0
    previous_value: float | None = None
    changes_count: int = 0
    initial_gain_sum: float = 0.0
    initial_loss_sum: float = 0.0
    average_gain: float | None = None
    average_loss: float | None = None

    @classmethod
    def create(cls, period: int, source: str):
        return cls(
            period=period,
            source=source,
        )


class RSI(BaseIndicator[RSIParameters, SingleValueOutput]):

    def __init__(self, parameters: RSIParameters):
        super().__init__(parameters)
        self.reset()

    def reset(self) -> None:
        self._state = _RSIRuntimeState.create(
            period=self.parameters.period,
            source=self.parameters.source,
        )

    def update(self, bar: Bar) -> SingleValueOutput | None:

        if not isinstance(bar, Bar):
            raise InvalidBarError("bar must be a Bar instance")

        state = self._state
        current_value = getattr(bar, self.parameters.source)

        state.samples_count += 1

        # The first bar only establishes the previous price.
        if state.previous_value is None:
            state.previous_value = current_value
            return None

        change = current_value - state.previous_value

        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        state.previous_value = current_value
        state.changes_count += 1

        # Initial SMA-based averages.
        if state.changes_count <= self.parameters.period:

            state.initial_gain_sum += gain
            state.initial_loss_sum += loss

            if state.changes_count < self.parameters.period:
                return None

            state.average_gain = (
                state.initial_gain_sum / self.parameters.period
            )
            state.average_loss = (
                state.initial_loss_sum / self.parameters.period
            )

        # Wilder's smoothing.
        else:

            state.average_gain = (
                state.average_gain * (self.parameters.period - 1) + gain
            ) / self.parameters.period

            state.average_loss = (
                state.average_loss * (self.parameters.period - 1) + loss
            ) / self.parameters.period

        # Calculate RSI.
        if state.average_gain == 0 and state.average_loss == 0:
            rsi_value = 50.0

        elif state.average_loss == 0:
            rsi_value = 100.0

        elif state.average_gain == 0:
            rsi_value = 0.0

        else:
            relative_strength = (
                state.average_gain / state.average_loss
            )

            rsi_value = 100.0 - (
                100.0 / (1.0 + relative_strength)
            )

        return SingleValueOutput(value=rsi_value)

    def get_state(self) -> RSIState:
        state = self._state

        return RSIState(
            period=state.period,
            source=state.source,
            samples_count=state.samples_count,
            previous_value=state.previous_value,
            changes_count=state.changes_count,
            initial_gain_sum=state.initial_gain_sum,
            initial_loss_sum=state.initial_loss_sum,
            average_gain=state.average_gain,
            average_loss=state.average_loss,
        )

    def validate_state(self, state: RSIState) -> None:

        if not isinstance(state, RSIState):
            raise InvalidStateError("state must be an RSIState instance")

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

        expected_changes = max(state.samples_count - 1, 0)

        if (
            isinstance(state.changes_count, bool)
            or not isinstance(state.changes_count, int)
            or state.changes_count != expected_changes
        ):
            raise InvalidStateError("Invalid changes_count")

        if state.previous_value is None:

            if state.samples_count != 0:
                raise InvalidStateError("Invalid previous_value")

        elif (
            isinstance(state.previous_value, bool)
            or not isinstance(state.previous_value, Real)
            or not isfinite(state.previous_value)
            or state.samples_count == 0
        ):
            raise InvalidStateError("Invalid previous_value")

        for name, value in (
            ("initial_gain_sum", state.initial_gain_sum),
            ("initial_loss_sum", state.initial_loss_sum),
        ):

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value < 0
            ):
                raise InvalidStateError(f"Invalid {name}")

        if state.changes_count < self.parameters.period:

            if (
                state.average_gain is not None
                or state.average_loss is not None
            ):
                raise InvalidStateError(
                    "Averages must be None during warm-up"
                )

        else:

            for name, value in (
                ("average_gain", state.average_gain),
                ("average_loss", state.average_loss),
            ):

                if (
                    isinstance(value, bool)
                    or not isinstance(value, Real)
                    or not isfinite(value)
                    or value < 0
                ):
                    raise InvalidStateError(f"Invalid {name}")

            if state.changes_count == self.parameters.period:

                expected_gain = (
                    state.initial_gain_sum / self.parameters.period
                )

                expected_loss = (
                    state.initial_loss_sum / self.parameters.period
                )

                if not isclose(
                    state.average_gain,
                    expected_gain,
                    rel_tol=1e-9,
                    abs_tol=1e-12
                ):
                    raise InvalidStateError("Inconsistent average_gain")

                if not isclose(
                    state.average_loss,
                    expected_loss,
                    rel_tol=1e-9,
                    abs_tol=1e-12
                ):
                    raise InvalidStateError("Inconsistent average_loss")

    def set_state(self, state: RSIState) -> None:

        self.validate_state(state)

        self._state = _RSIRuntimeState(
            period=state.period,
            source=state.source,
            samples_count=state.samples_count,
            previous_value=state.previous_value,
            changes_count=state.changes_count,
            initial_gain_sum=state.initial_gain_sum,
            initial_loss_sum=state.initial_loss_sum,
            average_gain=state.average_gain,
            average_loss=state.average_loss,
        )

    def calculate(
        self,
        bars: Sequence[Bar],
    ) -> list[SingleValueOutput | None]:

        if not isinstance(bars, Sequence):
            raise InvalidBarError("bars must be a sequence")

        if any(not isinstance(bar, Bar) for bar in bars):
            raise InvalidBarError("All elements must be Bar instances")

        self.reset()

        return [self.update(bar) for bar in bars]
