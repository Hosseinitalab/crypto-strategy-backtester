
from collections import deque
from dataclasses import dataclass
from math import fsum, isclose, isfinite, sqrt
from numbers import Real
from typing import Sequence

from backtester.core.exceptions import InvalidBarError, InvalidStateError
from backtester.data.models import Bar
from backtester.indicators.base import BaseIndicator
from backtester.indicators.models import BollingerBandsOutput


@dataclass(frozen=True)
class BollingerParameters:
    period: int = 20
    std_dev: float = 2.0
    source: str = "close"

    def __post_init__(self):

        if (
            isinstance(self.period, bool)
            or not isinstance(self.period, int)
            or self.period <= 0
        ):
            raise ValueError("period must be a positive integer")

        if (
            isinstance(self.std_dev, bool)
            or not isinstance(self.std_dev, (int, float))
            or not isfinite(self.std_dev)
            or self.std_dev <= 0
        ):
            raise ValueError("std_dev must be a positive finite number")

        if not isinstance(self.source, str):
            raise TypeError("source must be a string")

        if self.source not in ("open", "high", "low", "close"):
            raise ValueError(
                "source must be one of: open, high, low, close"
            )


@dataclass(frozen=True)
class BollingerState:
    """Immutable snapshot of Bollinger Bands state."""

    period: int
    std_dev: float
    source: str
    values: tuple[float, ...]
    rolling_mean: float = 0.0
    rolling_m2: float = 0.0
    samples_count: int = 0


@dataclass
class _BollingerRuntimeState:
    """Mutable internal state used during incremental calculations."""

    period: int
    std_dev: float
    source: str
    values: deque[float]
    rolling_mean: float = 0.0
    rolling_m2: float = 0.0
    samples_count: int = 0

    @classmethod
    def create(
        cls,
        period: int,
        std_dev: float,
        source: str,
    ):
        return cls(
            period=period,
            std_dev=std_dev,
            source=source,
            values=deque(),
        )


class BollingerBands(BaseIndicator[BollingerParameters, BollingerBandsOutput]):

    def __init__(self, parameters: BollingerParameters):
        super().__init__(parameters)
        self.reset()

    def reset(self) -> None:

        self._state = _BollingerRuntimeState.create(
            period=self.parameters.period,
            std_dev=self.parameters.std_dev,
            source=self.parameters.source,
        )

    def update(self, bar: Bar) -> BollingerBandsOutput | None:

        if not isinstance(bar, Bar):
            raise InvalidBarError("bar must be a Bar instance")

        state = self._state
        value = float(getattr(bar, self.parameters.source))

        # Add the new value using Welford's algorithm.
        old_count = len(state.values)
        new_count = old_count + 1

        delta = value - state.rolling_mean
        new_mean = state.rolling_mean + delta / new_count

        state.rolling_m2 += delta * (value - new_mean)
        state.rolling_mean = new_mean

        state.values.append(value)
        state.samples_count += 1

        # Remove the oldest value when the window is full.
        if len(state.values) > self.parameters.period:

            old_value = state.values.popleft()
            remaining_count = len(state.values)

            if remaining_count == 0:
                state.rolling_mean = 0.0
                state.rolling_m2 = 0.0

            else:
                new_mean = (
                    state.rolling_mean * (remaining_count + 1)
                    - old_value
                ) / remaining_count

                state.rolling_m2 -= (
                    (old_value - state.rolling_mean)
                    * (old_value - new_mean)
                )

                state.rolling_mean = new_mean

        if len(state.values) < self.parameters.period:
            return None

        variance = max(
            state.rolling_m2 / self.parameters.period,
            0.0,
        )

        standard_deviation = sqrt(variance)
        deviation = self.parameters.std_dev * standard_deviation

        return BollingerBandsOutput(
            middle=state.rolling_mean,
            upper=state.rolling_mean + deviation,
            lower=state.rolling_mean - deviation,
        )

    def get_state(self) -> BollingerState:

        state = self._state

        return BollingerState(
            period=state.period,
            std_dev=state.std_dev,
            source=state.source,
            values=tuple(state.values),
            rolling_mean=state.rolling_mean,
            rolling_m2=state.rolling_m2,
            samples_count=state.samples_count,
        )

    def validate_state(self, state: BollingerState) -> None:

        if not isinstance(state, BollingerState):
            raise InvalidStateError(
                "state must be a BollingerState instance"
            )

        if (
            isinstance(state.period, bool)
            or not isinstance(state.period, int)
            or state.period != self.parameters.period
            or isinstance(state.std_dev, bool)
            or not isinstance(state.std_dev, Real)
            or not isfinite(state.std_dev)
            or state.std_dev != self.parameters.std_dev
            or state.source != self.parameters.source
        ):
            raise InvalidStateError(
                "state parameters do not match indicator parameters"
            )

        if (
            isinstance(state.samples_count, bool)
            or not isinstance(state.samples_count, int)
            or state.samples_count < 0
        ):
            raise InvalidStateError("invalid samples_count")

        if not isinstance(state.values, tuple):
            raise InvalidStateError("values must be a tuple")

        expected_length = min(
            state.samples_count,
            self.parameters.period,
        )

        if len(state.values) != expected_length:
            raise InvalidStateError("invalid rolling window length")

        for value in state.values:
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
            ):
                raise InvalidStateError(
                    "invalid value in rolling window"
                )

        if (
            isinstance(state.rolling_mean, bool)
            or not isinstance(state.rolling_mean, Real)
            or not isfinite(state.rolling_mean)
        ):
            raise InvalidStateError("invalid rolling_mean")

        if (
            isinstance(state.rolling_m2, bool)
            or not isinstance(state.rolling_m2, Real)
            or not isfinite(state.rolling_m2)
            or state.rolling_m2 < -1e-9
        ):
            raise InvalidStateError("invalid rolling_m2")

        if state.values:
            expected_mean = fsum(state.values) / len(state.values)

            expected_m2 = fsum(
                (value - expected_mean) ** 2
                for value in state.values
            )
        else:
            expected_mean = 0.0
            expected_m2 = 0.0

        if not isclose(
            state.rolling_mean,
            expected_mean,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise InvalidStateError("rolling_mean is inconsistent")

        if not isclose(
            state.rolling_m2,
            expected_m2,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise InvalidStateError("rolling_m2 is inconsistent")

    def set_state(self, state: BollingerState) -> None:

        self.validate_state(state)

        self._state = _BollingerRuntimeState(
            period=state.period,
            std_dev=state.std_dev,
            source=state.source,
            values=deque(state.values),
            rolling_mean=float(state.rolling_mean),
            rolling_m2=float(state.rolling_m2),
            samples_count=state.samples_count,
        )

    def calculate(
        self,
        bars: Sequence[Bar],
    ) -> list[BollingerBandsOutput | None]:

        if not isinstance(bars, Sequence):
            raise TypeError("bars must be a Sequence")

        if any(not isinstance(bar, Bar) for bar in bars):
            raise InvalidBarError(
                "all elements must be Bar instances"
            )

        self.reset()

        return [self.update(bar) for bar in bars]
