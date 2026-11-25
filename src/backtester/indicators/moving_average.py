
from collections import deque
from dataclasses import dataclass
from math import isclose, isfinite
from numbers import Real
from typing import Sequence

from backtester.core.exceptions import InvalidBarError, InvalidStateError
from backtester.data.models import Bar
from backtester.indicators.base import BaseIndicator
from backtester.indicators.models import SingleValueOutput


@dataclass(frozen=True)
class SMAParameters:
    period: int
    source: str = "close"

    def __post_init__(self):
        if not isinstance(self.source, str):
            raise TypeError("source must be a string")

        if isinstance(self.period, bool) or not isinstance(self.period, int):
            raise TypeError("period must be an integer")

        if self.period <= 0:
            raise ValueError("period must be positive")

        if self.source not in ("open", "high", "low", "close"):
            raise ValueError(
                "source must be one of: open, high, low, close"
            )


@dataclass(frozen=True)
class SMAState:
    """Immutable snapshot of SMA state."""

    period: int
    source: str
    values: tuple
    rolling_sum: float = 0.0
    samples_count: int = 0


@dataclass
class _SMARuntimeState:
    """Mutable internal state used during incremental calculations."""

    period: int
    source: str
    values: deque
    rolling_sum: float = 0.0
    samples_count: int = 0

    @classmethod
    def create(cls, period: int, source: str):
        return cls(
            period=period,
            source=source,
            values=deque()
        )


class SMA(BaseIndicator[SMAParameters, SingleValueOutput]):

    def __init__(self, parameters: SMAParameters):
        super().__init__(parameters)
        self.reset()

    def reset(self) -> None:
        self._state = _SMARuntimeState.create(
            period=self.parameters.period,
            source=self.parameters.source
        )

    def update(self, bar: Bar) -> SingleValueOutput | None:

        if not isinstance(bar, Bar):
            raise InvalidBarError("bar must be a Bar instance")

        value = getattr(bar, self.parameters.source)

        self._state.values.append(value)
        self._state.rolling_sum += value
        self._state.samples_count += 1

        if len(self._state.values) > self.parameters.period:
            removed_value = self._state.values.popleft()
            self._state.rolling_sum -= removed_value

        if self._state.samples_count < self.parameters.period:
            return None

        result = self._state.rolling_sum / self.parameters.period

        return SingleValueOutput(value=result)

    def get_state(self) -> SMAState:
        return SMAState(
            period=self._state.period,
            source=self._state.source,
            values=tuple(self._state.values),
            rolling_sum=self._state.rolling_sum,
            samples_count=self._state.samples_count
        )

    def validate_state(self, state: SMAState) -> None:

        if not isinstance(state, SMAState):
            raise InvalidStateError("Invalid SMA state")

        if (
            state.period != self.parameters.period
            or state.source != self.parameters.source
        ):
            raise InvalidStateError(
                "SMA state parameters do not match indicator parameters"
            )

        if not isinstance(state.values, tuple):
            raise InvalidStateError("SMA state values must be a tuple")

        if (
            isinstance(state.samples_count, bool)
            or not isinstance(state.samples_count, int)
            or state.samples_count < 0
        ):
            raise InvalidStateError("Invalid samples_count")

        expected_length = min(
            state.samples_count,
            self.parameters.period
        )

        if len(state.values) != expected_length:
            raise InvalidStateError(
                "SMA state values length is inconsistent with samples_count"
            )

        for value in state.values:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise InvalidStateError("SMA state contains non-numeric values")

            if not isfinite(value):
                raise InvalidStateError("SMA state contains non-finite values")

        if (
            isinstance(state.rolling_sum, bool)
            or not isinstance(state.rolling_sum, Real)
            or not isfinite(state.rolling_sum)
        ):
            raise InvalidStateError("Invalid rolling_sum")

        expected_sum = sum(state.values)

        if not isclose(
            state.rolling_sum,
            expected_sum,
            rel_tol=1e-9,
            abs_tol=1e-9
        ):
            raise InvalidStateError(
                "SMA state rolling_sum is inconsistent with values"
            )

    def set_state(self, state: SMAState) -> None:

        self.validate_state(state)

        self._state = _SMARuntimeState(
            period=state.period,
            source=state.source,
            values=deque(state.values),
            rolling_sum=state.rolling_sum,
            samples_count=state.samples_count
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
