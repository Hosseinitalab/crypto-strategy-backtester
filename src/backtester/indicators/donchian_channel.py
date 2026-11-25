
from collections import deque
from dataclasses import dataclass
from math import isfinite
from numbers import Real
from typing import Sequence

from backtester.core.exceptions import InvalidBarError, InvalidStateError
from backtester.data.models import Bar
from backtester.indicators.base import BaseIndicator
from backtester.indicators.models import DonchianOutput


@dataclass(frozen=True)
class DonchianParameters:
    period: int = 20

    def __post_init__(self):
        if (
            isinstance(self.period, bool)
            or not isinstance(self.period, int)
            or self.period <= 0
        ):
            raise ValueError(
                "period must be a positive integer"
            )


@dataclass(frozen=True)
class DonchianState:
    """Immutable snapshot of Donchian Channel state."""

    period: int
    highs: tuple[float, ...]
    lows: tuple[float, ...]
    samples_count: int = 0


@dataclass
class _DonchianRuntimeState:
    """Mutable internal state used during incremental calculations."""

    period: int
    highs: deque[float]
    lows: deque[float]
    samples_count: int = 0

    @classmethod
    def create(cls, period: int):
        return cls(
            period=period,
            highs=deque(),
            lows=deque(),
        )


class DonchianChannel(BaseIndicator[DonchianParameters, DonchianOutput]):

    def __init__(self, parameters: DonchianParameters):
        super().__init__(parameters)
        self.reset()

    def reset(self) -> None:
        self._state = _DonchianRuntimeState.create(
            period=self.parameters.period,
        )

    def update(self, bar: Bar) -> DonchianOutput | None:

        if not isinstance(bar, Bar):
            raise InvalidBarError("bar must be a Bar instance")

        state = self._state

        state.highs.append(float(bar.high))
        state.lows.append(float(bar.low))
        state.samples_count += 1

        if len(state.highs) > self.parameters.period:
            state.highs.popleft()
            state.lows.popleft()

        if len(state.highs) < self.parameters.period:
            return None

        upper = max(state.highs)
        lower = min(state.lows)
        middle = (upper + lower) / 2

        return DonchianOutput(
            middle=middle,
            upper=upper,
            lower=lower,
        )

    def get_state(self) -> DonchianState:

        state = self._state

        return DonchianState(
            period=state.period,
            highs=tuple(state.highs),
            lows=tuple(state.lows),
            samples_count=state.samples_count,
        )

    def validate_state(self, state: DonchianState) -> None:

        if not isinstance(state, DonchianState):
            raise InvalidStateError(
                "state must be a DonchianState instance"
            )

        if (
            isinstance(state.period, bool)
            or not isinstance(state.period, int)
            or state.period != self.parameters.period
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

        if (
            not isinstance(state.highs, tuple)
            or not isinstance(state.lows, tuple)
        ):
            raise InvalidStateError(
                "highs and lows must be tuples"
            )

        expected_length = min(
            state.samples_count,
            self.parameters.period,
        )

        if (
            len(state.highs) != expected_length
            or len(state.lows) != expected_length
        ):
            raise InvalidStateError("invalid rolling window length")

        for high, low in zip(state.highs, state.lows):

            if (
                isinstance(high, bool)
                or not isinstance(high, Real)
                or not isfinite(high)
            ):
                raise InvalidStateError("invalid high value")

            if (
                isinstance(low, bool)
                or not isinstance(low, Real)
                or not isfinite(low)
            ):
                raise InvalidStateError("invalid low value")

            if high < low:
                raise InvalidStateError(
                    "high cannot be lower than low"
                )

    def set_state(self, state: DonchianState) -> None:

        self.validate_state(state)

        self._state = _DonchianRuntimeState(
            period=state.period,
            highs=deque(state.highs),
            lows=deque(state.lows),
            samples_count=state.samples_count,
        )

    def calculate(
        self,
        bars: Sequence[Bar],
    ) -> list[DonchianOutput | None]:

        if not isinstance(bars, Sequence):
            raise TypeError("bars must be a Sequence")

        if any(not isinstance(bar, Bar) for bar in bars):
            raise InvalidBarError(
                "all elements must be Bar instances"
            )

        self.reset()

        return [self.update(bar) for bar in bars]
