
from dataclasses import dataclass
from typing import Sequence

from backtester.core.exceptions import (
    InvalidBarError,
    InvalidStateError,
)
from backtester.data.models import Bar
from backtester.indicators.base import BaseIndicator
from backtester.indicators.models import MACDOutput
from backtester.indicators.exponential_moving_average import (
    EMA,
    EMAParameters,
    EMAState,
)


@dataclass(frozen=True)
class MACDParameters:
    fast_period: int = 12
    slow_period: int = 26
    signal_period: int = 9
    source: str = "close"

    def __post_init__(self):

        for name, value in (
            ("fast_period", self.fast_period),
            ("slow_period", self.slow_period),
            ("signal_period", self.signal_period),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer"
                )

        if self.fast_period >= self.slow_period:
            raise ValueError(
                "fast_period must be smaller than slow_period"
            )

        if not isinstance(self.source, str):
            raise TypeError("source must be a string")

        if self.source not in ("open", "high", "low", "close"):
            raise ValueError(
                "source must be one of: open, high, low, close"
            )


@dataclass(frozen=True)
class MACDState:
    """Immutable snapshot of MACD state."""

    fast_period: int
    slow_period: int
    signal_period: int
    source: str

    fast_ema_state: EMAState
    slow_ema_state: EMAState
    signal_ema_state: EMAState

    samples_count: int = 0


@dataclass
class _MACDRuntimeState:
    """Mutable internal state used during incremental calculations."""

    samples_count: int = 0


class MACD(BaseIndicator[MACDParameters, MACDOutput]):

    def __init__(self, parameters: MACDParameters):
        super().__init__(parameters)
        self.reset()

    def reset(self) -> None:

        parameters = self.parameters

        self._fast_ema = EMA(
            EMAParameters(
                period=parameters.fast_period,
                source=parameters.source,
            )
        )

        self._slow_ema = EMA(
            EMAParameters(
                period=parameters.slow_period,
                source=parameters.source,
            )
        )

        self._signal_ema = EMA(
            EMAParameters(
                period=parameters.signal_period,
                source="close",
            )
        )

        self._state = _MACDRuntimeState()

    def update(self, bar: Bar) -> MACDOutput | None:

        if not isinstance(bar, Bar):
            raise InvalidBarError("bar must be a Bar instance")

        self._state.samples_count += 1

        fast_result = self._fast_ema.update(bar)
        slow_result = self._slow_ema.update(bar)

        if fast_result is None or slow_result is None:
            return None

        macd_value = fast_result.value - slow_result.value

        signal_result = self._signal_ema.update_value(macd_value)

        if signal_result is None:
            return None

        signal_value = signal_result.value
        histogram = macd_value - signal_value

        return MACDOutput(
            macd=macd_value,
            signal=signal_value,
            histogram=histogram,
        )

    def get_state(self) -> MACDState:

        return MACDState(
            fast_period=self.parameters.fast_period,
            slow_period=self.parameters.slow_period,
            signal_period=self.parameters.signal_period,
            source=self.parameters.source,
            fast_ema_state=self._fast_ema.get_state(),
            slow_ema_state=self._slow_ema.get_state(),
            signal_ema_state=self._signal_ema.get_state(),
            samples_count=self._state.samples_count,
        )

    def validate_state(self, state: MACDState) -> None:

        if not isinstance(state, MACDState):
            raise InvalidStateError("Invalid MACD state")

        parameters = self.parameters

        for name, value, expected in (
            ("fast_period", state.fast_period, parameters.fast_period),
            ("slow_period", state.slow_period, parameters.slow_period),
            ("signal_period", state.signal_period, parameters.signal_period),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value != expected
            ):
                raise InvalidStateError(
                    f"Invalid {name} in MACD state"
                )

        if (
            not isinstance(state.source, str)
            or state.source != parameters.source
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

        # Validate all nested EMA snapshots.
        fast_ema = EMA(
            EMAParameters(
                period=parameters.fast_period,
                source=parameters.source,
            )
        )

        slow_ema = EMA(
            EMAParameters(
                period=parameters.slow_period,
                source=parameters.source,
            )
        )

        signal_ema = EMA(
            EMAParameters(
                period=parameters.signal_period,
                source="close",
            )
        )

        try:
            fast_ema.validate_state(state.fast_ema_state)
            slow_ema.validate_state(state.slow_ema_state)
            signal_ema.validate_state(state.signal_ema_state)

        except (InvalidStateError, TypeError) as exc:
            raise InvalidStateError(
                "Invalid EMA state inside MACD state"
            ) from exc

        expected_signal_count = max(
            0,
            state.samples_count - parameters.slow_period + 1,
        )

        if (
            state.fast_ema_state.samples_count != state.samples_count
            or state.slow_ema_state.samples_count != state.samples_count
            or state.signal_ema_state.samples_count != expected_signal_count
        ):
            raise InvalidStateError(
                "Inconsistent EMA states inside MACD state"
            )

    def set_state(self, state: MACDState) -> None:

        self.validate_state(state)

        parameters = self.parameters

        fast_ema = EMA(
            EMAParameters(
                period=parameters.fast_period,
                source=parameters.source,
            )
        )

        slow_ema = EMA(
            EMAParameters(
                period=parameters.slow_period,
                source=parameters.source,
            )
        )

        signal_ema = EMA(
            EMAParameters(
                period=parameters.signal_period,
                source="close",
            )
        )

        fast_ema.set_state(state.fast_ema_state)
        slow_ema.set_state(state.slow_ema_state)
        signal_ema.set_state(state.signal_ema_state)

        self._fast_ema = fast_ema
        self._slow_ema = slow_ema
        self._signal_ema = signal_ema
        self._state = _MACDRuntimeState(
            samples_count=state.samples_count
        )

    def calculate(
        self,
        bars: Sequence[Bar],
    ) -> list[MACDOutput | None]:

        if not isinstance(bars, Sequence):
            raise TypeError("bars must be a Sequence")

        if any(not isinstance(bar, Bar) for bar in bars):
            raise InvalidBarError("All elements must be Bar instances")

        self.reset()

        return [self.update(bar) for bar in bars]
