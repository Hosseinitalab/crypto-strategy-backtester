
from dataclasses import dataclass
from datetime import datetime
from backtester.data.models import Bar
from backtester.indicators.base import BaseIndicator
from backtester.core.exceptions import DataSequenceError
from backtester.indicators.models import IndicatorOutput
from collections.abc import Mapping, Iterator
from typing import Generic, TypeVar


KeyT = TypeVar("KeyT")
ValueT = TypeVar("ValueT")


@dataclass(frozen=True, eq=False)
class FrozenMapping(Mapping[KeyT, ValueT], Generic[KeyT, ValueT]):

    _items: tuple[tuple[KeyT, ValueT], ...]

    def __post_init__(self):

        if not isinstance(self._items, tuple):
            raise TypeError("_items must be a tuple")

        for item in self._items:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError(
                    "Each item must be a tuple containing a key and a value"
                )

        keys = [key for key, _ in self._items]

        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate keys are not allowed")

    def __getitem__(self, key: KeyT) -> ValueT:

        for item_key, value in self._items:
            if item_key == key:
                return value

        raise KeyError(key)

    def __iter__(self) -> Iterator[KeyT]:
        return (key for key, _ in self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __eq__(self, other):

        if not isinstance(other, Mapping):
            return NotImplemented

        if len(self) != len(other):
            return False

        return all(
            key in other and value == other[key]
            for key, value in self.items()
        )


@dataclass(frozen=True)
class IndicatorEngineState:

    indicator_states: FrozenMapping[str, object]
    outputs: FrozenMapping[str, IndicatorOutput | None]
    last_timestamp: datetime | None = None
    group_id: str | None = None

    def __post_init__(self):

        if self.group_id is not None:
            if not isinstance(self.group_id, str):
                raise TypeError("group_id must be a string or None")

            if not self.group_id.strip():
                raise ValueError("group_id cannot be empty")


class IndicatorEngine:

    def __init__(self):

        self._indicators: dict[str, BaseIndicator] = {}
        self._last_timestamp: datetime | None = None
        self._outputs: dict = {}
        self._group_id: str | None = None

    def register(self, name: str, indicator: BaseIndicator,) -> None:

        if self._last_timestamp is not None:
            raise RuntimeError(
                "Indicators cannot be registered or unregistered "
                "after processing has started. Reset the engine first."
            )

        if not isinstance(name, str):
            raise TypeError("indicator name must be a string")

        name = name.strip()

        if not name:
            raise ValueError("indicator name must be a non-empty string")

        if not isinstance(indicator, BaseIndicator):
            raise TypeError("indicator must be a BaseIndicator instance")

        if any(
            registered is indicator
            for registered in self._indicators.values()
        ):
            raise ValueError(
                "The same indicator instance cannot be registered twice"
            )

        if name in self._indicators:
            raise ValueError(f"indicator '{name}' is already registered")

        self._indicators[name] = indicator
        self._outputs[name] = None

    def unregister(self, name: str) -> None:

        if self._last_timestamp is not None:
            raise RuntimeError(
                "Indicators cannot be registered or unregistered "
                "after processing has started. Reset the engine first."
            )

        if name not in self._indicators:
            raise KeyError(f"indicator '{name}' is not registered")

        del self._indicators[name]
        del self._outputs[name]

    @property
    def configurations(self) -> FrozenMapping[str, object]:
        return FrozenMapping(
            tuple(
                (name, indicator.parameters)
                for name, indicator in self._indicators.items()
            )
        )

    def get(self, name: str):
        if name not in self._outputs:
            raise KeyError(f"indicator '{name}' is not registered")

        return self._outputs[name]

    def get_all(self) -> dict:
        return self._outputs.copy()

    def update(self, bar: Bar, group_id: str) -> dict:

        if not isinstance(group_id, str):
            raise TypeError("group_id must be a string")

        group_id = group_id.strip()

        if not group_id:
            raise ValueError("group_id cannot be empty")

        self._validate_bar(bar, group_id)

        previous_state = self.get_state()

        try:

            if group_id != self._group_id:
                for indicator in self._indicators.values():
                    indicator.reset()

            new_outputs = {}

            for name, indicator in self._indicators.items():

                output = indicator.update(bar)

                if output is not None and not isinstance(
                    output, IndicatorOutput
                ):
                    raise TypeError(
                        f"Indicator '{name}' returned an invalid output type: "
                        f"{type(output).__name__}"
                    )

                new_outputs[name] = output

            self._outputs = new_outputs
            self._last_timestamp = bar.timestamp
            self._group_id = group_id

        except Exception as original_error:

            try:
                self.set_state(previous_state)

            except Exception as rollback_error:
                raise RuntimeError(
                    "Indicator update failed and rollback was unsuccessful"
                ) from original_error

            raise

        return self.get_all()

    def reset(self) -> None:

        previous_states = {
            name: indicator.get_state()
            for name, indicator in self._indicators.items()
        }

        previous_timestamp = self._last_timestamp
        previous_outputs = self._outputs.copy()

        try:
            for indicator in self._indicators.values():
                indicator.reset()

        except Exception as original_error:

            rollback_errors = self._restore_states(previous_states)

            self._last_timestamp = previous_timestamp
            self._outputs = previous_outputs

            if rollback_errors:
                failed_names = ", ".join(
                    name for name, _ in rollback_errors
                )

                raise RuntimeError(
                    f"Indicator reset failed. Rollback was unsuccessful "
                    f"for indicators: {failed_names}"
                ) from original_error

            raise

        self._last_timestamp = None

        self._outputs = {
            name: None
            for name in self._indicators
        }
        self._group_id = None

    def get_state(self) -> IndicatorEngineState:

        indicator_states = FrozenMapping(
            tuple(
                (name, indicator.get_state())
                for name, indicator in self._indicators.items()
            )
        )

        outputs = FrozenMapping(tuple(self._outputs.items()))

        return IndicatorEngineState(
            indicator_states=indicator_states,
            outputs=outputs,
            last_timestamp=self._last_timestamp,
            group_id=self._group_id
        )

    def set_state(self, state: IndicatorEngineState) -> None:

        if not isinstance(state, IndicatorEngineState):
            raise TypeError(
                "state must be an IndicatorEngineState instance"
            )

        if not isinstance(state.indicator_states, FrozenMapping):
            raise TypeError("indicator_states must be a FrozenMapping")

        if not isinstance(state.outputs, FrozenMapping):
            raise TypeError("outputs must be a FrozenMapping")

        indicator_states = dict(state.indicator_states.items())
        outputs = dict(state.outputs.items())

        if set(indicator_states) != set(self._indicators):
            raise ValueError(
                "Registered indicators do not match the saved state"
            )

        if set(outputs) != set(self._indicators):
            raise ValueError(
                "Saved outputs do not match registered indicators"
            )

        for name, output in outputs.items():

            if output is not None and not isinstance(output, IndicatorOutput):
                raise TypeError(
                    f"Saved output for indicator '{name}' has an invalid type: "
                    f"{type(output).__name__}"
                )

        if state.last_timestamp is not None:

            if not isinstance(state.last_timestamp, datetime):
                raise TypeError("last_timestamp must be a datetime or None")

            if (
                state.last_timestamp.tzinfo is None
                or state.last_timestamp.utcoffset() is None
            ):
                raise ValueError("last_timestamp must be timezone-aware")

        elif any(output is not None for output in outputs.values()):
            raise ValueError(
                "Outputs must be None when last_timestamp is None"
            )

        # Validate all indicator states before modifying any indicator.
        for name, indicator in self._indicators.items():
            indicator.validate_state(indicator_states[name])

        previous_states = {
            name: indicator.get_state()
            for name, indicator in self._indicators.items()
        }

        previous_timestamp = self._last_timestamp
        previous_outputs = self._outputs.copy()
        previous_group_id = self._group_id

        try:
            for name, indicator in self._indicators.items():
                indicator.set_state(indicator_states[name])

        except Exception as original_error:

            rollback_errors = self._restore_states(previous_states)

            self._last_timestamp = previous_timestamp
            self._outputs = previous_outputs
            self._group_id = previous_group_id

            if rollback_errors:
                failed_names = ", ".join(
                    name for name, _ in rollback_errors
                )

                raise RuntimeError(
                    f"State restoration failed. Rollback was unsuccessful "
                    f"for indicators: {failed_names}"
                ) from original_error

            raise

        self._last_timestamp = state.last_timestamp
        self._outputs = outputs.copy()
        self._group_id = state.group_id

    def _restore_states(self, states: dict) -> list[tuple[str, Exception]]:
        rollback_errors = []

        for name, indicator in self._indicators.items():
            try:
                indicator.set_state(states[name])
            except Exception as error:
                rollback_errors.append((name, error))

        return rollback_errors

    def _validate_bar(self, bar: Bar, group_id: str) -> None:

        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar instance")

        if (
            self._group_id == group_id
            and self._last_timestamp is not None
            and bar.timestamp <= self._last_timestamp
        ):
            raise DataSequenceError(
                "Bar timestamp must be greater than "
                "the previous timestamp in the same group"
            )

