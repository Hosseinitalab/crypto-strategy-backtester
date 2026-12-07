
import json
from datetime import datetime, timedelta
from enum import Enum
from uuid import UUID
from dataclasses import fields, is_dataclass
from math import isfinite

from backtester.indicators.average_true_range import ATRParameters
from backtester.indicators.moving_average import SMAParameters
from backtester.indicators.relative_strength_index import RSIParameters

from backtester.application.models import (
    BacktestConfiguration,
    BacktestRunResult,
)
from backtester.application.strategy_config import (
    MovingAverageCrossoverConfig,
    RSIThresholdCrossoverConfig,
)
from backtester.application.stop_loss_config import (
    FixedPercentageStopLossConfig,
    ATRStopLossConfig,
)
from backtester.analytics.models import (
    AnalyticsResult,
    PerformanceMetrics,
    RiskMetrics,
    TradeMetrics,
    OpenPositionMetrics,
)
from backtester.engine.models import (
    BacktestResult,
    BacktestMetadata,
    PendingOrder,
    OrderAction,
)
from backtester.portfolio.models import (
    Trade,
    EquityPoint,
    TradeCloseContext,
    ExitReason,
    MarginMode,
)
from backtester.portfolio.position import Position
from backtester.data.models import (
    MarketDataRequest,
    MarketDataInfo,
    Bar,
)
from backtester.core.signals import (
    PositionSide,
    Signal,
    SignalType,
)
from backtester.engine.config import BacktestConfig



_TYPE_REGISTRY = {
    f"{cls.__module__}.{cls.__qualname__}": cls
    for cls in (
        BacktestConfiguration,
        BacktestRunResult,
        MovingAverageCrossoverConfig,
        SMAParameters,
        RSIParameters,
        RSIThresholdCrossoverConfig,
        FixedPercentageStopLossConfig,
        ATRStopLossConfig,
        AnalyticsResult,
        PerformanceMetrics,
        ATRParameters,
        RiskMetrics,
        TradeMetrics,
        OpenPositionMetrics,
        BacktestResult,
        BacktestMetadata,
        PendingOrder,
        OrderAction,
        Trade,
        EquityPoint,
        TradeCloseContext,
        ExitReason,
        MarginMode,
        Position,
        MarketDataRequest,
        MarketDataInfo,
        Bar,
        PositionSide,
        SignalType,
        Signal,
        BacktestConfig,
    )
}


def _encode_value(value: object) -> object:
    """Recursively convert supported Python objects into JSON-compatible values."""

    if value is None or isinstance(value, (str, bool, int)):
        return value

    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError("Float values must be finite")
        return value

    if isinstance(value, datetime):
        return {
            "__type__": "datetime",
            "value": _encode_datetime(value),
        }

    if isinstance(value, timedelta):
        return {
            "__type__": "timedelta",
            "value": _encode_timedelta(value),
        }

    if isinstance(value, UUID):
        return {
            "__type__": "uuid",
            "value": _encode_uuid(value),
        }

    if isinstance(value, Enum):
        type_name = f"{type(value).__module__}.{type(value).__qualname__}"

        if type_name not in _TYPE_REGISTRY:
            raise TypeError(f"Unsupported Enum type: {type_name}")

        return {
            "__type__": "enum",
            "class": type_name,
            "value": _encode_enum(value),
        }

    if isinstance(value, tuple):
        return {
            "__type__": "tuple",
            "items": [_encode_value(item) for item in value],
        }

    if isinstance(value, list):
        return [_encode_value(item) for item in value]

    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Dictionary keys must be strings")

        return {
            "__type__": "dict",
            "items": {
                key: _encode_value(item)
                for key, item in value.items()
            },
        }

    if is_dataclass(value) and not isinstance(value, type):
        type_name = f"{type(value).__module__}.{type(value).__qualname__}"

        if type_name not in _TYPE_REGISTRY:
            raise TypeError(f"Unsupported dataclass type: {type_name}")

        return {
            "__type__": "dataclass",
            "class": type_name,
            "fields": {
                field.name: _encode_value(getattr(value, field.name))
                for field in fields(value)
            },
        }

    raise TypeError(f"Unsupported value type: {type(value).__name__}")

def _decode_value(value: object) -> object:
    """Recursively restore Python objects from JSON-compatible values."""

    if value is None or isinstance(value, (str, bool, int, float)):
        return value

    if isinstance(value, list):
        return [_decode_value(item) for item in value]

    if not isinstance(value, dict):
        raise TypeError(f"Unsupported JSON value type: {type(value).__name__}")

    type_tag = value.get("__type__")

    if type_tag is None:
        return {
            key: _decode_value(item)
            for key, item in value.items()
        }

    if type_tag == "datetime":
        return _decode_datetime(value["value"])

    if type_tag == "timedelta":
        return _decode_timedelta(value["value"])

    if type_tag == "uuid":
        return UUID(value["value"])

    if type_tag == "tuple":
        return tuple(
            _decode_value(item)
            for item in value["items"]
        )

    if type_tag == "dict":
        items = value["items"]

        if not isinstance(items, dict):
            raise ValueError("Invalid dictionary payload")

        return {
            key: _decode_value(item)
            for key, item in items.items()
        }

    if type_tag in ("enum", "dataclass"):
        type_name = value["class"]

        try:
            target_class = _TYPE_REGISTRY[type_name]
        except KeyError as exc:
            raise ValueError(
                f"Unknown registered type: {type_name}"
            ) from exc

        if type_tag == "enum":
            if not issubclass(target_class, Enum):
                raise TypeError(f"{type_name} is not an Enum")

            return target_class(value["value"])

        if not is_dataclass(target_class):
            raise TypeError(f"{type_name} is not a dataclass")

        decoded_fields = {
            key: _decode_value(item)
            for key, item in value["fields"].items()
        }

        return target_class(**decoded_fields)

    raise ValueError(f"Unknown JSON type tag: {type_tag}")

def _encode_datetime(value: datetime) -> str:
    """Convert a timezone-aware datetime to ISO 8601."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")

    return value.isoformat()

def _decode_datetime(value: str) -> datetime:
    """Restore a timezone-aware datetime from ISO 8601."""
    result = datetime.fromisoformat(value)

    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("Decoded datetime must be timezone-aware")

    return result

def _encode_timedelta(value: timedelta) -> float:
    """Convert timedelta to total seconds."""
    return value.total_seconds()

def _decode_timedelta(value: float) -> timedelta:
    """Restore timedelta from total seconds."""
    return timedelta(seconds=value)

def _encode_enum(value: Enum) -> str:
    """Convert an Enum member to its value."""
    return value.value

def _encode_uuid(value: UUID) -> str:
    """Convert UUID to string."""
    return str(value)

def _encode_json(value: object) -> str:
    """Serialize a JSON-compatible object."""
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )

def _decode_json(value: str) -> object:
    """Deserialize JSON text."""
    return json.loads(value)

def encode_backtest_run_result(result: BacktestRunResult) -> str:
    """Serialize a BacktestRunResult into a versioned JSON string."""

    if not isinstance(result, BacktestRunResult):
        raise TypeError("result must be a BacktestRunResult")

    payload = {
        "schema_version": 1,
        "data": _encode_value(result),
    }

    return _encode_json(payload)

def decode_backtest_run_result(payload: str) -> BacktestRunResult:
    """Restore a BacktestRunResult from a versioned JSON string."""

    if not isinstance(payload, str):
        raise TypeError("payload must be a string")

    decoded_payload = _decode_json(payload)

    if not isinstance(decoded_payload, dict):
        raise ValueError("Invalid backtest result payload")

    if decoded_payload.get("schema_version") != 1:
        raise ValueError("Unsupported JSON schema version")

    result = _decode_value(decoded_payload.get("data"))

    if not isinstance(result, BacktestRunResult):
        raise TypeError("Decoded data is not a BacktestRunResult")

    return result
