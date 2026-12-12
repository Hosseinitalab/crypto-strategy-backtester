from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from math import isfinite
from numbers import Real
from uuid import uuid4

from backtester.core.signals import Signal
from backtester.data.models import MarketDataInfo
from backtester.engine.config import BacktestConfig
from backtester.portfolio.models import EquityPoint, Trade
from backtester.portfolio.position import Position
from backtester.execution.models import ExecutionResult


class OrderAction(Enum):
    OPEN = "open"
    CLOSE = "close"


class LiquidationStatus(Enum):
    NOT_TRIGGERED = "not_triggered"
    EXECUTED = "executed"
    REJECTED = "rejected"
    

@dataclass(frozen=True)
class PendingOrder:
    signal: Signal
    created_at: datetime
    action: OrderAction

    def __post_init__(self) -> None:
        if not isinstance(self.signal, Signal):
            raise TypeError("signal must be a Signal instance")

        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")

        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")

        if not isinstance(self.action, OrderAction):
            raise TypeError("action must be an OrderAction")


@dataclass(frozen=True)
class BacktestMetadata:
    run_id: str
    created_at: datetime

    strategy_name: str
    strategy_parameters: tuple[tuple[str, object], ...]

    indicator_configurations: tuple[tuple[str, object], ...]

    market_data: MarketDataInfo
    config: BacktestConfig

    data_start_time: datetime
    data_end_time: datetime

    group_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str):
            raise TypeError("run_id must be a string")

        if not self.run_id.strip():
            raise ValueError("run_id cannot be empty")

        if not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be a datetime")

        if (
            self.created_at.tzinfo is None
            or self.created_at.utcoffset() is None
        ):
            raise ValueError("created_at must be timezone-aware")

        if not isinstance(self.strategy_name, str):
            raise TypeError("strategy_name must be a string")

        if not self.strategy_name.strip():
            raise ValueError("strategy_name cannot be empty")

        if not isinstance(self.market_data, MarketDataInfo):
            raise TypeError("market_data must be a MarketDataInfo instance")

        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be a BacktestConfig instance")

        if not isinstance(self.group_id, str):
            raise TypeError("group_id must be a string")

        if self.group_id != self.config.group_id:
            raise ValueError("group_id must match config.group_id")

        for field_name in ("data_start_time", "data_end_time"):
            value = getattr(self, field_name)

            if not isinstance(value, datetime):
                raise TypeError(f"{field_name} must be a datetime")

            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(
                    f"{field_name} must be timezone-aware"
                )

        if self.data_start_time >= self.data_end_time:
            raise ValueError(
                "data_start_time must be earlier than data_end_time"
            )

        collections = {
            "strategy_parameters": self.strategy_parameters,
            "indicator_configurations": self.indicator_configurations,
        }

        for field_name, items in collections.items():

            if not isinstance(items, tuple):
                raise TypeError(f"{field_name} must be a tuple")

            keys = []

            for item in items:

                if not isinstance(item, tuple) or len(item) != 2:
                    raise TypeError(
                        f"Each item in {field_name} must be a key-value tuple"
                    )

                key, _ = item

                if not isinstance(key, str):
                    raise TypeError(
                        f"Keys in {field_name} must be strings"
                    )

                if not key.strip():
                    raise ValueError(
                        f"Keys in {field_name} cannot be empty"
                    )

                if key in keys:
                    raise ValueError(
                        f"Duplicate key '{key}' in {field_name}"
                    )

                keys.append(key)

    @classmethod
    def create(
        cls,
        *,
        strategy_name: str,
        strategy_parameters: tuple[tuple[str, object], ...],
        indicator_configurations: tuple[tuple[str, object], ...],
        market_data: MarketDataInfo,
        config: BacktestConfig,
        data_start_time: datetime,
        data_end_time: datetime,
    ) -> "BacktestMetadata":
        return cls(
            run_id=str(uuid4()),
            created_at=datetime.now(timezone.utc),
            strategy_name=strategy_name,
            strategy_parameters=strategy_parameters,
            indicator_configurations=indicator_configurations,
            market_data=market_data,
            config=config,
            data_start_time=data_start_time,
            data_end_time=data_end_time,
            group_id=config.group_id,
        )


@dataclass(frozen=True)
class BacktestResult:
    initial_balance: float
    final_balance: float
    final_equity: float

    final_position: Position | None
    final_price: float

    trades: tuple[Trade, ...]
    equity_curve: tuple[EquityPoint, ...]
    unfilled_orders: tuple[PendingOrder, ...]

    metadata: BacktestMetadata
    rejected_orders: tuple[ExecutionResult, ...] = ()

    def __post_init__(self) -> None:
        numeric_fields = (
            "initial_balance",
            "final_balance",
            "final_equity",
            "final_price",
        )

        for field_name in numeric_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be numeric")

            try:
                finite = isfinite(value)
            except OverflowError:
                finite = False

            if not finite:
                raise ValueError(f"{field_name} must be finite")

        if self.initial_balance <= 0:
            raise ValueError("initial_balance must be positive")

        if self.final_price <= 0:
            raise ValueError("final_price must be positive")

        if (
            self.final_position is not None
            and not isinstance(self.final_position, Position)
        ):
            raise TypeError(
                "final_position must be a Position or None"
            )

        collections = {
            "trades": (self.trades, Trade),
            "equity_curve": (self.equity_curve, EquityPoint),
            "unfilled_orders": (self.unfilled_orders, PendingOrder),
            "rejected_orders": (self.rejected_orders, ExecutionResult),
        }

        for field_name, (items, expected_type) in collections.items():
            if not isinstance(items, tuple):
                raise TypeError(f"{field_name} must be a tuple")

            if not all(isinstance(item, expected_type) for item in items):
                raise TypeError(
                    f"All items in {field_name} must be "
                    f"{expected_type.__name__} instances"
                )

        if not isinstance(self.metadata, BacktestMetadata):
            raise TypeError(
                "metadata must be a BacktestMetadata instance"
            )
