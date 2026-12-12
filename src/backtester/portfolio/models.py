
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from math import isclose, isfinite
from numbers import Real
from uuid import UUID

from backtester.core.signals import PositionSide


def _is_finite(value: Real) -> bool:
    """Check whether a real number is finite, including very large integers."""
    try:
        return isfinite(value)
    except OverflowError:
        return False


class ExitReason(Enum):
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    STRATEGY_SIGNAL = "strategy_signal"
    REVERSAL = "reversal"
    LIQUIDATION = "liquidation"


class MarginMode(Enum):
    ISOLATED = "isolated"
    CROSS = "cross"


@dataclass(frozen=True)
class TradeCloseContext:
    # Total slippage cost in quote currency, not per-unit price difference.
    exit_reason: ExitReason
    exit_signal_timestamp: datetime | None

    # Maximum adverse/favorable excursion in quote currency, excluding commissions.
    mae: float
    mfe: float

    def __post_init__(self) -> None:
        if not isinstance(self.exit_reason, ExitReason):
            raise TypeError("exit_reason must be an ExitReason")

        if self.exit_signal_timestamp is not None:
            if not isinstance(self.exit_signal_timestamp, datetime):
                raise TypeError(
                    "exit_signal_timestamp must be a datetime or None"
                )

            if (
                self.exit_signal_timestamp.tzinfo is None
                or self.exit_signal_timestamp.utcoffset() is None
            ):
                raise ValueError(
                    "exit_signal_timestamp must be timezone-aware"
                )

        requires_signal_timestamp = self.exit_reason in (
            ExitReason.STRATEGY_SIGNAL,
            ExitReason.REVERSAL,
        )

        if requires_signal_timestamp and self.exit_signal_timestamp is None:
            raise ValueError(
                f"{self.exit_reason.name} requires an exit_signal_timestamp"
            )

        if not requires_signal_timestamp and self.exit_signal_timestamp is not None:
            raise ValueError(
                f"{self.exit_reason.name} must not have an exit_signal_timestamp"
            )

        for field_name in ("mae", "mfe"):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be a real number")

            if not _is_finite(value) or value < 0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative"
                )


@dataclass(frozen=True)
class Trade:
    trade_id: UUID
    side: PositionSide
    quantity: float

    entry_price: float
    exit_price: float

    entry_timestamp: datetime
    exit_timestamp: datetime

    entry_signal_timestamp: datetime
    exit_signal_timestamp: datetime | None

    exit_reason: ExitReason

    initial_stop_loss: float
    initial_take_profit: float | None

    entry_requested_price: float
    exit_requested_price: float

    entry_slippage: float
    exit_slippage: float

    entry_commission: float
    exit_commission: float

    leverage: float
    margin: float

    mae: float
    mfe: float

    liquidation_fee: float = 0.0
    insurance_fund_loss: float = 0.0

    margin_mode: MarginMode = MarginMode.ISOLATED
    cross_pool_balance_before_liquidation: float | None = None

    def __post_init__(self) -> None:

        if not isinstance(self.margin_mode, MarginMode):
            raise TypeError("margin_mode must be a MarginMode")

        # Validate trade ID
        if not isinstance(self.trade_id, UUID):
            raise TypeError("trade_id must be a UUID")

        # Validate position side
        if not isinstance(self.side, PositionSide):
            raise TypeError("side must be a PositionSide")

        # Validate timestamps
        timestamp_fields = (
            "entry_timestamp",
            "exit_timestamp",
            "entry_signal_timestamp",
        )

        for field_name in timestamp_fields:
            timestamp = getattr(self, field_name)

            if not isinstance(timestamp, datetime):
                raise TypeError(f"{field_name} must be a datetime")

            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError(
                    f"{field_name} must be timezone-aware"
                )

        if self.exit_signal_timestamp is not None:
            if not isinstance(self.exit_signal_timestamp, datetime):
                raise TypeError(
                    "exit_signal_timestamp must be a datetime or None"
                )

            if (
                self.exit_signal_timestamp.tzinfo is None
                or self.exit_signal_timestamp.utcoffset() is None
            ):
                raise ValueError(
                    "exit_signal_timestamp must be timezone-aware"
                )

        if self.exit_timestamp <= self.entry_timestamp:
            raise ValueError(
                "exit_timestamp must be later than entry_timestamp"
            )

        if self.entry_signal_timestamp > self.entry_timestamp:
            raise ValueError(
                "entry_signal_timestamp cannot be later than entry_timestamp"
            )

        if self.exit_signal_timestamp is not None:
            if self.exit_signal_timestamp < self.entry_timestamp:
                raise ValueError(
                    "exit_signal_timestamp cannot be earlier than entry_timestamp"
                )

            if self.exit_signal_timestamp > self.exit_timestamp:
                raise ValueError(
                    "exit_signal_timestamp cannot be later than exit_timestamp"
                )

        # Validate ExitReason
        if not isinstance(self.exit_reason, ExitReason):
            raise TypeError("exit_reason must be an ExitReason")

        requires_signal_timestamp = self.exit_reason in (
            ExitReason.STRATEGY_SIGNAL,
            ExitReason.REVERSAL,
        )

        if requires_signal_timestamp and self.exit_signal_timestamp is None:
            raise ValueError(
                f"{self.exit_reason.name} requires an exit_signal_timestamp"
            )

        if (
            not requires_signal_timestamp
            and self.exit_signal_timestamp is not None
        ):
            raise ValueError(
                f"{self.exit_reason.name} must not have an exit_signal_timestamp"
            )

        # Validate strictly positive numeric fields
        positive_fields = (
            "quantity",
            "entry_price",
            "exit_price",
            "initial_stop_loss",
            "entry_requested_price",
            "exit_requested_price",
            "leverage",
            "margin",
        )

        for field_name in positive_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{field_name} must be a real number"
                )

            if not _is_finite(value) or value <= 0:
                raise ValueError(
                    f"{field_name} must be finite and greater than zero"
                )

        # Validate optional Take Profit
        if self.initial_take_profit is not None:
            value = self.initial_take_profit

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    "initial_take_profit must be a real number or None"
                )

            if not _is_finite(value) or value <= 0:
                raise ValueError(
                    "initial_take_profit must be finite and greater than zero"
                )

        # Validate non-negative numeric fields
        non_negative_fields = (
            "entry_slippage",
            "exit_slippage",
            "entry_commission",
            "exit_commission",
            "liquidation_fee",
            "insurance_fund_loss",
            "mae",
            "mfe",
        )

        for field_name in non_negative_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{field_name} must be a real number"
                )

            if not _is_finite(value) or value < 0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative"
                )

        # Validate entry slippage
        expected_entry_slippage = (
            abs(self.entry_price - self.entry_requested_price)
            * self.quantity
        )

        if not _is_finite(expected_entry_slippage):
            raise ValueError(
                "Entry slippage calculation resulted in a non-finite value"
            )

        if not isclose(
            self.entry_slippage,
            expected_entry_slippage,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "entry_slippage must equal "
                "abs(entry_price - entry_requested_price) * quantity"
            )

        # Validate exit slippage
        expected_exit_slippage = (
            abs(self.exit_price - self.exit_requested_price)
            * self.quantity
        )

        if not _is_finite(expected_exit_slippage):
            raise ValueError(
                "Exit slippage calculation resulted in a non-finite value"
            )

        if not isclose(
            self.exit_slippage,
            expected_exit_slippage,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "exit_slippage must equal "
                "abs(exit_price - exit_requested_price) * quantity"
            )

        # Validate initial Stop Loss direction
        if self.side == PositionSide.LONG:
            if self.initial_stop_loss >= self.entry_price:
                raise ValueError(
                    "LONG trade initial_stop_loss must be below entry_price"
                )

            if (
                self.initial_take_profit is not None
                and self.initial_take_profit <= self.entry_price
            ):
                raise ValueError(
                    "LONG trade initial_take_profit must be above entry_price"
                )

        elif self.side == PositionSide.SHORT:
            if self.initial_stop_loss <= self.entry_price:
                raise ValueError(
                    "SHORT trade initial_stop_loss must be above entry_price"
                )

            if (
                self.initial_take_profit is not None
                and self.initial_take_profit >= self.entry_price
            ):
                raise ValueError(
                    "SHORT trade initial_take_profit must be below entry_price"
                )

        # Validate margin
        try:
            expected_margin = (
                self.quantity * self.entry_price
            ) / self.leverage
        except OverflowError:
            raise ValueError(
                "Margin calculation resulted in a non-finite value"
            ) from None

        if not _is_finite(expected_margin):
            raise ValueError(
                "Margin calculation resulted in a non-finite value"
            )

        if not isclose(
            self.margin,
            expected_margin,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "margin must equal quantity * entry_price / leverage"
            )

        # Validate liquidation accounting
        if self.exit_reason != ExitReason.LIQUIDATION:
            if (
                self.liquidation_fee != 0
                or self.insurance_fund_loss != 0
            ):
                raise ValueError(
                    "liquidation_fee and insurance_fund_loss "
                    "must be zero for non-liquidation trades"
                )

            if self.cross_pool_balance_before_liquidation is not None:
                raise ValueError(
                    "cross_pool_balance_before_liquidation must be None "
                    "for non-liquidation trades"
                )

        else:
            if self.margin_mode == MarginMode.ISOLATED:
                if self.cross_pool_balance_before_liquidation is not None:
                    raise ValueError(
                        "cross_pool_balance_before_liquidation must be None "
                        "for isolated liquidation"
                    )

                loss_limit = self.margin

            else:
                pool_balance = self.cross_pool_balance_before_liquidation

                if isinstance(pool_balance, bool) or not isinstance(pool_balance, Real):
                    raise TypeError(
                        "cross_pool_balance_before_liquidation "
                        "must be a real number for cross liquidation"
                    )

                if not _is_finite(pool_balance) or pool_balance < 0:
                    raise ValueError(
                        "cross_pool_balance_before_liquidation "
                        "must be finite and non-negative"
                    )

                loss_limit = pool_balance

            try:
                total_liquidation_loss = max(
                    0.0,
                    -self.gross_pnl
                    + self.exit_commission
                    + self.liquidation_fee,
                )

                expected_insurance_fund_loss = max(
                    0.0,
                    total_liquidation_loss - loss_limit,
                )

            except OverflowError:
                raise ValueError(
                    "Liquidation accounting calculation "
                    "resulted in a non-finite value"
                ) from None

            if not _is_finite(expected_insurance_fund_loss):
                raise ValueError(
                    "Liquidation accounting calculation "
                    "resulted in a non-finite value"
                )

            if not isclose(
                self.insurance_fund_loss,
                expected_insurance_fund_loss,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "insurance_fund_loss is inconsistent "
                    "with the liquidation loss and margin"
                )

    @property
    def gross_pnl(self) -> float:
        try:
            if self.side == PositionSide.LONG:
                result = (
                    self.exit_price - self.entry_price
                ) * self.quantity
            elif self.side == PositionSide.SHORT:
                result = (
                    self.entry_price - self.exit_price
                ) * self.quantity
            else:
                raise ValueError("Unsupported position side")

        except OverflowError:
            raise ValueError(
                "gross_pnl calculation resulted in a non-finite value"
            ) from None

        if not _is_finite(result):
            raise ValueError(
                "gross_pnl calculation resulted in a non-finite value"
            )

        return result

    @property
    def net_pnl(self) -> float:
        try:
            if self.exit_reason == ExitReason.LIQUIDATION:
                total_liquidation_loss = (
                    -self.gross_pnl
                    + self.exit_commission
                    + self.liquidation_fee
                )

                loss_limit = (
                    self.margin
                    if self.margin_mode == MarginMode.ISOLATED
                    else self.cross_pool_balance_before_liquidation
                )

                trader_loss = min(
                    loss_limit,
                    max(0.0, total_liquidation_loss),
                )

                result = (
                    -trader_loss
                    - self.entry_commission
                )

            else:
                result = (
                    self.gross_pnl
                    - self.entry_commission
                    - self.exit_commission
                )

        except OverflowError:
            raise ValueError(
                "net_pnl calculation resulted in a non-finite value"
            ) from None

        if not _is_finite(result):
            raise ValueError(
                "net_pnl calculation resulted in a non-finite value"
            )

        return result

    @property
    def duration(self) -> timedelta:
        return self.exit_timestamp - self.entry_timestamp


@dataclass(frozen=True)
class EquityPoint:
    timestamp: datetime

    balance: float
    equity: float

    used_margin: float
    free_margin: float

    unrealized_pnl: float

    def __post_init__(self) -> None:
        # Validate timestamp
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")

        if (
            self.timestamp.tzinfo is None
            or self.timestamp.utcoffset() is None
        ):
            raise ValueError("timestamp must be timezone-aware")

        # Validate numeric fields
        for field_name in (
            "balance",
            "equity",
            "used_margin",
            "free_margin",
            "unrealized_pnl",
        ):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{field_name} must be a real number"
                )

            if not _is_finite(value):
                raise ValueError(
                    f"{field_name} must be finite"
                )

        # Used margin cannot be negative
        if self.used_margin < 0:
            raise ValueError("used_margin cannot be negative")

        # Validate equity = balance + unrealized_pnl
        try:
            expected_equity = self.balance + self.unrealized_pnl
        except OverflowError:
            raise ValueError(
                "balance + unrealized_pnl resulted in a non-finite value"
            ) from None

        if not _is_finite(expected_equity):
            raise ValueError(
                "balance + unrealized_pnl resulted in a non-finite value"
            )

        # Validate free_margin = equity - used_margin
        try:
            expected_free_margin = self.equity - self.used_margin
        except OverflowError:
            raise ValueError(
                "equity - used_margin resulted in a non-finite value"
            ) from None

        if not _is_finite(expected_free_margin):
            raise ValueError(
                "equity - used_margin resulted in a non-finite value"
            )

        # Check accounting consistency
        if not isclose(
            self.equity,
            expected_equity,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "equity must equal balance + unrealized_pnl"
            )

        if not isclose(
            self.free_margin,
            expected_free_margin,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "free_margin must equal equity - used_margin"
            )
