
from dataclasses import dataclass
from datetime import timedelta
from math import isclose, isfinite
from numbers import Real

from backtester.core.signals import PositionSide


def _is_finite(value: Real) -> bool:
    """Check whether a real number is finite."""
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _validate_numeric(
    value: object,
    field_name: str,
) -> None:
    """Validate that a value is a finite real number."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} must be a real number")

    if not _is_finite(value):
        raise ValueError(f"{field_name} must be finite")
    

@dataclass(frozen=True)
class PerformanceMetrics:
    initial_balance: float
    final_balance: float
    final_equity: float

    net_profit: float
    total_return: float

    gross_profit: float
    gross_loss: float
    profit_factor: float | None

    closed_trade_net_profit: float

    def __post_init__(self) -> None:
        numeric_fields = (
            "initial_balance",
            "final_balance",
            "final_equity",
            "net_profit",
            "total_return",
            "gross_profit",
            "gross_loss",
            "closed_trade_net_profit",
        )

        for field_name in numeric_fields:
            _validate_numeric(
                getattr(self, field_name),
                field_name,
            )

        if self.initial_balance <= 0:
            raise ValueError("initial_balance must be positive")

        if self.gross_profit < 0:
            raise ValueError("gross_profit cannot be negative")

        if self.gross_loss < 0:
            raise ValueError("gross_loss cannot be negative")

        if not isclose(
            self.net_profit,
            self.final_equity - self.initial_balance,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "net_profit must equal final_equity - initial_balance"
            )

        expected_return = self.net_profit / self.initial_balance

        if not _is_finite(expected_return):
            raise ValueError("Calculated total_return must be finite")

        if not isclose(
            self.total_return,
            expected_return,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "total_return must equal net_profit / initial_balance"
            )

        if self.profit_factor is not None:
            _validate_numeric(self.profit_factor, "profit_factor")

            if self.profit_factor < 0:
                raise ValueError("profit_factor cannot be negative")

            if self.gross_loss == 0:
                raise ValueError(
                    "profit_factor must be None when gross_loss is zero"
                )

            expected_profit_factor = (
                self.gross_profit / self.gross_loss
            )

            if not _is_finite(expected_profit_factor):
                raise ValueError(
                    "Calculated profit_factor must be finite"
                )

            if not isclose(
                self.profit_factor,
                expected_profit_factor,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "profit_factor must equal gross_profit / gross_loss"
                )


@dataclass(frozen=True)
class RiskMetrics:
    max_drawdown: float
    max_drawdown_amount: float
    max_drawdown_duration: timedelta

    sharpe_ratio: float | None
    sortino_ratio: float | None

    def __post_init__(self) -> None:
        _validate_numeric(self.max_drawdown, "max_drawdown")
        _validate_numeric(
            self.max_drawdown_amount,
            "max_drawdown_amount",
        )

        if self.max_drawdown < 0:
            raise ValueError("max_drawdown cannot be negative")

        if self.max_drawdown_amount < 0:
            raise ValueError(
                "max_drawdown_amount cannot be negative"
            )

        if not isinstance(
            self.max_drawdown_duration,
            timedelta,
        ):
            raise TypeError(
                "max_drawdown_duration must be a timedelta"
            )

        if self.max_drawdown_duration < timedelta(0):
            raise ValueError(
                "max_drawdown_duration cannot be negative"
            )

        for field_name in ("sharpe_ratio", "sortino_ratio"):
            value = getattr(self, field_name)

            if value is not None:
                _validate_numeric(value, field_name)


@dataclass(frozen=True)
class TradeMetrics:
    total_trades: int
    winning_trades: int
    losing_trades: int
    breakeven_trades: int

    win_rate: float

    average_win: float | None
    average_loss: float | None

    largest_win: float | None
    largest_loss: float | None

    expectancy: float | None
    average_trade_duration: timedelta | None

    max_consecutive_wins: int
    max_consecutive_losses: int

    def __post_init__(self) -> None:
        count_fields = (
            "total_trades",
            "winning_trades",
            "losing_trades",
            "breakeven_trades",
            "max_consecutive_wins",
            "max_consecutive_losses",
        )

        for field_name in count_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field_name} must be an integer")

            if value < 0:
                raise ValueError(f"{field_name} cannot be negative")

        if self.total_trades != (
            self.winning_trades
            + self.losing_trades
            + self.breakeven_trades
        ):
            raise ValueError(
                "Trade counts must sum to total_trades"
            )

        _validate_numeric(self.win_rate, "win_rate")

        if not 0 <= self.win_rate <= 1:
            raise ValueError("win_rate must be between 0 and 1")

        expected_win_rate = (
            self.winning_trades / self.total_trades
            if self.total_trades > 0
            else 0.0
        )

        if not isclose(
            self.win_rate,
            expected_win_rate,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "win_rate must equal winning_trades / total_trades"
            )

        optional_numeric_fields = (
            "average_win",
            "average_loss",
            "largest_win",
            "largest_loss",
            "expectancy",
        )

        for field_name in optional_numeric_fields:
            value = getattr(self, field_name)

            if value is not None:
                _validate_numeric(value, field_name)

        if self.average_win is not None and self.average_win <= 0:
            raise ValueError("average_win must be positive")

        if self.largest_win is not None and self.largest_win <= 0:
            raise ValueError("largest_win must be positive")

        if self.average_loss is not None and self.average_loss >= 0:
            raise ValueError("average_loss must be negative")

        if self.largest_loss is not None and self.largest_loss >= 0:
            raise ValueError("largest_loss must be negative")

        if self.average_trade_duration is not None:
            if not isinstance(
                self.average_trade_duration,
                timedelta,
            ):
                raise TypeError(
                    "average_trade_duration must be a timedelta or None"
                )

            if self.average_trade_duration < timedelta(0):
                raise ValueError(
                    "average_trade_duration cannot be negative"
                )

        if self.total_trades == 0:
            optional_fields = (
                "average_win",
                "average_loss",
                "largest_win",
                "largest_loss",
                "expectancy",
                "average_trade_duration",
            )

            if any(
                getattr(self, field_name) is not None
                for field_name in optional_fields
            ):
                raise ValueError(
                    "Optional trade metrics must be None when "
                    "there are no trades"
                )

            if (
                self.max_consecutive_wins != 0
                or self.max_consecutive_losses != 0
            ):
                raise ValueError(
                    "Consecutive streaks must be zero when "
                    "there are no trades"
                )

        if self.winning_trades == 0:
            if self.average_win is not None or self.largest_win is not None:
                raise ValueError(
                    "Win metrics must be None when there are no winning trades"
                )

        if self.losing_trades == 0:
            if self.average_loss is not None or self.largest_loss is not None:
                raise ValueError(
                    "Loss metrics must be None when there are no losing trades"
                )


@dataclass(frozen=True)
class OpenPositionMetrics:
    has_open_position: bool

    side: PositionSide | None
    quantity: float | None
    entry_price: float | None
    current_price: float | None
    margin: float | None

    unrealized_pnl: float
    return_percentage: float | None

    def __post_init__(self) -> None:
        if not isinstance(self.has_open_position, bool):
            raise TypeError("has_open_position must be a bool")

        _validate_numeric(self.unrealized_pnl, "unrealized_pnl")

        position_fields = (
            "side",
            "quantity",
            "entry_price",
            "current_price",
            "margin",
        )

        if not self.has_open_position:
            if any(
                getattr(self, field_name) is not None
                for field_name in position_fields
            ):
                raise ValueError(
                    "Position fields must be None when "
                    "there is no open position"
                )

            if self.unrealized_pnl != 0:
                raise ValueError(
                    "unrealized_pnl must be zero when "
                    "there is no open position"
                )

            if self.return_percentage is not None:
                raise ValueError(
                    "return_percentage must be None when "
                    "there is no open position"
                )

            return

        if not isinstance(self.side, PositionSide):
            raise TypeError("side must be a PositionSide")

        positive_fields = (
            "quantity",
            "entry_price",
            "current_price",
            "margin",
        )

        for field_name in positive_fields:
            value = getattr(self, field_name)
            _validate_numeric(value, field_name)

            if value <= 0:
                raise ValueError(
                    f"{field_name} must be positive"
                )

        if self.return_percentage is None:
            raise ValueError(
                "return_percentage is required when "
                "there is an open position"
            )

        _validate_numeric(
            self.return_percentage,
            "return_percentage",
        )

        expected_return = self.unrealized_pnl / self.margin

        if not _is_finite(expected_return):
            raise ValueError(
                "Calculated return_percentage must be finite"
            )

        if not isclose(
            self.return_percentage,
            expected_return,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "return_percentage must equal "
                "unrealized_pnl / margin"
            )


@dataclass(frozen=True)
class AnalyticsResult:
    performance: PerformanceMetrics
    risk: RiskMetrics
    trades: TradeMetrics
    open_position: OpenPositionMetrics

    def __post_init__(self) -> None:
        expected_types = {
            "performance": PerformanceMetrics,
            "risk": RiskMetrics,
            "trades": TradeMetrics,
            "open_position": OpenPositionMetrics,
        }

        for field_name, expected_type in expected_types.items():
            value = getattr(self, field_name)

            if not isinstance(value, expected_type):
                raise TypeError(
                    f"{field_name} must be an instance of "
                    f"{expected_type.__name__}"
                )
