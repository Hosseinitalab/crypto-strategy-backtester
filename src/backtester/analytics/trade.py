from math import isfinite
from numbers import Real
from datetime import timedelta

from backtester.analytics.models import TradeMetrics
from backtester.portfolio.models import Trade


class TradeAnalyzer:
    """Calculate trade-related performance metrics."""

    def _validate_trades(
        self,
        trades: tuple[Trade, ...],
    ) -> None:
        if not isinstance(trades, tuple):
            raise TypeError("trades must be a tuple")

        if any(
            not isinstance(trade, Trade)
            for trade in trades
        ):
            raise TypeError(
                "trades must contain only Trade instances"
            )

    def analyze(self, trades: tuple[Trade, ...]) -> TradeMetrics:
        self._validate_trades(trades)

        pnls = self._extract_net_pnls(trades)

        (
            total_trades,
            winning_trades,
            losing_trades,
            breakeven_trades,
        ) = self._calculate_trade_counts(pnls)

        return TradeMetrics(
            total_trades=total_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            breakeven_trades=breakeven_trades,
            win_rate=self._calculate_win_rate(
                winning_trades,
                total_trades,
            ),
            average_win=self._calculate_average_win(pnls),
            average_loss=self._calculate_average_loss(pnls),
            largest_win=self._calculate_largest_win(pnls),
            largest_loss=self._calculate_largest_loss(pnls),
            expectancy=self._calculate_expectancy(pnls),
            average_trade_duration=self._calculate_average_trade_duration(
                trades
            ),
            max_consecutive_wins=self._calculate_max_consecutive_wins(pnls),
            max_consecutive_losses=self._calculate_max_consecutive_losses(pnls),
        )

    def _calculate_trade_counts(
        self,
        pnls: tuple[float, ...],
    ) -> tuple[int, int, int, int]:

        total_trades = len(pnls)
        winning_trades = sum(pnl > 0 for pnl in pnls)
        losing_trades = sum(pnl < 0 for pnl in pnls)
        breakeven_trades = sum(pnl == 0 for pnl in pnls)

        return (
            total_trades,
            winning_trades,
            losing_trades,
            breakeven_trades,
        )

    def _calculate_win_rate(
        self,
        winning_trades: int,
        total_trades: int,
    ) -> float:

        if total_trades == 0:
            return 0.0

        return winning_trades / total_trades
    
    def _calculate_average_win(
        self,
        pnls: tuple[float, ...],
    ) -> float | None:

        winning_pnls = [
            pnl for pnl in pnls if pnl > 0
        ]

        if not winning_pnls:
            return None

        average = sum(
            pnl / len(winning_pnls)
            for pnl in winning_pnls
        )

        self._validate_finite_result(average, "average_win")

        return average

    def _calculate_average_loss(
        self,
        pnls: tuple[float, ...],
    ) -> float | None:

        losing_pnls = [
            pnl for pnl in pnls if pnl < 0
        ]

        if not losing_pnls:
            return None

        average = sum(
            pnl / len(losing_pnls)
            for pnl in losing_pnls
        )

        self._validate_finite_result(average, "average_loss")

        return average

    def _calculate_largest_win(
        self,
        pnls: tuple[float, ...],
    ) -> float | None:

        winning_pnls = [
            pnl for pnl in pnls if pnl > 0
        ]

        if not winning_pnls:
            return None

        largest_win = max(winning_pnls)

        self._validate_finite_result(largest_win, "largest_win")

        return largest_win

    def _calculate_largest_loss(
        self,
        pnls: tuple[float, ...],
    ) -> float | None:

        losing_pnls = [
            pnl for pnl in pnls if pnl < 0
        ]

        if not losing_pnls:
            return None

        largest_loss = min(losing_pnls)

        self._validate_finite_result(largest_loss, "largest_loss")

        return largest_loss

    def _calculate_expectancy(
        self,
        pnls: tuple[float, ...],
    ) -> float | None:

        if not pnls:
            return None

        expectancy = sum(
            pnl / len(pnls)
            for pnl in pnls
        )

        self._validate_finite_result(expectancy, "expectancy")

        return expectancy

    def _calculate_average_trade_duration(
        self,
        trades: tuple[Trade, ...],
    ) -> timedelta | None:

        if not trades:
            return None

        total_microseconds = sum(
            (
                trade.duration.days * 86_400
                + trade.duration.seconds
            ) * 1_000_000
            + trade.duration.microseconds
            for trade in trades
        )

        quotient, remainder = divmod(
            total_microseconds,
            len(trades),
        )

        # Round to the nearest microsecond (ties to even).
        if (
            2 * remainder > len(trades)
            or (
                2 * remainder == len(trades)
                and quotient % 2 == 1
            )
        ):
            quotient += 1

        return timedelta(microseconds=quotient)

    def _calculate_max_consecutive_wins(
        self,
        pnls: tuple[float, ...],
    ) -> int:

        max_streak = 0
        current_streak = 0

        for pnl in pnls:
            if pnl > 0:
                current_streak += 1
                max_streak = max(max_streak, current_streak)
            else:
                current_streak = 0

        return max_streak

    def _calculate_max_consecutive_losses(
        self,
        pnls: tuple[float, ...],
    ) -> int:

        max_streak = 0
        current_streak = 0

        for pnl in pnls:
            if pnl < 0:
                current_streak += 1
                max_streak = max(max_streak, current_streak)
            else:
                current_streak = 0

        return max_streak

    @staticmethod
    def _validate_finite_result(
        value: Real,
        field_name: str,
    ) -> None:

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"{field_name} must be a real number"
            )

        try:
            finite = isfinite(value)
        except OverflowError:
            finite = False

        if not finite:
            raise ValueError(
                f"{field_name} must be finite"
            )

    @staticmethod
    def _extract_net_pnls(
        trades: tuple[Trade, ...],
    ) -> tuple[float, ...]:

        return tuple(
            trade.net_pnl
            for trade in trades
        )
