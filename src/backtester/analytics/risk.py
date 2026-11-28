
from datetime import timedelta
from math import hypot, isfinite
from statistics import mean, pstdev
from numbers import Real

from backtester.analytics.models import RiskMetrics
from backtester.portfolio.models import EquityPoint


class RiskAnalyzer:
    """Calculate risk metrics from an equity curve."""

    def __init__(self, bar_duration: timedelta) -> None:
        if not isinstance(bar_duration, timedelta):
            raise TypeError("bar_duration must be a timedelta")

        bar_seconds = bar_duration.total_seconds()

        if not isfinite(bar_seconds):
            raise ValueError("bar_duration must be finite")

        if bar_seconds <= 0:
            raise ValueError("bar_duration must be positive")

        self.bar_duration = bar_duration

    def _validate_equity_curve(
        self,
        equity_curve: tuple[EquityPoint, ...],
    ) -> None:
        if not isinstance(equity_curve, tuple):
            raise TypeError("equity_curve must be a tuple")

        if not equity_curve:
            raise ValueError("equity_curve cannot be empty")

        if any(
            not isinstance(point, EquityPoint)
            for point in equity_curve
        ):
            raise TypeError(
                "equity_curve must contain only EquityPoint instances"
            )

        for previous, current in zip(
            equity_curve,
            equity_curve[1:],
        ):
            if current.timestamp <= previous.timestamp:
                raise ValueError(
                    "equity_curve timestamps must be strictly increasing"
                )

    def _validate_returns(
        self,
        periodic_returns: tuple[float, ...],
        risk_free_rate: float,
    ) -> None:
        if not isinstance(periodic_returns, tuple):
            raise TypeError(
                "periodic_returns must be a tuple"
            )

        for value in periodic_returns:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    "periodic_returns must contain real numbers"
                )

            if not isfinite(value):
                raise ValueError(
                    "periodic_returns must contain finite values"
                )

        if isinstance(risk_free_rate, bool) or not isinstance(
            risk_free_rate,
            Real,
        ):
            raise TypeError(
                "risk_free_rate must be a real number"
            )

        if not isfinite(risk_free_rate):
            raise ValueError(
                "risk_free_rate must be finite"
            )

    def analyze_drawdown(
        self,
        equity_curve: tuple[EquityPoint, ...],
    ) -> RiskMetrics:

        self._validate_equity_curve(equity_curve)

        peak_equity = equity_curve[0].equity
        max_drawdown = 0.0
        max_drawdown_amount = 0.0

        current_drawdown_start = None
        max_drawdown_duration = timedelta(0)

        for point in equity_curve:
            current_equity = point.equity

            if current_equity >= peak_equity:
                # The previous drawdown has recovered.
                if current_drawdown_start is not None:
                    duration = (
                        point.timestamp - current_drawdown_start
                    )

                    if duration > max_drawdown_duration:
                        max_drawdown_duration = duration

                    current_drawdown_start = None

                peak_equity = current_equity
                continue

            # Equity is below its previous peak.
            if current_drawdown_start is None:
                current_drawdown_start = point.timestamp

            drawdown_amount = peak_equity - current_equity

            if not isfinite(drawdown_amount):
                raise ValueError(
                    "Calculated drawdown amount must be finite"
                )

            max_drawdown_amount = max(
                max_drawdown_amount,
                drawdown_amount,
            )

            if peak_equity <= 0:
                raise ValueError(
                    "Percentage drawdown cannot be calculated "
                    "when peak equity is not positive"
                )

            drawdown = drawdown_amount / peak_equity

            if not isfinite(drawdown):
                raise ValueError(
                    "Calculated drawdown must be finite"
                )

            max_drawdown = max(max_drawdown, drawdown)

        # An unrecovered drawdown extends to the last equity point.
        if current_drawdown_start is not None:
            duration = (
                equity_curve[-1].timestamp
                - current_drawdown_start
            )

            if duration > max_drawdown_duration:
                max_drawdown_duration = duration

        return RiskMetrics(
            max_drawdown=max_drawdown,
            max_drawdown_amount=max_drawdown_amount,
            max_drawdown_duration=max_drawdown_duration,
            sharpe_ratio=None,
            sortino_ratio=None,
        )

    def _calculate_periodic_returns(
        self,
        equity_curve: tuple[EquityPoint, ...],
    ) -> tuple[float, ...] | None:

        self._validate_equity_curve(equity_curve)

        if len(equity_curve) < 2:
            return None
        
        returns = []

        for previous, current in zip(
            equity_curve,
            equity_curve[1:],
        ):
            if previous.equity <= 0:
                return None

            periodic_return = (
                current.equity / previous.equity
            ) - 1.0

            if not isfinite(periodic_return):
                raise ValueError(
                    "Calculated periodic return must be finite"
                )

            returns.append(periodic_return)

        return tuple(returns)

    def _calculate_periods_per_year(self) -> float:
        seconds_per_year = 365 * 24 * 60 * 60
        bar_seconds = self.bar_duration.total_seconds()

        periods_per_year = seconds_per_year / bar_seconds

        if not isfinite(periods_per_year):
            raise ValueError(
                "Calculated periods per year must be finite"
            )
        
        if periods_per_year <= 0:
            raise ValueError(
                "Calculated periods per year must be positive"
            )

        return periods_per_year

    def _calculate_sharpe_ratio(
        self,
        periodic_returns: tuple[float, ...],
        risk_free_rate: float = 0.0,
    ) -> float | None:

        self._validate_returns(
            periodic_returns,
            risk_free_rate,
        )

        if len(periodic_returns) < 2:
            return None

        try:
            average_return = mean(periodic_returns)

            if not isfinite(average_return):
                raise ValueError(
                    "Average return must be finite"
                )

            standard_deviation = pstdev(periodic_returns)

            if not isfinite(standard_deviation):
                raise ValueError(
                    "Standard deviation must be finite"
                )

            if standard_deviation == 0:
                return None

            annualization_factor = (
                self._calculate_periods_per_year() ** 0.5
            )

            if not isfinite(annualization_factor):
                raise ValueError(
                    "Annualization factor must be finite"
                )

            sharpe_ratio = (
                (average_return - risk_free_rate)
                / standard_deviation
            ) * annualization_factor

        except (OverflowError, ZeroDivisionError):
            raise ValueError(
                "Sharpe ratio calculation exceeded numeric limits"
            ) from None

        if not isfinite(sharpe_ratio):
            raise ValueError(
                "Calculated Sharpe ratio must be finite"
            )

        return sharpe_ratio

    def _calculate_sortino_ratio(
        self,
        periodic_returns: tuple[float, ...],
        risk_free_rate: float = 0.0,
    ) -> float | None:

        self._validate_returns(
            periodic_returns,
            risk_free_rate,
        )
        
        if len(periodic_returns) < 2:
            return None

        try:
            average_return = mean(periodic_returns)

            if not isfinite(average_return):
                raise ValueError(
                    "Average return must be finite"
                )

            downside_returns = [
                min(value - risk_free_rate, 0.0)
                for value in periodic_returns
            ]

            downside_deviation = (
                hypot(*downside_returns) / len(periodic_returns) ** 0.5
            )

            if not isfinite(downside_deviation):
                raise ValueError(
                    "Downside deviation must be finite"
                )

            if downside_deviation == 0:
                return None

            annualization_factor = (
                self._calculate_periods_per_year() ** 0.5
            )

            if not isfinite(annualization_factor):
                raise ValueError(
                    "Annualization factor must be finite"
                )

            sortino_ratio = (
                (average_return - risk_free_rate)
                / downside_deviation
            ) * annualization_factor

        except (OverflowError, ZeroDivisionError):
            raise ValueError(
                "Sortino ratio calculation exceeded numeric limits"
            ) from None

        if not isfinite(sortino_ratio):
            raise ValueError(
                "Calculated Sortino ratio must be finite"
            )

        return sortino_ratio

    def analyze(
        self,
        equity_curve: tuple[EquityPoint, ...],
    ) -> RiskMetrics:
        """Calculate all risk metrics from an equity curve."""

        drawdown_metrics = self.analyze_drawdown(
            equity_curve
        )

        periodic_returns = self._calculate_periodic_returns(
            equity_curve
        )

        if periodic_returns is None:
            sharpe_ratio = None
            sortino_ratio = None
        else:
            sharpe_ratio = self._calculate_sharpe_ratio(
                periodic_returns
            )

            sortino_ratio = self._calculate_sortino_ratio(
                periodic_returns
            )

        return RiskMetrics(
            max_drawdown=drawdown_metrics.max_drawdown,
            max_drawdown_amount=(
                drawdown_metrics.max_drawdown_amount
            ),
            max_drawdown_duration=(
                drawdown_metrics.max_drawdown_duration
            ),
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
        )
