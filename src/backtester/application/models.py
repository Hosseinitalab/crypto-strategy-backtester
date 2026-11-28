from dataclasses import dataclass

from backtester.analytics.models import AnalyticsResult
from backtester.engine.models import BacktestResult


@dataclass(frozen=True)
class BacktestRunResult:
    backtest: BacktestResult
    analytics: AnalyticsResult

    def __post_init__(self) -> None:

        if not isinstance(self.backtest, BacktestResult):
            raise TypeError(
                "backtest must be a BacktestResult"
            )

        if not isinstance(self.analytics, AnalyticsResult):
            raise TypeError(
                "analytics must be an AnalyticsResult"
            )