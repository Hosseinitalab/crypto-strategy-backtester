
from collections.abc import Iterable

from backtester.analytics.analyzer import AnalyticsAnalyzer
from backtester.data.models import Bar
from backtester.engine.engine import BacktestingEngine
from backtester.application.models import (
    BacktestConfiguration,
    BacktestRunResult,
)


class BacktestRunner:

    def __init__(
        self,
        engine: BacktestingEngine,
        analytics_analyzer: AnalyticsAnalyzer | None = None,
    ) -> None:

        if not isinstance(engine, BacktestingEngine):
            raise TypeError(
                "engine must be a BacktestingEngine"
            )

        if analytics_analyzer is None:
            analytics_analyzer = AnalyticsAnalyzer()

        if not isinstance(analytics_analyzer, AnalyticsAnalyzer):
            raise TypeError(
                "analytics_analyzer must be an AnalyticsAnalyzer"
            )

        self._engine = engine
        self._analytics_analyzer = analytics_analyzer

    def run(
        self,
        bars: Iterable[Bar],
        configuration: BacktestConfiguration,
        cancel_event=None,
    ) -> BacktestRunResult:

        if not isinstance(configuration, BacktestConfiguration):
            raise TypeError(
                "configuration must be a BacktestConfiguration"
            )

        backtest_result = self._engine.run(
            bars,
            cancel_event=cancel_event,
        )

        analytics_result = self._analytics_analyzer.analyze(
            backtest_result
        )

        return BacktestRunResult(
            backtest=backtest_result,
            analytics=analytics_result,
            configuration=configuration,
        )
