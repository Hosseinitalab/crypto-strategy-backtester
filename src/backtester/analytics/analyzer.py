from backtester.analytics.models import AnalyticsResult
from backtester.analytics.performance import PerformanceAnalyzer
from backtester.analytics.risk import RiskAnalyzer
from backtester.analytics.trade import TradeAnalyzer
from backtester.analytics.position import PositionAnalyzer
from backtester.engine.models import BacktestResult


class AnalyticsAnalyzer:

    def __init__(self) -> None:
        self._performance_analyzer = PerformanceAnalyzer()
        self._trade_analyzer = TradeAnalyzer()
        self._position_analyzer = PositionAnalyzer()

    def analyze(
        self,
        result: BacktestResult,
    ) -> AnalyticsResult:

        if not isinstance(result, BacktestResult):
            raise TypeError("result must be a BacktestResult")

        performance_metrics = (
            self._performance_analyzer.analyze(result)
        )

        risk_analyzer = RiskAnalyzer(
            bar_duration=result.metadata.config.bar_duration
        )

        risk_metrics = risk_analyzer.analyze(
            result.equity_curve
        )

        trade_metrics = self._trade_analyzer.analyze(
            result.trades
        )

        open_position_metrics = self._position_analyzer.analyze(
            result.final_position,
            (
                result.final_price
                if result.final_position is not None
                else None
            ),
        )

        return AnalyticsResult(
            performance=performance_metrics,
            risk=risk_metrics,
            trades=trade_metrics,
            open_position=open_position_metrics,
        )
    