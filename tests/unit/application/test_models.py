
import pytest

from backtester.application.models import BacktestRunResult
from backtester.analytics.models import (
    AnalyticsResult,
    PerformanceMetrics,
    RiskMetrics,
    TradeMetrics,
    OpenPositionMetrics,
)
from backtester.engine.models import BacktestResult


class TestBacktestRunResult:

    def test_valid_construction(
        self,
        valid_backtest_result,
        valid_analytics_result,
        valid_backtest_configuration,
    ):
        result = BacktestRunResult(
            backtest=valid_backtest_result,
            analytics=valid_analytics_result,
            configuration=valid_backtest_configuration,
        )

        assert result.backtest is valid_backtest_result
        assert result.analytics is valid_analytics_result
        assert result.configuration is valid_backtest_configuration

    def test_backtest_must_be_backtest_result(
        self,
        valid_analytics_result,
        valid_backtest_configuration,
    ):
        with pytest.raises(
            TypeError,
            match="backtest must be a BacktestResult",
        ):
            BacktestRunResult(
                backtest=None,
                analytics=valid_analytics_result,
                configuration=valid_backtest_configuration,
            )

    def test_analytics_must_be_analytics_result(
        self,
        valid_backtest_result,
        valid_backtest_configuration,
    ):
        with pytest.raises(
            TypeError,
            match="analytics must be an AnalyticsResult",
        ):
            BacktestRunResult(
                backtest=valid_backtest_result,
                analytics=None,
                configuration=valid_backtest_configuration,
            )

    def test_result_is_immutable(
        self,
        valid_backtest_result,
        valid_analytics_result,
        valid_backtest_configuration,
    ):
        result = BacktestRunResult(
            backtest=valid_backtest_result,
            analytics=valid_analytics_result,
            configuration=valid_backtest_configuration,
        )

        with pytest.raises(AttributeError):
            result.backtest = None
