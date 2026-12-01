
from unittest.mock import Mock

import pytest

from backtester.analytics.analyzer import AnalyticsAnalyzer
from backtester.application.runner import BacktestRunner
from backtester.application.models import BacktestRunResult
from backtester.engine.engine import BacktestingEngine


class TestBacktestRunner:

    @pytest.fixture
    def engine(self):
        return Mock(spec=BacktestingEngine)

    @pytest.fixture
    def analytics_analyzer(self):
        return Mock(spec=AnalyticsAnalyzer)

    @pytest.fixture
    def runner(self, engine, analytics_analyzer):
        return BacktestRunner(
            engine=engine,
            analytics_analyzer=analytics_analyzer,
        )

    def test_constructor_requires_backtesting_engine(self):
        with pytest.raises(
            TypeError,
            match="engine must be a BacktestingEngine",
        ):
            BacktestRunner(engine=None)

    def test_constructor_requires_valid_analytics_analyzer(
        self,
        engine,
    ):
        with pytest.raises(
            TypeError,
            match="analytics_analyzer must be an AnalyticsAnalyzer",
        ):
            BacktestRunner(
                engine=engine,
                analytics_analyzer="invalid",
            )

    def test_run_returns_backtest_run_result(
        self,
        runner,
        engine,
        analytics_analyzer,
        valid_backtest_result,
        valid_analytics_result,
        valid_backtest_configuration,
    ):
        engine.run.return_value = valid_backtest_result
        analytics_analyzer.analyze.return_value = (
            valid_analytics_result
        )

        bars = []

        result = runner.run(
            bars,
            configuration=valid_backtest_configuration,
        )

        assert isinstance(result, BacktestRunResult)
        assert result.backtest is valid_backtest_result
        assert result.analytics is valid_analytics_result
        assert result.configuration is valid_backtest_configuration

        engine.run.assert_called_once_with(
            bars,
            cancel_event=None,
        )

        analytics_analyzer.analyze.assert_called_once_with(
            valid_backtest_result
        )

    def test_run_propagates_engine_exception(
        self,
        runner,
        engine,
        analytics_analyzer,
        valid_backtest_configuration,
    ):
        engine.run.side_effect = RuntimeError("Engine failed")

        with pytest.raises(RuntimeError, match="Engine failed"):
            runner.run(
                [],
                configuration=valid_backtest_configuration,
            )

        analytics_analyzer.analyze.assert_not_called()

    def test_run_propagates_analytics_exception(
        self,
        runner,
        engine,
        analytics_analyzer,
        valid_backtest_result,
        valid_backtest_configuration,
    ):
        engine.run.return_value = valid_backtest_result
        analytics_analyzer.analyze.side_effect = RuntimeError(
            "Analytics failed"
        )

        with pytest.raises(RuntimeError, match="Analytics failed"):
            runner.run(
                [],
                configuration=valid_backtest_configuration,
            )

        engine.run.assert_called_once_with(
            [],
            cancel_event=None,
        )

        analytics_analyzer.analyze.assert_called_once_with(
            valid_backtest_result
        )
