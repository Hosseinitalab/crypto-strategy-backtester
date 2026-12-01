from backtester.analytics.models import AnalyticsResult
from backtester.application.runner import BacktestRunner
from backtester.application.models import BacktestRunResult
from backtester.core.signals import PositionSide, SignalType



class TestBacktestRunnerIntegration:

    def test_runs_backtest_and_generates_analytics(
        self,
        engine_factory,
        make_bars,
        valid_backtest_configuration,
    ):
        engine, portfolio = engine_factory(
            signals={
                0: (
                    SignalType.ENTRY,
                    PositionSide.LONG,
                    95.0,
                    105.0,
                ),
            }
        )

        runner = BacktestRunner(engine=engine)

        result = runner.run(
            make_bars(
                highs=[101.0, 101.0, 106.0, 101.0],
            ),
            configuration=valid_backtest_configuration,
        )

        assert isinstance(result, BacktestRunResult)
        assert isinstance(result.analytics, AnalyticsResult)

        assert result.backtest.initial_balance == 10_000.0
        assert len(result.backtest.equity_curve) == 4

        assert len(result.backtest.trades) == 1
        assert portfolio.position is None

        assert result.analytics.performance.initial_balance == 10_000.0
        assert result.analytics.trades.total_trades == 1
        assert result.analytics.open_position.has_open_position is False