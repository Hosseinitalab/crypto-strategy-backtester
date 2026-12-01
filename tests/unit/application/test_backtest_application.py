
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

import pytest

from backtester.application.backtest_application import (
    BacktestApplication,
)
from backtester.application.engine_factory import EngineFactory
from backtester.application.market_data_service import MarketDataService
from backtester.application.models import BacktestRunResult
from backtester.application.runner import BacktestRunner
from backtester.application.stop_loss_config import (
    FixedPercentageStopLossConfig,
)
from backtester.application.strategy_config import (
    MovingAverageCrossoverConfig,
)
from backtester.data.models import MarketDataInfo, MarketDataRequest
from backtester.engine.config import BacktestConfig
from backtester.application.models import (
    BacktestConfiguration,
    BacktestRunResult,
)
from backtester.data.quality import DataQualityReport


class TestBacktestApplication:

    @pytest.fixture
    def market_data_service(self):
        return Mock(spec=MarketDataService)

    @pytest.fixture
    def application(self, market_data_service):
        return BacktestApplication(market_data_service)

    @pytest.fixture
    def market_data_request(self):
        return MarketDataRequest(
            symbol="BTCUSDT",
            exchange="Binance",
            timeframe="1h",
            start_time=datetime(
                2025, 1, 1, tzinfo=timezone.utc
            ),
            end_time=datetime(
                2025, 1, 2, tzinfo=timezone.utc
            ),
        )

    @pytest.fixture
    def strategy_config(self):
        return MovingAverageCrossoverConfig(
            fast_period=10,
            slow_period=20,
        )

    @pytest.fixture
    def stop_loss_config(self):
        return FixedPercentageStopLossConfig(
            stop_loss_percentage=0.02,
        )

    @pytest.fixture
    def backtest_config(self):
        return BacktestConfig(
            group_id="test-group",
            initial_balance=10_000,
        )

    def test_constructor_requires_market_data_service(self):
        with pytest.raises(
            TypeError,
            match="market_data_service must be a MarketDataService",
        ):
            BacktestApplication(market_data_service=None)

    @patch("backtester.application.backtest_application.BacktestRunner")
    @patch("backtester.application.backtest_application.EngineFactory.create")
    def test_run_uses_timeframe_duration(
        self,
        engine_factory_create,
        runner_class,
        application,
        market_data_service,
        market_data_request,
        strategy_config,
        stop_loss_config,
        backtest_config,
    ):
        bars = [Mock()]
        market_data_service.load.return_value = bars

        market_data_service.analyze_data_quality.return_value = (
            DataQualityReport(
                gap_count=0,
                missing_candles=0,
                irregular_intervals=0,
                total_bars=1,
                expected_candles=1,
                missing_start_candles=0,
                missing_end_candles=0,
            )
        )

        engine = Mock()
        engine_factory_create.return_value = engine

        expected_result = Mock(spec=BacktestRunResult)
        runner = runner_class.return_value
        runner.run.return_value = expected_result

        original_bar_duration = backtest_config.bar_duration

        result = application.run(
            market_data_request=market_data_request,
            strategy_config=strategy_config,
            stop_loss_config=stop_loss_config,
            backtest_config=backtest_config,
        )

        assert result is expected_result

        engine_factory_create.assert_called_once()

        effective_config = (
            engine_factory_create.call_args.kwargs["backtest_config"]
        )

        assert effective_config.bar_duration == timedelta(hours=1)
        assert effective_config is not backtest_config

        # The original frozen configuration remains unchanged.
        assert backtest_config.bar_duration == original_bar_duration

        engine_factory_create.assert_called_once_with(
            strategy_config=strategy_config,
            stop_loss_config=stop_loss_config,
            backtest_config=effective_config,
            market_data=MarketDataInfo(
                symbol="BTCUSDT",
                exchange="Binance",
                timeframe="1h",
                gap_count=0,
                missing_candles=0,
                irregular_intervals=0,
                total_bars=1,
            ),
        )

        runner_class.assert_called_once_with(engine)

        runner.run.assert_called_once()

        runner_call = runner.run.call_args

        assert runner_call.args[0] is bars

        configuration = runner_call.kwargs["configuration"]

        assert isinstance(configuration, BacktestConfiguration)
        assert configuration.market_data_request is market_data_request
        assert configuration.strategy_config is strategy_config
        assert configuration.stop_loss_config is stop_loss_config
        assert configuration.backtest_config is effective_config


    def test_run_rejects_invalid_market_data_request(
        self,
        application,
        market_data_service,
        strategy_config,
        stop_loss_config,
        backtest_config,
    ):
        with pytest.raises(
            TypeError,
            match="market_data_request must be a MarketDataRequest",
        ):
            application.run(
                market_data_request=None,
                strategy_config=strategy_config,
                stop_loss_config=stop_loss_config,
                backtest_config=backtest_config,
            )

        market_data_service.load.assert_not_called()

    def test_run_rejects_invalid_backtest_config(
        self,
        application,
        market_data_service,
        market_data_request,
        strategy_config,
        stop_loss_config,
    ):
        with pytest.raises(
            TypeError,
            match="backtest_config must be a BacktestConfig",
        ):
            application.run(
                market_data_request=market_data_request,
                strategy_config=strategy_config,
                stop_loss_config=stop_loss_config,
                backtest_config=None,
            )

        market_data_service.load.assert_not_called()

    def test_run_rejects_unsupported_timeframe(
        self,
        application,
        market_data_service,
        strategy_config,
        stop_loss_config,
        backtest_config,
    ):
        request = MarketDataRequest(
            symbol="BTCUSDT",
            exchange="Binance",
            timeframe="1M",
            start_time=datetime(
                2025, 1, 1, tzinfo=timezone.utc
            ),
            end_time=datetime(
                2025, 3, 1, tzinfo=timezone.utc
            ),
        )

        with pytest.raises(
            ValueError,
            match="Monthly timeframe",
        ):
            application.run(
                market_data_request=request,
                strategy_config=strategy_config,
                stop_loss_config=stop_loss_config,
                backtest_config=backtest_config,
            )

        market_data_service.load.assert_not_called()
