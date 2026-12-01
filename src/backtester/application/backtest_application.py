import logging
from dataclasses import replace

from backtester.application.engine_factory import EngineFactory
from backtester.application.market_data_service import MarketDataService
from backtester.application.models import (
    BacktestConfiguration,
    BacktestRunResult,
)
from backtester.application.runner import BacktestRunner
from backtester.application.timeframe_converter import TimeframeConverter
from backtester.data.models import MarketDataInfo, MarketDataRequest
from backtester.data.quality import DataQualityError
from backtester.engine.config import BacktestConfig
from backtester.persistence.history_store import BacktestHistoryStore


logger = logging.getLogger(__name__)


class BacktestApplication:
    """Coordinate market data loading and backtest execution."""

    def __init__(
        self,
        market_data_service: MarketDataService,
        history_store: BacktestHistoryStore | None = None,
    ) -> None:
        if not isinstance(market_data_service, MarketDataService):
            raise TypeError(
                "market_data_service must be a MarketDataService"
            )

        if (
            history_store is not None
            and not isinstance(history_store, BacktestHistoryStore)
        ):
            raise TypeError(
                "history_store must be a BacktestHistoryStore or None"
            )

        self._market_data_service = market_data_service
        self._history_store = history_store

    def run(
        self,
        market_data_request,
        strategy_config,
        stop_loss_config,
        backtest_config,
        progress_callback=None,
        cancel_event=None,
    ) -> BacktestRunResult:

        if not isinstance(market_data_request, MarketDataRequest):
            raise TypeError(
                "market_data_request must be a MarketDataRequest"
            )

        if not isinstance(backtest_config, BacktestConfig):
            raise TypeError(
                "backtest_config must be a BacktestConfig"
            )

        bar_duration = TimeframeConverter.to_duration(
            market_data_request.timeframe
        )

        effective_backtest_config = replace(
            backtest_config,
            bar_duration=bar_duration,
        )

        bars = self._market_data_service.load(
            market_data_request,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Backtest cancelled by user.")

        quality_report = self._market_data_service.analyze_data_quality(
            bars=bars,
            request=market_data_request,
        )

        if not quality_report.is_valid:
            raise DataQualityError(quality_report)

        market_data_info = MarketDataInfo(
            symbol=market_data_request.symbol,
            exchange=market_data_request.exchange,
            timeframe=market_data_request.timeframe,
            gap_count=quality_report.gap_count,
            missing_candles=quality_report.missing_candles,
            irregular_intervals=quality_report.irregular_intervals,
            total_bars=quality_report.total_bars,
        )

        engine = EngineFactory.create(
            strategy_config=strategy_config,
            stop_loss_config=stop_loss_config,
            backtest_config=effective_backtest_config,
            market_data=market_data_info,
        )

        configuration = BacktestConfiguration(
            market_data_request=market_data_request,
            strategy_config=strategy_config,
            stop_loss_config=stop_loss_config,
            backtest_config=effective_backtest_config,
        )

        runner = BacktestRunner(engine)

        result = runner.run(
            bars,
            configuration=configuration,
            cancel_event=cancel_event,
        )

        if self._history_store is not None:
            try:
                self._history_store.save(result)
            except Exception:
                logger.exception(
                    "Failed to save backtest result to history."
                )

        return result
