from pathlib import Path
from threading import Event

from PyQt6.QtCore import QObject, pyqtSignal

from backtester.application.backtest_application import BacktestApplication
from backtester.application.market_data_service import MarketDataService
from backtester.data.cache.market_data_cache import MarketDataCache
from backtester.data.providers.binance import BinanceDataProvider
from backtester.data.quality import DataQualityError
from backtester.persistence.history_store import BacktestHistoryStore


class BacktestWorker(QObject):

    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    finished = pyqtSignal()
    progress = pyqtSignal(int, object)
    cancelled = pyqtSignal()
    data_quality_failed = pyqtSignal(object)

    def __init__(
        self,
        provider,
        market_data_request,
        strategy_config,
        stop_loss_config,
        backtest_config,
        history_store: BacktestHistoryStore,
    ) -> None:
        super().__init__()

        self._provider = provider
        self._market_data_request = market_data_request
        self._strategy_config = strategy_config
        self._stop_loss_config = stop_loss_config
        self._backtest_config = backtest_config
        self._cancel_event = Event()
        self._history_store = history_store

    def run(self) -> None:
        result = None

        try:

            cache = None

            if isinstance(self._provider, BinanceDataProvider):
                cache_path = (
                    Path.home()
                    / ".digital_currency"
                    / "cache"
                    / "market_data.sqlite3"
                )

                cache = MarketDataCache(cache_path)

            market_data_service = MarketDataService(
                provider=self._provider,
                cache=cache,
            )

            application = BacktestApplication(
                market_data_service=market_data_service,
                history_store=self._history_store,
            )

            result = application.run(
                market_data_request=self._market_data_request,
                strategy_config=self._strategy_config,
                stop_loss_config=self._stop_loss_config,
                backtest_config=self._backtest_config,
                progress_callback=self.progress.emit,
                cancel_event=self._cancel_event,
            )

        except DataQualityError as error:
            self.data_quality_failed.emit(error.report)

        except InterruptedError:
            self.cancelled.emit()

        except Exception as error:
            self.failed.emit(str(error))

        finally:
            try:
                close = getattr(self._provider, "close", None)

                if callable(close):
                    close()

            except Exception as error:
                result = None
                self.failed.emit(
                    f"Failed to close data provider: {error}"
                )

            finally:
                if result is not None:
                    self.completed.emit(result)

                self.finished.emit()

    def cancel(self) -> None:
        self._cancel_event.set()
