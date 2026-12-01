
from datetime import datetime, timezone

from backtester.analytics.models import AnalyticsResult
from backtester.application.backtest_application import (
    BacktestApplication,
)
from backtester.application.market_data_service import MarketDataService
from backtester.application.stop_loss_config import (
    FixedPercentageStopLossConfig,
)
from backtester.application.strategy_config import (
    MovingAverageCrossoverConfig,
)
from backtester.application.models import BacktestRunResult
from backtester.data.models import MarketDataRequest
from backtester.data.providers.base import BaseDataProvider
from backtester.engine.config import BacktestConfig


class StaticDataProvider(BaseDataProvider):
    """Provide predefined market data for integration testing."""

    def __init__(self, bars):
        self.bars = bars
        self.last_request = None

    def fetch(
        self,
        request,
        progress_callback=None,
        cancel_event=None,
    ):
        self.last_request = request

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Market data loading cancelled.")

        if progress_callback is not None:
            progress_callback(100, "Market data loaded")

        return self.bars


class TestBacktestApplicationIntegration:

    def test_runs_complete_backtest_application(
        self,
        make_bars,
    ):
        closes = [
            10.0,
            9.0,
            8.0,
            12.0,
            13.0,
            12.0,
            11.0,
            7.0,
            6.0,
        ]

        bars = make_bars(
            count=len(closes),
            opens=closes,
            highs=[price + 0.5 for price in closes],
            lows=[price - 0.5 for price in closes],
            closes=closes,
        )

        provider = StaticDataProvider(bars)

        market_data_service = MarketDataService(
            provider=provider
        )

        application = BacktestApplication(
            market_data_service=market_data_service
        )

        market_data_request = MarketDataRequest(
            symbol="BTCUSDT",
            exchange="Binance",
            timeframe="1h",
            start_time=datetime(
                2026, 1, 1, tzinfo=timezone.utc
            ),
            end_time=datetime(
                2026, 1, 1, 9, tzinfo=timezone.utc
            ),
        )

        strategy_config = MovingAverageCrossoverConfig(
            fast_period=2,
            slow_period=3,
            source="close",
        )

        stop_loss_config = FixedPercentageStopLossConfig(
            stop_loss_percentage=0.9,
        )

        backtest_config = BacktestConfig(
            initial_balance=10_000.0,
            long_leverage=1.0,
            short_leverage=1.0,
            risk_percentage=0.01,
            commission_rate=0.001,
            slippage_rate=0.001,
            group_id="BTCUSDT_1h",
        )

        result = application.run(
            market_data_request=market_data_request,
            strategy_config=strategy_config,
            stop_loss_config=stop_loss_config,
            backtest_config=backtest_config,
        )

        # Application result
        assert isinstance(result, BacktestRunResult)
        assert isinstance(result.analytics, AnalyticsResult)

        # Market data loading
        assert provider.last_request is market_data_request

        # Backtest results
        assert result.backtest.initial_balance == 10_000.0
        assert len(result.backtest.equity_curve) == len(bars)
        assert len(result.backtest.trades) == 1

        # Closed trade
        trade = result.backtest.trades[0]

        assert trade.net_pnl != 0
        assert trade.entry_timestamp is not None
        assert trade.exit_timestamp is not None

        # Final open position
        assert result.backtest.final_position is not None
        assert result.backtest.final_position.side.value == "short"

        # Analytics results
        assert result.analytics.performance.initial_balance == 10_000.0
        assert result.analytics.trades.total_trades == 1
        assert result.analytics.open_position.has_open_position is True
