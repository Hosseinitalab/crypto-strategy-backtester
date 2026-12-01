
from datetime import datetime, timezone

import pytest

from backtester.application.models import BacktestConfiguration
from backtester.application.strategy_config import (
    MovingAverageCrossoverConfig,
)
from backtester.application.stop_loss_config import (
    FixedPercentageStopLossConfig,
)
from backtester.data.models import MarketDataRequest
from backtester.engine.config import BacktestConfig


@pytest.fixture
def valid_backtest_configuration():
    return BacktestConfiguration(
        market_data_request=MarketDataRequest(
            symbol="BTCUSDT",
            exchange="Binance",
            timeframe="1h",
            start_time=datetime(
                2026, 1, 1, tzinfo=timezone.utc
            ),
            end_time=datetime(
                2026, 1, 2, tzinfo=timezone.utc
            ),
        ),
        strategy_config=MovingAverageCrossoverConfig(
            fast_period=10,
            slow_period=20,
            source="close",
        ),
        stop_loss_config=FixedPercentageStopLossConfig(
            stop_loss_percentage=0.02,
        ),
        backtest_config=BacktestConfig(
            group_id="test-group",
            initial_balance=10_000,
        ),
    )
