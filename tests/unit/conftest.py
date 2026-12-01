
import pytest
from datetime import datetime, timezone, timedelta

from backtester.core.signals import PositionSide
from backtester.data.models import MarketDataInfo
from backtester.engine.config import BacktestConfig
from backtester.engine.models import BacktestMetadata, BacktestResult
from uuid import uuid4
from backtester.portfolio.models import (
    EquityPoint,
    Trade,
    ExitReason,
)
from backtester.analytics.models import (
    AnalyticsResult,
    PerformanceMetrics,
    RiskMetrics,
    TradeMetrics,
    OpenPositionMetrics,
)

from backtester.data.models import MarketDataRequest
from backtester.application.models import BacktestConfiguration
from backtester.application.strategy_config import (
    MovingAverageCrossoverConfig,
)
from backtester.application.stop_loss_config import (
    FixedPercentageStopLossConfig,
)


@pytest.fixture
def valid_trade():
    entry_timestamp = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )
    exit_timestamp = datetime(
        2026, 1, 1, 1, tzinfo=timezone.utc
    )

    return Trade(
        trade_id=uuid4(),
        side=PositionSide.LONG,
        quantity=1.0,
        entry_price=100.0,
        exit_price=110.0,
        entry_timestamp=entry_timestamp,
        exit_timestamp=exit_timestamp,
        entry_signal_timestamp=entry_timestamp,
        exit_signal_timestamp=exit_timestamp,
        exit_reason=ExitReason.STRATEGY_SIGNAL,
        initial_stop_loss=90.0,
        initial_take_profit=120.0,
        entry_requested_price=100.0,
        exit_requested_price=110.0,
        entry_slippage=0.0,
        exit_slippage=0.0,
        entry_commission=0.1,
        exit_commission=0.11,
        leverage=1.0,
        margin=100.0,
        mae=0.0,
        mfe=10.0,
    )

@pytest.fixture
def valid_equity_point():
    return EquityPoint(
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        balance=10_000.0,
        equity=10_000.0,
        used_margin=0.0,
        free_margin=10_000.0,
        unrealized_pnl=0.0,
    )

@pytest.fixture
def valid_market_data():
    return MarketDataInfo(
        symbol="BTCUSDT",
        exchange="Binance",
        timeframe="1h",
    )

@pytest.fixture
def valid_backtest_config():
    return BacktestConfig(
        group_id="BTCUSDT_1h",
    )

@pytest.fixture
def valid_backtest_metadata(valid_market_data, valid_backtest_config):
    return BacktestMetadata.create(
        strategy_name="RSIThresholdCrossoverStrategy",
        strategy_parameters=(
            ("oversold_level", 30.0),
            ("overbought_level", 70.0),
        ),
        indicator_configurations=(
            ("rsi", (("period", 14),)),
        ),
        market_data=valid_market_data,
        config=valid_backtest_config,
        data_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        data_end_time=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )

@pytest.fixture
def valid_backtest_result(
    valid_trade,
    valid_equity_point,
    valid_backtest_metadata,
):
    return BacktestResult(
        initial_balance=10_000.0,
        final_balance=10_009.79,
        final_equity=10_009.79,
        trades=(valid_trade,),
        equity_curve=(valid_equity_point,),
        unfilled_orders=(),
        metadata=valid_backtest_metadata,
        final_position=None,
        final_price=100.0,
    )

@pytest.fixture
def valid_analytics_result():
    return AnalyticsResult(
        performance=PerformanceMetrics(
            initial_balance=10_000.0,
            final_balance=10_009.79,
            final_equity=10_009.79,
            net_profit=9.79,
            total_return=0.000979,
            gross_profit=10.0,
            gross_loss=0.0,
            profit_factor=None,
            closed_trade_net_profit=9.79,
        ),
        risk=RiskMetrics(
            max_drawdown=0.0,
            max_drawdown_amount=0.0,
            max_drawdown_duration=timedelta(0),
            sharpe_ratio=None,
            sortino_ratio=None,
        ),
        trades=TradeMetrics(
            total_trades=1,
            winning_trades=1,
            losing_trades=0,
            breakeven_trades=0,
            win_rate=1.0,
            average_win=9.79,
            average_loss=None,
            largest_win=9.79,
            largest_loss=None,
            expectancy=9.79,
            average_trade_duration=timedelta(hours=1),
            max_consecutive_wins=1,
            max_consecutive_losses=0,
        ),
        open_position=OpenPositionMetrics(
            has_open_position=False,
            side=None,
            quantity=None,
            entry_price=None,
            current_price=None,
            margin=None,
            unrealized_pnl=0.0,
            return_percentage=None,
        ),
    )
