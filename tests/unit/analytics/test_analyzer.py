import pytest
from datetime import datetime, timezone

from backtester.analytics.analyzer import AnalyticsAnalyzer
from backtester.analytics.models import AnalyticsResult
from backtester.core.signals import PositionSide
from backtester.engine.models import BacktestMetadata, BacktestResult
from backtester.portfolio.models import EquityPoint, Trade
from backtester.data.models import MarketDataInfo
from backtester.engine.config import BacktestConfig



@pytest.fixture
def valid_equity_curve():
    return (
        EquityPoint(
            timestamp=datetime(
                2026, 1, 1, tzinfo=timezone.utc
            ),
            balance=10_000.0,
            equity=10_000.0,
            used_margin=0.0,
            free_margin=10_000.0,
            unrealized_pnl=0.0,
        ),
        EquityPoint(
            timestamp=datetime(
                2026, 1, 1, 1, tzinfo=timezone.utc
            ),
            balance=10_000.0,
            equity=10_100.0,
            used_margin=0.0,
            free_margin=10_100.0,
            unrealized_pnl=100.0,
        ),
    )


@pytest.fixture
def valid_metadata():
    config = BacktestConfig(group_id="BTCUSDT_1h")

    return BacktestMetadata.create(
        strategy_name="TestStrategy",
        strategy_parameters=(),
        indicator_configurations=(),
        market_data=MarketDataInfo(
            symbol="BTCUSDT",
            exchange="Binance",
            timeframe="1h",
        ),
        config=config,
        data_start_time=datetime(
            2026, 1, 1, tzinfo=timezone.utc
        ),
        data_end_time=datetime(
            2026, 1, 2, tzinfo=timezone.utc
        ),
    )


class TestAnalyticsAnalyzer:

    @pytest.fixture
    def analyzer(self):
        return AnalyticsAnalyzer()

    def test_analyze_requires_backtest_result(self, analyzer):
        with pytest.raises(
            TypeError,
            match="result must be a BacktestResult",
        ):
            analyzer.analyze(None)

    def test_analyze_returns_complete_analytics_result(
        self,
        analyzer,
        valid_trade,
        valid_metadata,
        valid_equity_curve,
    ):
        result = BacktestResult(
            initial_balance=10_000.0,
            final_balance=10_009.79,
            final_equity=10_009.79,
            final_position=None,
            final_price=100.0,
            trades=(valid_trade,),
            equity_curve=valid_equity_curve,
            unfilled_orders=(),
            metadata=valid_metadata,
        )

        metrics = analyzer.analyze(result)

        assert isinstance(metrics, AnalyticsResult)

        assert metrics.performance.net_profit == pytest.approx(9.79)
        assert metrics.performance.closed_trade_net_profit == pytest.approx(9.79)

        assert metrics.risk.max_drawdown == pytest.approx(0.0)
        assert metrics.risk.max_drawdown_amount == pytest.approx(0.0)

        assert metrics.trades.total_trades == 1
        assert metrics.trades.winning_trades == 1
        assert metrics.trades.win_rate == pytest.approx(1.0)

        assert metrics.open_position.has_open_position is False
        assert metrics.open_position.unrealized_pnl == 0.0

    def test_analyze_with_open_position(
        self,
        analyzer,
        valid_metadata,
        valid_equity_curve,
    ):
        from backtester.portfolio.position import Position

        position = Position(
            side=PositionSide.LONG,
            quantity=1.0,
            entry_price=100.0,
            entry_timestamp=datetime(
                2026, 1, 1, tzinfo=timezone.utc
            ),
            entry_signal_timestamp=datetime(
                2026, 1, 1, tzinfo=timezone.utc
            ),
            entry_requested_price=100.0,
            entry_slippage=0.0,
            entry_commission=0.1,
            stop_loss=95.0,
            take_profit=110.0,
            leverage=1.0,
        )

        result = BacktestResult(
            initial_balance=10_000.0,
            final_balance=9_999.9,
            final_equity=10_009.9,
            final_position=position,
            final_price=110.0,
            trades=(),
            equity_curve=valid_equity_curve,
            unfilled_orders=(),
            metadata=valid_metadata,
        )

        metrics = analyzer.analyze(result)

        assert metrics.open_position.has_open_position is True
        assert metrics.open_position.side == PositionSide.LONG
        assert metrics.open_position.quantity == pytest.approx(1.0)
        assert metrics.open_position.entry_price == pytest.approx(100.0)
        assert metrics.open_position.current_price == pytest.approx(110.0)
        assert metrics.open_position.unrealized_pnl == pytest.approx(10.0)
        assert metrics.open_position.margin == pytest.approx(100.0)
        assert metrics.open_position.return_percentage == pytest.approx(0.1)


