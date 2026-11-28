
from datetime import datetime, timezone
from uuid import uuid4

import pytest

from backtester.analytics.performance import PerformanceAnalyzer
from backtester.core.signals import PositionSide
from backtester.data.models import MarketDataInfo
from backtester.engine.config import BacktestConfig
from backtester.engine.models import BacktestMetadata, BacktestResult
from backtester.portfolio.models import Trade
from backtester.portfolio.models import ExitReason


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
        data_start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        data_end_time=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )


@pytest.fixture
def analyzer():
    return PerformanceAnalyzer()


class TestPerformanceAnalyzer:

    def test_analyze_requires_backtest_result(self, analyzer):
        with pytest.raises(TypeError):
            analyzer.analyze(object())

    def test_analyze_single_profitable_trade(
        self,
        analyzer,
        valid_trade,
        valid_metadata,
    ):
        result = BacktestResult(
            initial_balance=10_000.0,
            final_balance=10_009.79,
            final_equity=10_009.79,
            trades=(valid_trade,),
            equity_curve=(),
            unfilled_orders=(),
            metadata=valid_metadata,
            final_position=None,
            final_price=100.0,
        )

        metrics = analyzer.analyze(result)

        assert metrics.initial_balance == 10_000.0
        assert metrics.final_balance == 10_009.79
        assert metrics.final_equity == 10_009.79

        assert metrics.net_profit == pytest.approx(9.79)
        assert metrics.total_return == pytest.approx(0.000979)

        assert metrics.gross_profit == pytest.approx(10.0)
        assert metrics.gross_loss == 0.0
        assert metrics.profit_factor is None

        assert metrics.closed_trade_net_profit == pytest.approx(9.79)

    def test_analyze_profitable_and_losing_trades(
        self,
        analyzer,
        valid_trade,
        valid_metadata,
    ):

        losing_trade = Trade(
            trade_id=uuid4(),
            side=PositionSide.LONG,
            quantity=1.0,
            entry_price=100.0,
            exit_price=90.0,
            entry_timestamp=datetime(
                2026, 1, 2, tzinfo=timezone.utc
            ),
            exit_timestamp=datetime(
                2026, 1, 2, 1, tzinfo=timezone.utc
            ),
            entry_signal_timestamp=datetime(
                2026, 1, 2, tzinfo=timezone.utc
            ),
            exit_signal_timestamp=datetime(
                2026, 1, 2, 1, tzinfo=timezone.utc
            ),
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            initial_stop_loss=95.0,
            initial_take_profit=110.0,
            entry_requested_price=100.0,
            exit_requested_price=90.0,
            entry_slippage=0.0,
            exit_slippage=0.0,
            entry_commission=0.1,
            exit_commission=0.09,
            leverage=1.0,
            margin=100.0,
            mae=10.0,
            mfe=0.0,
        )

        result = BacktestResult(
            initial_balance=10_000.0,
            final_balance=9_999.6,
            final_equity=9_999.6,
            trades=(valid_trade, losing_trade),
            equity_curve=(),
            unfilled_orders=(),
            metadata=valid_metadata,
            final_position=None,
            final_price=100.0,
        )

        metrics = analyzer.analyze(result)

        assert metrics.net_profit == pytest.approx(-0.4)
        assert metrics.total_return == pytest.approx(-0.00004)
        assert metrics.closed_trade_net_profit == pytest.approx(-0.4)

        assert metrics.gross_profit == pytest.approx(10.0)
        assert metrics.gross_loss == pytest.approx(10.0)
        assert metrics.profit_factor == pytest.approx(1.0)

    def test_analyze_without_trades(
        self,
        analyzer,
        valid_metadata,
    ):
        result = BacktestResult(
            initial_balance=10_000.0,
            final_balance=10_000.0,
            final_equity=10_000.0,
            trades=(),
            equity_curve=(),
            unfilled_orders=(),
            metadata=valid_metadata,
            final_position=None,
            final_price=100.0,
        )

        metrics = analyzer.analyze(result)

        assert metrics.initial_balance == 10_000.0
        assert metrics.final_balance == 10_000.0
        assert metrics.final_equity == 10_000.0

        assert metrics.net_profit == 0.0
        assert metrics.total_return == 0.0

        assert metrics.gross_profit == 0.0
        assert metrics.gross_loss == 0.0
        assert metrics.profit_factor is None

        assert metrics.closed_trade_net_profit == 0.0
