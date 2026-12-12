from datetime import datetime, timedelta, timezone

import pytest

from backtester.core.signals import Signal
from backtester.data.models import Bar, MarketDataInfo
from backtester.engine.engine import BacktestingEngine
from backtester.engine.config import BacktestConfig
from backtester.execution.simulator import ExecutionSimulator
from backtester.indicators.engine import IndicatorEngine
from backtester.risk.stop_loss import FixedPercentageStopLossProvider
from backtester.strategies.base import BaseStrategy
from backtester.portfolio.account_margin_engine import AccountMarginEngine
from backtester.portfolio.models import MarginMode
from backtester.portfolio.portfolio import Portfolio
from backtester.portfolio.sizing import RiskBasedPositionSizer
from backtester.portfolio.withdrawal_policy_factory import (
    WithdrawalPolicyFactory,
)


class ScriptedStrategy(BaseStrategy):
    """Deterministic strategy for integration testing."""

    def __init__(self, signals=None):
        self.signals = signals or {}
        self.bar_index = 0

    def on_bar(self, bar, indicators):
        signal_data = self.signals.get(self.bar_index)
        self.bar_index += 1

        if signal_data is None:
            return None

        signal_type, side, stop_loss, take_profit = signal_data

        return Signal(
            signal_type=signal_type,
            side=side,
            timestamp=bar.timestamp,
            price=bar.close,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )

    def reset(self):
        self.bar_index = 0


@pytest.fixture
def config():
    return BacktestConfig(
        initial_balance=10_000.0,
        long_leverage=1.0,
        short_leverage=1.0,
        risk_percentage=0.01,
        commission_rate=0.001,
        slippage_rate=0.001,
        group_id="BTCUSDT_1h",
        bar_duration=timedelta(hours=1),
    )


@pytest.fixture
def cross_portfolio_factory(config):

    def create_portfolio():
        cross_config = BacktestConfig(
            initial_balance=config.initial_balance,
            initial_cross_margin_allocation=5_000.0,
            long_leverage=10.0,
            short_leverage=10.0,
            risk_percentage=0.10,
            commission_rate=config.commission_rate,
            slippage_rate=config.slippage_rate,
            group_id=config.group_id,
            bar_duration=config.bar_duration,
            margin_mode=MarginMode.CROSS,
            maintenance_margin_rate=0.005,
            liquidation_fee_rate=0.005,
            withdrawal_policy="conservative",
            withdrawal_safety_buffer_mode="fixed",
            withdrawal_safety_buffer_value=0.0,
        )

        account_margin_engine = AccountMarginEngine(
            maintenance_margin_rate=(
                cross_config.maintenance_margin_rate
            ),
            liquidation_fee_rate=(
                cross_config.liquidation_fee_rate
            ),
        )

        withdrawal_policy = WithdrawalPolicyFactory.create(
            cross_config.withdrawal_policy
        )

        portfolio = Portfolio(
            initial_balance=cross_config.initial_balance,
            initial_cross_margin_allocation=(
                cross_config.initial_cross_margin_allocation
            ),
            account_margin_engine=account_margin_engine,
            withdrawal_policy=withdrawal_policy,
            withdrawal_safety_buffer_mode=(
                cross_config.withdrawal_safety_buffer_mode
            ),
            withdrawal_safety_buffer_value=(
                cross_config.withdrawal_safety_buffer_value
            ),
        )

        return cross_config, portfolio

    return create_portfolio


@pytest.fixture
def engine_factory(config):

    def create_engine(signals=None):
        portfolio = Portfolio(
            initial_balance=config.initial_balance
        )

        simulator = ExecutionSimulator(
            commission_rate=config.commission_rate,
            slippage_rate=config.slippage_rate,
        )

        engine = BacktestingEngine(
            strategy=ScriptedStrategy(signals),
            indicator_engine=IndicatorEngine(),
            execution_simulator=simulator,
            portfolio=portfolio,
            position_sizer=RiskBasedPositionSizer(),
            stop_loss_provider=FixedPercentageStopLossProvider(
                stop_loss_percentage=0.02
            ),
            config=config,
            market_data=MarketDataInfo(
                symbol="BTCUSDT",
                exchange="Binance",
                timeframe="1h",
            ),
        )

        return engine, portfolio

    return create_engine


@pytest.fixture
def cross_engine_factory(config, cross_portfolio_factory):

    def create_engine(signals=None):
        cross_config, portfolio = cross_portfolio_factory()

        simulator = ExecutionSimulator(
            commission_rate=cross_config.commission_rate,
            slippage_rate=cross_config.slippage_rate,
        )

        engine = BacktestingEngine(
            strategy=ScriptedStrategy(signals),
            indicator_engine=IndicatorEngine(),
            execution_simulator=simulator,
            portfolio=portfolio,
            position_sizer=RiskBasedPositionSizer(),
            stop_loss_provider=FixedPercentageStopLossProvider(
                stop_loss_percentage=0.02
            ),
            config=cross_config,
            market_data=MarketDataInfo(
                symbol="BTCUSDT",
                exchange="Binance",
                timeframe="1h",
            ),
        )

        return engine, portfolio

    return create_engine


@pytest.fixture
def make_bars():

    def create_bars(
        count=4,
        opens=None,
        highs=None,
        lows=None,
        closes=None,
    ):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)

        opens = opens or [100.0] * count
        highs = highs or [101.0] * count
        lows = lows or [99.0] * count
        closes = closes or [100.0] * count

        return [
            Bar(
                timestamp=start + timedelta(hours=i),
                open=opens[i],
                high=highs[i],
                low=lows[i],
                close=closes[i],
                volume=1000.0,
            )
            for i in range(count)
        ]

    return create_bars
