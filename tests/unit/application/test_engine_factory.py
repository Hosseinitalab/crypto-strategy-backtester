import pytest
from unittest.mock import patch
from datetime import datetime, timezone, timedelta

from backtester.application.engine_factory import EngineFactory
from backtester.data.models import MarketDataInfo
from backtester.engine.config import BacktestConfig
from backtester.portfolio.models import MarginMode
from backtester.portfolio.portfolio import Portfolio
from backtester.risk.stop_loss import ATRStopLossProvider
from backtester.core.exceptions import InvalidParameterError
from backtester.core.signals import PositionSide, Signal, SignalType
from backtester.indicators.average_true_range import (
    ATR,
    ATRParameters,
)
from backtester.application.strategy_config import (
    MovingAverageCrossoverConfig,
    RSIThresholdCrossoverConfig,
)
from backtester.application.stop_loss_config import (
    ATRStopLossConfig,
    FixedPercentageStopLossConfig,
)
from backtester.portfolio.models import (
    ExitReason,
    MarginMode,
    TradeCloseContext,
)
from backtester.indicators.relative_strength_index import (
    RSI,
    RSIParameters,
)
from backtester.strategies.rsi_threshold_crossover import (
    RSIThresholdCrossoverStrategy,
)


class TestEngineFactory:

    @staticmethod
    def create_inputs(margin_mode=MarginMode.ISOLATED):
        return (
            MovingAverageCrossoverConfig(),
            FixedPercentageStopLossConfig(),
            BacktestConfig(
                group_id="test-group",
                margin_mode=margin_mode,
            ),
            MarketDataInfo(
                symbol="BTCUSDT",
                exchange="binance",
                timeframe="1h",
            ),
        )

    @patch("backtester.application.engine_factory.BacktestingEngine")
    def test_create_uses_basic_portfolio_in_isolated_mode(
        self,
        engine_mock,
    ):
        inputs = self.create_inputs()

        EngineFactory.create(*inputs)

        engine_mock.assert_called_once()

        portfolio = engine_mock.call_args.kwargs["portfolio"]

        assert isinstance(portfolio, Portfolio)
        assert portfolio.balance == 10_000.0
        assert portfolio.collateral_pool.balance == 0.0
        assert portfolio._account_margin_engine is None
        assert portfolio._withdrawal_policy is None

    @patch("backtester.application.engine_factory.BacktestingEngine")
    def test_create_configures_cross_margin_portfolio(
        self,
        engine_mock,
    ):
        inputs = list(self.create_inputs(MarginMode.CROSS))

        inputs[2] = BacktestConfig(
            group_id="test-group",
            margin_mode=MarginMode.CROSS,
            initial_cross_margin_allocation=3_000.0,
            maintenance_margin_rate=0.01,
            liquidation_fee_rate=0.02,
            withdrawal_policy="maintenance_only",
            withdrawal_safety_buffer_mode="percentage",
            withdrawal_safety_buffer_value=0.05,
        )

        EngineFactory.create(*inputs)

        engine_mock.assert_called_once()

        portfolio = engine_mock.call_args.kwargs["portfolio"]

        assert portfolio.balance == 10_000.0
        assert portfolio.collateral_pool.balance == 3_000.0
        assert portfolio._account_margin_engine is not None
        assert portfolio._withdrawal_policy is not None
        assert portfolio._withdrawal_safety_buffer_mode == "percentage"
        assert portfolio._withdrawal_safety_buffer_value == 0.05

    def test_create_rejects_unsupported_strategy_config(self):
        inputs = list(self.create_inputs())
        inputs[0] = object()

        with pytest.raises(
            TypeError,
            match="Unsupported strategy configuration",
        ):
            EngineFactory.create(*inputs)

    def test_create_rejects_unsupported_stop_loss_config(self):
        inputs = list(self.create_inputs())
        inputs[1] = object()

        with pytest.raises(
            TypeError,
            match="Unsupported stop loss configuration",
        ):
            EngineFactory.create(*inputs)

    def test_create_rejects_invalid_backtest_config(self):
        inputs = list(self.create_inputs())
        inputs[2] = object()

        with pytest.raises(
            TypeError,
            match="backtest_config must be a BacktestConfig",
        ):
            EngineFactory.create(*inputs)

    def test_create_rejects_invalid_market_data(self):
        inputs = list(self.create_inputs())
        inputs[3] = object()

        with pytest.raises(
            TypeError,
            match="market_data must be a MarketDataInfo",
        ):
            EngineFactory.create(*inputs)

    def test_create_strategy_configures_rsi_strategy_and_indicator(self):
        config = RSIThresholdCrossoverConfig(
            period=14,
            oversold_level=30,
            overbought_level=70,
        )

        strategy, indicator_engine = EngineFactory._create_strategy(
            config
        )

        assert isinstance(strategy, RSIThresholdCrossoverStrategy)

        assert isinstance(
            indicator_engine._indicators["rsi"],
            RSI,
        )

        assert indicator_engine.configurations["rsi"] == RSIParameters(
            period=14,
            source=config.source,
        )

    def test_create_stop_loss_configures_atr_provider_and_indicator(self):
        config = ATRStopLossConfig(
            period=14,
            multiplier=2.5,
        )

        indicator_engine = EngineFactory._create_strategy(
            MovingAverageCrossoverConfig()
        )[1]

        provider = EngineFactory._create_stop_loss(
            config,
            indicator_engine,
        )

        assert isinstance(provider, ATRStopLossProvider)
        assert provider.atr_indicator_name == "atr"
        assert provider.multiplier == 2.5

        assert isinstance(
            indicator_engine._indicators["atr"],
            ATR,
        )

        assert indicator_engine.configurations["atr"] == ATRParameters(
            period=14,
        )

    def test_create_strategy_rejects_unsupported_config(self):
        with pytest.raises(
            InvalidParameterError,
            match="Unsupported strategy configuration",
        ):
            EngineFactory._create_strategy(object())

    def test_create_stop_loss_rejects_unsupported_config(self):
        indicator_engine = EngineFactory._create_strategy(
            MovingAverageCrossoverConfig()
        )[1]

        with pytest.raises(
            InvalidParameterError,
            match="Unsupported stop loss configuration",
        ):
            EngineFactory._create_stop_loss(
                object(),
                indicator_engine,
            )
