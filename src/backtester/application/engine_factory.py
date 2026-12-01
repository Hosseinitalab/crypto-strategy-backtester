
from backtester.application.strategy_config import (
    MovingAverageCrossoverConfig,
    RSIThresholdCrossoverConfig,
)
from backtester.application.stop_loss_config import (
    ATRStopLossConfig,
    FixedPercentageStopLossConfig,
)
from backtester.core.exceptions import InvalidParameterError
from backtester.data.models import MarketDataInfo
from backtester.engine.config import BacktestConfig
from backtester.engine.engine import BacktestingEngine
from backtester.execution.simulator import ExecutionSimulator
from backtester.indicators.average_true_range import ATR, ATRParameters
from backtester.indicators.engine import IndicatorEngine
from backtester.indicators.moving_average import SMA, SMAParameters
from backtester.indicators.relative_strength_index import RSI, RSIParameters
from backtester.portfolio.portfolio import Portfolio
from backtester.portfolio.sizing import RiskBasedPositionSizer
from backtester.risk.stop_loss import (
    ATRStopLossProvider,
    FixedPercentageStopLossProvider,
)
from backtester.strategies.base import BaseStrategy
from backtester.strategies.moving_average_crossover import (
    MovingAverageCrossoverStrategy,
)
from backtester.strategies.rsi_threshold_crossover import (
    RSIThresholdCrossoverStrategy,
)


StrategyConfig = (
    MovingAverageCrossoverConfig | RSIThresholdCrossoverConfig
)

StopLossConfig = (
    FixedPercentageStopLossConfig | ATRStopLossConfig
)


class EngineFactory:
    """Create fully configured backtesting engines."""

    @staticmethod
    def create(
        strategy_config: StrategyConfig,
        stop_loss_config: StopLossConfig,
        backtest_config: BacktestConfig,
        market_data: MarketDataInfo,
    ) -> BacktestingEngine:

        if not isinstance(
            strategy_config,
            (MovingAverageCrossoverConfig, RSIThresholdCrossoverConfig),
        ):
            raise TypeError("Unsupported strategy configuration")

        if not isinstance(
            stop_loss_config,
            (FixedPercentageStopLossConfig, ATRStopLossConfig),
        ):
            raise TypeError("Unsupported stop loss configuration")

        if not isinstance(backtest_config, BacktestConfig):
            raise TypeError("backtest_config must be a BacktestConfig")

        if not isinstance(market_data, MarketDataInfo):
            raise TypeError("market_data must be a MarketDataInfo")

        strategy, indicator_engine = EngineFactory._create_strategy(
            strategy_config
        )

        stop_loss_provider = EngineFactory._create_stop_loss(
            stop_loss_config,
            indicator_engine,
        )

        execution_simulator = ExecutionSimulator(
            commission_rate=backtest_config.commission_rate,
            slippage_rate=backtest_config.slippage_rate,
        )

        portfolio = Portfolio(
            initial_balance=backtest_config.initial_balance,
        )

        position_sizer = RiskBasedPositionSizer()

        return BacktestingEngine(
            strategy=strategy,
            indicator_engine=indicator_engine,
            execution_simulator=execution_simulator,
            portfolio=portfolio,
            position_sizer=position_sizer,
            stop_loss_provider=stop_loss_provider,
            config=backtest_config,
            market_data=market_data,
        )

    @staticmethod
    def _create_strategy(
        config: StrategyConfig,
    ) -> tuple[BaseStrategy, IndicatorEngine]:

        indicator_engine = IndicatorEngine()

        if isinstance(config, MovingAverageCrossoverConfig):
            strategy = MovingAverageCrossoverStrategy()

            indicator_engine.register(
                "fast_sma",
                SMA(
                    SMAParameters(
                        period=config.fast_period,
                        source=config.source,
                    )
                ),
            )

            indicator_engine.register(
                "slow_sma",
                SMA(
                    SMAParameters(
                        period=config.slow_period,
                        source=config.source,
                    )
                ),
            )

            return strategy, indicator_engine

        if isinstance(config, RSIThresholdCrossoverConfig):
            strategy = RSIThresholdCrossoverStrategy(
                oversold_level=config.oversold_level,
                overbought_level=config.overbought_level,
            )

            indicator_engine.register(
                "rsi",
                RSI(
                    RSIParameters(
                        period=config.period,
                        source=config.source,
                    )
                ),
            )

            return strategy, indicator_engine

        raise InvalidParameterError("Unsupported strategy configuration")

    @staticmethod
    def _create_stop_loss(
        config: StopLossConfig,
        indicator_engine: IndicatorEngine,
    ):

        if isinstance(config, FixedPercentageStopLossConfig):
            return FixedPercentageStopLossProvider(
                stop_loss_percentage=config.stop_loss_percentage,
            )

        if isinstance(config, ATRStopLossConfig):
            indicator_engine.register(
                "atr",
                ATR(
                    ATRParameters(
                        period=config.period,
                    )
                ),
            )

            return ATRStopLossProvider(
                atr_indicator_name="atr",
                multiplier=config.multiplier,
            )

        raise InvalidParameterError("Unsupported stop loss configuration")
