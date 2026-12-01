from dataclasses import dataclass

from backtester.analytics.models import AnalyticsResult
from backtester.engine.models import BacktestResult
from backtester.data.models import MarketDataRequest
from backtester.engine.config import BacktestConfig

from backtester.application.strategy_config import (
    MovingAverageCrossoverConfig,
    RSIThresholdCrossoverConfig,
)

from backtester.application.stop_loss_config import (
    FixedPercentageStopLossConfig,
    ATRStopLossConfig,
)


@dataclass(frozen=True)
class BacktestConfiguration:
    market_data_request: MarketDataRequest

    strategy_config: (
        MovingAverageCrossoverConfig
        | RSIThresholdCrossoverConfig
    )

    stop_loss_config: (
        FixedPercentageStopLossConfig
        | ATRStopLossConfig
    )

    backtest_config: BacktestConfig

    def __post_init__(self) -> None:

        if not isinstance(
            self.market_data_request,
            MarketDataRequest,
        ):
            raise TypeError(
                "market_data_request must be a MarketDataRequest"
            )

        if not isinstance(
            self.strategy_config,
            (
                MovingAverageCrossoverConfig,
                RSIThresholdCrossoverConfig,
            ),
        ):
            raise TypeError(
                "Unsupported strategy configuration"
            )

        if not isinstance(
            self.stop_loss_config,
            (
                FixedPercentageStopLossConfig,
                ATRStopLossConfig,
            ),
        ):
            raise TypeError(
                "Unsupported stop loss configuration"
            )

        if not isinstance(
            self.backtest_config,
            BacktestConfig,
        ):
            raise TypeError(
                "backtest_config must be a BacktestConfig"
            )


@dataclass(frozen=True)
class BacktestRunResult:
    backtest: BacktestResult
    analytics: AnalyticsResult
    configuration: BacktestConfiguration

    def __post_init__(self) -> None:

        if not isinstance(self.backtest, BacktestResult):
            raise TypeError(
                "backtest must be a BacktestResult"
            )

        if not isinstance(self.analytics, AnalyticsResult):
            raise TypeError(
                "analytics must be an AnalyticsResult"
            )

        if not isinstance(
            self.configuration,
            BacktestConfiguration,
        ):
            raise TypeError(
                "configuration must be a BacktestConfiguration"
            )
