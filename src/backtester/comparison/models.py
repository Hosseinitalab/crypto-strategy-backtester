
from dataclasses import dataclass
from enum import Enum

from backtester.application.models import BacktestRunResult


class RankingMetric(Enum):
    NET_PROFIT = "net_profit"
    TOTAL_RETURN = "total_return"
    PROFIT_FACTOR = "profit_factor"
    SHARPE_RATIO = "sharpe_ratio"
    SORTINO_RATIO = "sortino_ratio"
    WIN_RATE = "win_rate"
    EXPECTANCY = "expectancy"
    MAX_DRAWDOWN = "max_drawdown"


@dataclass(frozen=True)
class StrategyComparisonEntry:
    result: BacktestRunResult

    def __post_init__(self) -> None:
        if not isinstance(self.result, BacktestRunResult):
            raise TypeError(
                "result must be a BacktestRunResult instance"
            )

    @property
    def run_id(self) -> str:
        return self.result.backtest.metadata.run_id

    @property
    def strategy_name(self) -> str:
        return self.result.backtest.metadata.strategy_name


@dataclass(frozen=True)
class StrategyRanking:
    metric: RankingMetric
    ranked_entries: tuple[StrategyComparisonEntry, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.metric, RankingMetric):
            raise TypeError("metric must be a RankingMetric")

        if not isinstance(self.ranked_entries, tuple):
            raise TypeError("ranked_entries must be a tuple")

        if not all(
            isinstance(entry, StrategyComparisonEntry)
            for entry in self.ranked_entries
        ):
            raise TypeError(
                "All ranked_entries must be StrategyComparisonEntry instances"
            )

        run_ids = [entry.run_id for entry in self.ranked_entries]

        if len(run_ids) != len(set(run_ids)):
            raise ValueError(
                "ranked_entries cannot contain duplicate run IDs"
            )


@dataclass(frozen=True)
class ComparisonResult:
    entries: tuple[StrategyComparisonEntry, ...]
    ranking: StrategyRanking

    def __post_init__(self) -> None:
        if not isinstance(self.entries, tuple):
            raise TypeError("entries must be a tuple")

        if len(self.entries) < 2:
            raise ValueError(
                "At least two strategy results are required"
            )

        if not all(
            isinstance(entry, StrategyComparisonEntry)
            for entry in self.entries
        ):
            raise TypeError(
                "All entries must be StrategyComparisonEntry instances"
            )

        entry_ids = [entry.run_id for entry in self.entries]

        if len(entry_ids) != len(set(entry_ids)):
            raise ValueError(
                "entries cannot contain duplicate run IDs"
            )   

        if not isinstance(self.ranking, StrategyRanking):
            raise TypeError(
                "ranking must be a StrategyRanking instance"
            )

        entry_ids = {entry.run_id for entry in self.entries}
        ranking_ids = {
            entry.run_id for entry in self.ranking.ranked_entries
        }

        if entry_ids != ranking_ids:
            raise ValueError(
                "Ranking must contain exactly the comparison entries"
            )
