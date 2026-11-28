
from backtester.application.models import BacktestRunResult
from backtester.comparison.models import (
    ComparisonResult,
    RankingMetric,
    StrategyComparisonEntry,
    StrategyRanking,
)


class StrategyComparator:
    """Compare multiple backtest results and rank their strategies."""

    _METRIC_PATHS = {
        RankingMetric.NET_PROFIT: ("performance", "net_profit"),
        RankingMetric.TOTAL_RETURN: ("performance", "total_return"),
        RankingMetric.PROFIT_FACTOR: ("performance", "profit_factor"),
        RankingMetric.SHARPE_RATIO: ("risk", "sharpe_ratio"),
        RankingMetric.SORTINO_RATIO: ("risk", "sortino_ratio"),
        RankingMetric.WIN_RATE: ("trades", "win_rate"),
        RankingMetric.EXPECTANCY: ("trades", "expectancy"),
        RankingMetric.MAX_DRAWDOWN: ("risk", "max_drawdown"),
    }

    _ASCENDING_METRICS = {
        RankingMetric.MAX_DRAWDOWN,
    }

    def compare(
        self,
        results: tuple[BacktestRunResult, ...],
        metric: RankingMetric,
    ) -> ComparisonResult:
        """Validate, compare, and rank backtest results."""

        if not isinstance(results, tuple):
            raise TypeError("results must be a tuple")

        if len(results) < 2:
            raise ValueError(
                "At least two backtest results are required"
            )

        if not all(
            isinstance(result, BacktestRunResult)
            for result in results
        ):
            raise TypeError(
                "All results must be BacktestRunResult instances"
            )

        if not isinstance(metric, RankingMetric):
            raise TypeError("metric must be a RankingMetric")

        entries = tuple(
            StrategyComparisonEntry(result=result)
            for result in results
        )

        self._validate_unique_run_ids(entries)
        self._validate_compatibility(entries)

        ranked_entries = self._rank(entries, metric)

        ranking = StrategyRanking(
            metric=metric,
            ranked_entries=ranked_entries,
        )

        return ComparisonResult(
            entries=entries,
            ranking=ranking,
        )

    @staticmethod
    def _validate_unique_run_ids(
        entries: tuple[StrategyComparisonEntry, ...],
    ) -> None:
        run_ids = [entry.run_id for entry in entries]

        if len(run_ids) != len(set(run_ids)):
            raise ValueError(
                "Backtest results must have unique run IDs"
            )

    @staticmethod
    def _validate_compatibility(
        entries: tuple[StrategyComparisonEntry, ...],
    ) -> None:
        reference = entries[0].result.backtest
        reference_metadata = reference.metadata
        reference_config = reference_metadata.config
        reference_market = reference_metadata.market_data

        for entry in entries[1:]:
            backtest = entry.result.backtest
            metadata = backtest.metadata
            config = metadata.config
            market = metadata.market_data

            market_fields = (
                "symbol",
                "exchange",
                "timeframe",
            )

            for field_name in market_fields:
                if getattr(market, field_name) != getattr(
                    reference_market, field_name
                ):
                    raise ValueError(
                        f"Incompatible market data: {field_name} differs"
                    )

            time_fields = (
                "data_start_time",
                "data_end_time",
            )

            for field_name in time_fields:
                if getattr(metadata, field_name) != getattr(
                    reference_metadata, field_name
                ):
                    raise ValueError(
                        f"Incompatible data range: {field_name} differs"
                    )

            config_fields = (
                "initial_balance",
                "long_leverage",
                "short_leverage",
                "risk_percentage",
                "commission_rate",
                "slippage_rate",
                "bar_duration",
            )

            for field_name in config_fields:
                if getattr(config, field_name) != getattr(
                    reference_config, field_name
                ):
                    raise ValueError(
                        f"Incompatible backtest configuration: "
                        f"{field_name} differs"
                    )

    @classmethod
    def _rank(
        cls,
        entries: tuple[StrategyComparisonEntry, ...],
        metric: RankingMetric,
    ) -> tuple[StrategyComparisonEntry, ...]:
        """Rank entries while preserving ties and placing None last."""

        path = cls._METRIC_PATHS[metric]

        def get_value(entry: StrategyComparisonEntry):
            value = entry.result.analytics

            for attribute in path:
                value = getattr(value, attribute)

            return value

        valid_entries = []
        missing_entries = []

        for entry in entries:
            value = get_value(entry)

            if value is None:
                missing_entries.append(entry)
            else:
                valid_entries.append((entry, value))

        reverse = metric not in cls._ASCENDING_METRICS

        valid_entries.sort(
            key=lambda item: item[1],
            reverse=reverse,
        )

        return (
            tuple(entry for entry, _ in valid_entries)
            + tuple(missing_entries)
        )
