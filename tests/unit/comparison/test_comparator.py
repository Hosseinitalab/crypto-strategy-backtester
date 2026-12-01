
import pytest

from datetime import timedelta
from dataclasses import replace

from backtester.application.models import BacktestRunResult
from backtester.comparison.comparator import StrategyComparator
from backtester.comparison.models import RankingMetric



@pytest.fixture
def comparison_results(
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    results = []

    analytics_variants = [
        {
            "net_profit": 100.0,
            "total_return": 0.01,
            "sharpe_ratio": 1.5,
            "max_drawdown": 0.10,
        },
        {
            "net_profit": 200.0,
            "total_return": 0.02,
            "sharpe_ratio": 2.0,
            "max_drawdown": 0.05,
        },
        {
            "net_profit": 50.0,
            "total_return": 0.005,
            "sharpe_ratio": 0.8,
            "max_drawdown": 0.15,
        },
    ]

    for index, values in enumerate(analytics_variants):
        performance = replace(
            valid_analytics_result.performance,
            net_profit=values["net_profit"],
            final_equity=(
                valid_analytics_result.performance.initial_balance
                + values["net_profit"]
            ),
            final_balance=(
                valid_analytics_result.performance.initial_balance
                + values["net_profit"]
            ),
            total_return=values["total_return"],
        )

        risk = replace(
            valid_analytics_result.risk,
            sharpe_ratio=values["sharpe_ratio"],
            max_drawdown=values["max_drawdown"],
        )

        analytics = replace(
            valid_analytics_result,
            performance=performance,
            risk=risk,
        )

        metadata = replace(
            valid_backtest_result.metadata,
            run_id=f"test-run-{index}",
            strategy_name=f"Strategy-{index}",
        )

        backtest = replace(
            valid_backtest_result,
            metadata=metadata,
        )

        results.append(
            BacktestRunResult(
                backtest=backtest,
                analytics=analytics,
                configuration=valid_backtest_configuration,
            )
        )

    return tuple(results)


class TestStrategyComparator:
    
    def test_compare_ranks_by_net_profit_descending(
        self,
        comparison_results,
    ):
        comparator = StrategyComparator()

        result = comparator.compare(
            results=comparison_results,
            metric=RankingMetric.NET_PROFIT,
        )

        ranked_names = [
            entry.strategy_name
            for entry in result.ranking.ranked_entries
        ]

        assert ranked_names == [
            "Strategy-1",
            "Strategy-0",
            "Strategy-2",
        ]

        assert result.ranking.metric == RankingMetric.NET_PROFIT

    def test_compare_ranks_by_max_drawdown_ascending(
        self,
        comparison_results,
    ):
        comparator = StrategyComparator()

        result = comparator.compare(
            results=comparison_results,
            metric=RankingMetric.MAX_DRAWDOWN,
        )

        ranked_names = [
            entry.strategy_name
            for entry in result.ranking.ranked_entries
        ]

        assert ranked_names == [
            "Strategy-1",
            "Strategy-0",
            "Strategy-2",
        ]

        assert result.ranking.metric == RankingMetric.MAX_DRAWDOWN

    @pytest.mark.parametrize(
        ("metric", "expected_order"),
        [
            (
                RankingMetric.TOTAL_RETURN,
                ["Strategy-1", "Strategy-0", "Strategy-2"],
            ),
            (
                RankingMetric.SHARPE_RATIO,
                ["Strategy-1", "Strategy-0", "Strategy-2"],
            ),
            (
                RankingMetric.SORTINO_RATIO,
                ["Strategy-0", "Strategy-1", "Strategy-2"],
            ),
            (
                RankingMetric.MAX_DRAWDOWN,
                ["Strategy-1", "Strategy-0", "Strategy-2"],
            ),
        ],
    )
    def test_compare_ranks_by_metric(
        self,
        comparison_results,
        metric,
        expected_order,
    ):
        comparator = StrategyComparator()

        result = comparator.compare(
            results=comparison_results,
            metric=metric,
        )

        ranked_names = [
            entry.strategy_name
            for entry in result.ranking.ranked_entries
        ]

        assert ranked_names == expected_order

    def test_none_values_are_ranked_last(self, comparison_results):
        comparator = StrategyComparator()

        first_analytics = comparison_results[0].analytics
        second_analytics = comparison_results[1].analytics

        first_risk = replace(
            first_analytics.risk,
            sharpe_ratio=None,
        )
        second_risk = replace(
            second_analytics.risk,
            sharpe_ratio=2.0,
        )

        first_result = replace(
            comparison_results[0],
            analytics=replace(first_analytics, risk=first_risk),
        )
        second_result = replace(
            comparison_results[1],
            analytics=replace(second_analytics, risk=second_risk),
        )

        results = (
            first_result,
            second_result,
            comparison_results[2],
        )

        result = comparator.compare(
            results=results,
            metric=RankingMetric.SHARPE_RATIO,
        )

        ranked_names = [
            entry.strategy_name
            for entry in result.ranking.ranked_entries
        ]

        assert ranked_names == [
            "Strategy-1",
            "Strategy-2",
            "Strategy-0",
        ]

    @pytest.mark.parametrize(
        ("results", "metric", "exception", "message"),
        [
            (
                [],
                RankingMetric.NET_PROFIT,
                TypeError,
                "results must be a tuple",
            ),
            (
                (),
                RankingMetric.NET_PROFIT,
                ValueError,
                "At least two backtest results are required",
            ),
            (
                ("invalid", "invalid"),
                RankingMetric.NET_PROFIT,
                TypeError,
                "All results must be BacktestRunResult instances",
            ),
            (
                (None, None),
                "net_profit",
                TypeError,
                "All results must be BacktestRunResult instances",
            ),
        ],
    )
    def test_compare_rejects_invalid_inputs(
        self,
        results,
        metric,
        exception,
        message,
    ):
        comparator = StrategyComparator()

        with pytest.raises(exception, match=message):
            comparator.compare(
                results=results,
                metric=metric,
            )

    def test_compare_rejects_invalid_metric(self, comparison_results):
        comparator = StrategyComparator()

        with pytest.raises(
            TypeError,
            match="metric must be a RankingMetric",
        ):
            comparator.compare(
                results=comparison_results,
                metric="net_profit",
            )

    def test_compare_rejects_duplicate_run_ids(self, comparison_results):
        comparator = StrategyComparator()

        duplicated_results = (
            comparison_results[0],
            replace(
                comparison_results[1],
                backtest=replace(
                    comparison_results[1].backtest,
                    metadata=replace(
                        comparison_results[1].backtest.metadata,
                        run_id=comparison_results[0].backtest.metadata.run_id,
                    ),
                ),
            ),
        )

        with pytest.raises(
            ValueError,
            match="Backtest results must have unique run IDs",
        ):
            comparator.compare(
                results=duplicated_results,
                metric=RankingMetric.NET_PROFIT,
            )

    @pytest.mark.parametrize(
        ("target", "field_name", "new_value", "error_message"),
        [
            ("market", "symbol", "ETHUSDT", "Incompatible market data: symbol differs"),
            ("market", "exchange", "Bybit", "Incompatible market data: exchange differs"),
            ("market", "timeframe", "15m", "Incompatible market data: timeframe differs"),
            ("metadata", "data_start_time", None, "Incompatible data range: data_start_time differs"),
            ("metadata", "data_end_time", None, "Incompatible data range: data_end_time differs"),
            ("config", "initial_balance", 20_000.0, "Incompatible backtest configuration: initial_balance differs"),
            ("config", "long_leverage", 2.0, "Incompatible backtest configuration: long_leverage differs"),
            ("config", "short_leverage", 2.0, "Incompatible backtest configuration: short_leverage differs"),
            ("config", "risk_percentage", 0.02, "Incompatible backtest configuration: risk_percentage differs"),
            ("config", "commission_rate", 0.002, "Incompatible backtest configuration: commission_rate differs"),
            ("config", "slippage_rate", 0.002, "Incompatible backtest configuration: slippage_rate differs"),
            ("config", "bar_duration", timedelta(minutes=15), "Incompatible backtest configuration: bar_duration differs"),
        ],
    )
    def test_compare_rejects_incompatible_results(
        self,
        comparison_results,
        target,
        field_name,
        new_value,
        error_message,
    ):
        comparator = StrategyComparator()

        first_result = comparison_results[0]
        second_result = comparison_results[1]

        metadata = second_result.backtest.metadata

        if target == "market":
            updated_market = replace(
                metadata.market_data,
                **{field_name: new_value},
            )
            updated_metadata = replace(
                metadata,
                market_data=updated_market,
            )

        elif target == "metadata":
            if new_value is None:
                new_value = (
                    metadata.data_start_time - timedelta(days=1)
                    if field_name == "data_start_time"
                    else metadata.data_end_time + timedelta(days=1)
                )

            updated_metadata = replace(
                metadata,
                **{field_name: new_value},
            )

        else:
            updated_config = replace(
                metadata.config,
                **{field_name: new_value},
            )
            updated_metadata = replace(
                metadata,
                config=updated_config,
            )

        updated_backtest = replace(
            second_result.backtest,
            metadata=updated_metadata,
        )

        updated_result = replace(
            second_result,
            backtest=updated_backtest,
        )

        with pytest.raises(ValueError, match=error_message):
            comparator.compare(
                results=(first_result, updated_result),
                metric=RankingMetric.NET_PROFIT,
            )

    def test_compare_allows_different_group_ids(self, comparison_results):
        comparator = StrategyComparator()

        first = comparison_results[0]
        second = comparison_results[1]

        new_group_id = "ETHUSDT_1h"

        updated_config = replace(
            second.backtest.metadata.config,
            group_id=new_group_id,
        )

        updated_metadata = replace(
            second.backtest.metadata,
            config=updated_config,
            group_id=new_group_id,
        )

        updated_backtest = replace(
            second.backtest,
            metadata=updated_metadata,
        )

        updated_second = replace(
            second,
            backtest=updated_backtest,
        )

        result = comparator.compare(
            results=(first, updated_second),
            metric=RankingMetric.NET_PROFIT,
        )

        assert len(result.entries) == 2

    def test_compare_allows_different_strategy_parameters(
        self,
        comparison_results,
    ):
        comparator = StrategyComparator()

        first = comparison_results[0]
        second = comparison_results[1]

        updated_metadata = replace(
            second.backtest.metadata,
            strategy_name="Different Strategy",
            strategy_parameters=(("period", 50),),
            indicator_configurations=(),
)

        updated_backtest = replace(
            second.backtest,
            metadata=updated_metadata,
        )

        updated_second = replace(
            second,
            backtest=updated_backtest,
        )

        result = comparator.compare(
            results=(first, updated_second),
            metric=RankingMetric.NET_PROFIT,
        )

        assert len(result.entries) == 2

    def test_comparison_entries_preserve_input_order(
        self,
        comparison_results,
    ):
        comparator = StrategyComparator()

        result = comparator.compare(
            results=comparison_results,
            metric=RankingMetric.NET_PROFIT,
        )

        input_names = [
            item.backtest.metadata.strategy_name
            for item in comparison_results
        ]

        output_names = [
            entry.strategy_name
            for entry in result.entries
        ]

        assert output_names == input_names

