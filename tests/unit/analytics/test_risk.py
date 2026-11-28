
from datetime import datetime, timedelta, timezone

import pytest

from backtester.analytics.risk import RiskAnalyzer
from backtester.portfolio.models import EquityPoint
from backtester.analytics.models import RiskMetrics


@pytest.fixture
def analyzer():
    return RiskAnalyzer(timedelta(hours=1))


def make_equity_point(hour: int, equity: float) -> EquityPoint:
    return EquityPoint(
        timestamp=datetime(
            2026, 1, 1, hour, tzinfo=timezone.utc
        ),
        balance=equity,
        equity=equity,
        used_margin=0.0,
        free_margin=equity,
        unrealized_pnl=0.0,
    )


class TestRiskAnalyzer:

    def test_analyze_drawdown_with_recovery(self, analyzer):
        equity_curve = (
            make_equity_point(0, 10_000.0),
            make_equity_point(1, 11_000.0),
            make_equity_point(2, 10_500.0),
            make_equity_point(3, 9_500.0),
            make_equity_point(4, 10_000.0),
            make_equity_point(5, 11_000.0),
        )

        metrics = analyzer.analyze_drawdown(equity_curve)

        assert metrics.max_drawdown == pytest.approx(
            1_500 / 11_000
        )
        assert metrics.max_drawdown_amount == pytest.approx(1_500.0)
        assert metrics.max_drawdown_duration == timedelta(hours=3)
        assert metrics.sharpe_ratio is None
        assert metrics.sortino_ratio is None

    def test_analyze_drawdown_without_recovery(self, analyzer):
        equity_curve = (
            make_equity_point(0, 10_000.0),
            make_equity_point(1, 11_000.0),
            make_equity_point(2, 10_500.0),
            make_equity_point(3, 9_000.0),
            make_equity_point(4, 9_500.0),
        )

        metrics = analyzer.analyze_drawdown(equity_curve)

        assert metrics.max_drawdown == pytest.approx(
            2_000 / 11_000
        )
        assert metrics.max_drawdown_amount == pytest.approx(2_000.0)
        assert metrics.max_drawdown_duration == timedelta(hours=2)

    def test_analyze_without_drawdown(self, analyzer):
        equity_curve = (
            make_equity_point(0, 10_000.0),
            make_equity_point(1, 10_500.0),
            make_equity_point(2, 11_000.0),
            make_equity_point(3, 11_500.0),
        )

        metrics = analyzer.analyze_drawdown(equity_curve)

        assert metrics.max_drawdown == 0.0
        assert metrics.max_drawdown_amount == 0.0
        assert metrics.max_drawdown_duration == timedelta(0)
        assert metrics.sharpe_ratio is None
        assert metrics.sortino_ratio is None

    def test_analyze_drawdown_with_empty_equity_curve(self, analyzer):
        with pytest.raises(
            ValueError,
            match="equity_curve cannot be empty",
        ):
            analyzer.analyze_drawdown(())

    def test_analyze_drawdown_requires_tuple(self, analyzer):
        equity_curve = [
            make_equity_point(0, 10_000.0),
            make_equity_point(1, 11_000.0),
        ]

        with pytest.raises(
            TypeError,
            match="equity_curve must be a tuple",
        ):
            analyzer.analyze_drawdown(equity_curve)

    def test_analyze_drawdown_rejects_invalid_equity_point(self, analyzer):
        equity_curve = (
            make_equity_point(0, 10_000.0),
            "invalid_equity_point",
        )

        with pytest.raises(
            TypeError,
            match="equity_curve must contain only EquityPoint instances",
        ):
            analyzer.analyze_drawdown(equity_curve)

    def test_analyze_drawdown_rejects_non_increasing_timestamps(
        self,
        analyzer,
    ):
        first_point = make_equity_point(1, 10_000.0)
        second_point = make_equity_point(1, 11_000.0)

        equity_curve = (
            first_point,
            second_point,
        )

        with pytest.raises(
            ValueError,
            match="equity_curve timestamps must be strictly increasing",
        ):
            analyzer.analyze_drawdown(equity_curve)

    def test_analyze_drawdown_rejects_zero_peak_equity(self, analyzer):
        equity_curve = (
            make_equity_point(0, 0.0),
            make_equity_point(1, -100.0),
        )

        with pytest.raises(
            ValueError,
            match="Percentage drawdown cannot be calculated",
        ):
            analyzer.analyze_drawdown(equity_curve)

    def test_analyze_drawdown_rejects_negative_peak_equity(
        self,
        analyzer,
    ):
        equity_curve = (
            make_equity_point(0, -100.0),
            make_equity_point(1, -200.0),
        )

        with pytest.raises(
            ValueError,
            match="Percentage drawdown cannot be calculated",
        ):
            analyzer.analyze_drawdown(equity_curve)

    def test_calculate_periodic_returns(self, analyzer):
        equity_curve = (
            make_equity_point(0, 10_000.0),
            make_equity_point(1, 10_500.0),
            make_equity_point(2, 10_000.0),
            make_equity_point(3, 11_000.0),
        )

        returns = analyzer._calculate_periodic_returns(
            equity_curve
        )

        assert returns == pytest.approx(
            (
                0.05,
                (10_000 / 10_500) - 1,
                0.10,
            )
        )

        assert isinstance(returns, tuple)

    def test_calculate_periodic_returns_with_single_point(
        self,
        analyzer,
    ):
        equity_curve = (
            make_equity_point(0, 10_000.0),
        )

        result = analyzer._calculate_periodic_returns(
            equity_curve
        )

        assert result is None

    def test_calculate_periodic_returns_with_non_positive_previous_equity(
        self,
        analyzer,
    ):
        equity_curve = (
            make_equity_point(0, 0.0),
            make_equity_point(1, 100.0),
        )

        result = analyzer._calculate_periodic_returns(
            equity_curve
        )

        assert result is None

    def test_calculate_periods_per_year_for_hourly_bars(self):
        analyzer = RiskAnalyzer(timedelta(hours=1))

        assert analyzer._calculate_periods_per_year() == pytest.approx(
            8760.0
        )

    def test_calculate_periods_per_year_for_daily_bars(self):
        analyzer = RiskAnalyzer(timedelta(days=1))

        assert analyzer._calculate_periods_per_year() == pytest.approx(
            365.0
        )

    def test_calculate_periods_per_year_for_minute_bars(self):
        analyzer = RiskAnalyzer(timedelta(minutes=1))

        assert analyzer._calculate_periods_per_year() == pytest.approx(
            525600.0
        )

    def test_calculate_sharpe_ratio(self, analyzer):
        periodic_returns = (0.0, 0.02)

        sharpe_ratio = analyzer._calculate_sharpe_ratio(
            periodic_returns
        )

        assert sharpe_ratio == pytest.approx(8760 ** 0.5)

    def test_calculate_sharpe_ratio_with_risk_free_rate(
        self,
        analyzer,
    ):
        periodic_returns = (0.0, 0.02)

        sharpe_ratio = analyzer._calculate_sharpe_ratio(
            periodic_returns,
            risk_free_rate=0.001,
        )

        expected = 0.9 * (8760 ** 0.5)

        assert sharpe_ratio == pytest.approx(expected)

    def test_calculate_sharpe_ratio_with_zero_volatility(
        self,
        analyzer,
    ):
        periodic_returns = (0.01, 0.01, 0.01)

        assert analyzer._calculate_sharpe_ratio(
            periodic_returns
        ) is None

    def test_calculate_sharpe_ratio_with_insufficient_returns(
        self,
        analyzer,
    ):
        assert analyzer._calculate_sharpe_ratio((0.01,)) is None

    def test_calculate_sortino_ratio(self, analyzer):
        periodic_returns = (-0.01, 0.02)

        sortino_ratio = analyzer._calculate_sortino_ratio(
            periodic_returns
        )

        expected = (
            0.005 / (0.0001 / 2) ** 0.5
        ) * (8760 ** 0.5)

        assert sortino_ratio == pytest.approx(expected)

    def test_calculate_sortino_ratio_with_risk_free_rate(
        self,
        analyzer,
    ):
        periodic_returns = (0.0, 0.02)

        sortino_ratio = analyzer._calculate_sortino_ratio(
            periodic_returns,
            risk_free_rate=0.001,
        )

        expected = (0.009 / (0.000001 / 2) ** 0.5) * (
            8760 ** 0.5
        )

        assert sortino_ratio == pytest.approx(expected)

    def test_calculate_sortino_ratio_with_no_downside_risk(
        self,
        analyzer,
    ):
        periodic_returns = (0.01, 0.02, 0.03)

        assert analyzer._calculate_sortino_ratio(
            periodic_returns
        ) is None

    def test_calculate_sortino_ratio_with_insufficient_returns(
        self,
        analyzer,
    ):
        assert analyzer._calculate_sortino_ratio((0.01,)) is None

    def test_analyze_returns_complete_risk_metrics(
        self,
        analyzer,
    ):
        equity_curve = (
            make_equity_point(0, 10_000.0),
            make_equity_point(1, 10_500.0),
            make_equity_point(2, 10_000.0),
            make_equity_point(3, 11_000.0),
        )

        result = analyzer.analyze(equity_curve)

        assert isinstance(result, RiskMetrics)

        assert result.max_drawdown == pytest.approx(
            500 / 10_500
        )

        assert result.max_drawdown_amount == pytest.approx(500)

        assert result.max_drawdown_duration == timedelta(hours=1)

        assert result.sharpe_ratio is not None
        assert result.sortino_ratio is not None

    def test_analyze_with_single_equity_point(
        self,
        analyzer,
    ):
        equity_curve = (
            make_equity_point(0, 10_000.0),
        )

        result = analyzer.analyze(equity_curve)

        assert result.max_drawdown == 0.0
        assert result.max_drawdown_amount == 0.0
        assert result.max_drawdown_duration == timedelta(0)

        assert result.sharpe_ratio is None
        assert result.sortino_ratio is None

    def test_analyze_with_non_positive_previous_equity(
        self,
        analyzer,
    ):
        equity_curve = (
            make_equity_point(0, 0.0),
            make_equity_point(1, 100.0),
        )

        result = analyzer.analyze(equity_curve)

        assert result.max_drawdown == 0.0
        assert result.max_drawdown_amount == 0.0
        assert result.max_drawdown_duration == timedelta(0)

        assert result.sharpe_ratio is None
        assert result.sortino_ratio is None

    def test_validate_returns_requires_tuple(self, analyzer):
        with pytest.raises(
            TypeError,
            match="periodic_returns must be a tuple",
        ):
            analyzer._validate_returns([0.01, 0.02], 0.0)

    def test_validate_returns_rejects_boolean_values(self, analyzer):
        with pytest.raises(
            TypeError,
            match="periodic_returns must contain real numbers",
        ):
            analyzer._validate_returns((0.01, True), 0.0)

    @pytest.mark.parametrize(
        "invalid_value",
        [float("nan"), float("inf"), float("-inf")],
    )
    def test_validate_returns_rejects_non_finite_values(
        self,
        analyzer,
        invalid_value,
    ):
        with pytest.raises(
            ValueError,
            match="periodic_returns must contain finite values",
        ):
            analyzer._validate_returns((0.01, invalid_value), 0.0)

    @pytest.mark.parametrize(
        "invalid_rate",
        ["0.01", True],
    )
    def test_validate_returns_rejects_invalid_risk_free_rate_type(
        self,
        analyzer,
        invalid_rate,
    ):
        with pytest.raises(
            TypeError,
            match="risk_free_rate must be a real number",
        ):
            analyzer._validate_returns((0.01, 0.02), invalid_rate)

    @pytest.mark.parametrize(
        "invalid_rate",
        [float("nan"), float("inf"), float("-inf")],
    )
    def test_validate_returns_rejects_non_finite_risk_free_rate(
        self,
        analyzer,
        invalid_rate,
    ):
        with pytest.raises(
            ValueError,
            match="risk_free_rate must be finite",
        ):
            analyzer._validate_returns((0.01, 0.02), invalid_rate)

