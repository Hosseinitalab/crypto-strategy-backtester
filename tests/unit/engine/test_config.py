import pytest
from dataclasses import FrozenInstanceError
from datetime import timedelta

from backtester.engine.config import BacktestConfig
from backtester.portfolio.models import MarginMode



class TestBacktestConfig:

    def test_default_configuration(self):
        config = BacktestConfig(group_id="BTCUSDT_1h")

        assert config.initial_balance == 10_000.0
        assert config.long_leverage == 1.0
        assert config.short_leverage == 1.0
        assert config.risk_percentage == 0.01
        assert config.commission_rate == 0.001
        assert config.slippage_rate == 0.001
        assert config.group_id == "BTCUSDT_1h"

    def test_custom_configuration(self):
        config = BacktestConfig(
            initial_balance=5_000,
            long_leverage=10,
            short_leverage=5,
            risk_percentage=0.02,
            commission_rate=0.0005,
            slippage_rate=0.0002,
            group_id="ETHUSDT_4h",
        )

        assert config.initial_balance == 5_000
        assert config.long_leverage == 10
        assert config.short_leverage == 5
        assert config.risk_percentage == 0.02
        assert config.commission_rate == 0.0005
        assert config.slippage_rate == 0.0002
        assert config.group_id == "ETHUSDT_4h"

    def test_configuration_is_immutable(self):
        config = BacktestConfig(group_id="BTCUSDT_1h")

        with pytest.raises(FrozenInstanceError):
            config.long_leverage = 5

        with pytest.raises(FrozenInstanceError):
            config.short_leverage = 5

        with pytest.raises(FrozenInstanceError):
            config.bar_duration = timedelta(minutes=5)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("initial_balance", 0),
            ("initial_balance", -100),
            ("long_leverage", 0.5),
            ("short_leverage", 0.5),
            ("risk_percentage", 0),
            ("risk_percentage", 1),
            ("commission_rate", -0.1),
            ("commission_rate", 1),
            ("slippage_rate", -0.1),
            ("slippage_rate", 1),
        ],
    )
    def test_invalid_numeric_values(self, field, value):
        with pytest.raises(ValueError):
            BacktestConfig(
                group_id="BTCUSDT_1h",
                **{field: value},
            )

    @pytest.mark.parametrize(
        "field,value",
        [
            ("initial_balance", True),
            ("long_leverage", "2"),
            ("short_leverage", None),
            ("risk_percentage", None),
            ("commission_rate", False),
            ("slippage_rate", "0.01"),
        ],
    )
    def test_non_numeric_values(self, field, value):
        with pytest.raises(TypeError):
            BacktestConfig(
                group_id="BTCUSDT_1h",
                **{field: value},
            )

    @pytest.mark.parametrize("group_id", ["", " ", "   "])
    def test_empty_group_id(self, group_id):
        with pytest.raises(ValueError):
            BacktestConfig(group_id=group_id)

    def test_non_string_group_id(self):
        with pytest.raises(TypeError):
            BacktestConfig(group_id=123)

    def test_default_margin_configuration(self):
        config = BacktestConfig(group_id="BTCUSDT_1h")

        assert config.margin_mode is MarginMode.ISOLATED
        assert config.maintenance_margin_rate == 0.005
        assert config.liquidation_fee_rate == 0.005

    def test_custom_margin_configuration(self):
        config = BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=MarginMode.CROSS,
            maintenance_margin_rate=0.01,
            liquidation_fee_rate=0.002,
        )

        assert config.margin_mode is MarginMode.CROSS
        assert config.maintenance_margin_rate == 0.01
        assert config.liquidation_fee_rate == 0.002

    def test_default_cross_margin_allocation(self):
        config = BacktestConfig(group_id="BTCUSDT_1h")

        assert config.initial_cross_margin_allocation == 0.0

    def test_custom_cross_margin_allocation(self):
        config = BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=MarginMode.CROSS,
            initial_balance=10_000,
            initial_cross_margin_allocation=3_000,
        )

        assert config.initial_cross_margin_allocation == 3_000

    @pytest.mark.parametrize(
        "allocation",
        [
            -1,
            -100,
            10_001,
            20_000,
        ],
    )
    def test_invalid_cross_margin_allocation(self, allocation):
        with pytest.raises(ValueError):
            BacktestConfig(
                group_id="BTCUSDT_1h",
                margin_mode=MarginMode.CROSS,
                initial_balance=10_000,
                initial_cross_margin_allocation=allocation,
            )

    @pytest.mark.parametrize(
        "allocation",
        [
            True,
            False,
            "3000",
            None,
        ],
    )
    def test_non_numeric_cross_margin_allocation(self, allocation):
        with pytest.raises(TypeError):
            BacktestConfig(
                group_id="BTCUSDT_1h",
                margin_mode=MarginMode.CROSS,
                initial_cross_margin_allocation=allocation,
            )

    @pytest.mark.parametrize(
        "allocation",
        [
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
    )
    def test_non_finite_cross_margin_allocation(self, allocation):
        with pytest.raises(ValueError):
            BacktestConfig(
                group_id="BTCUSDT_1h",
                margin_mode=MarginMode.CROSS,
                initial_cross_margin_allocation=allocation,
            )

    def test_cross_allocation_cannot_be_used_in_isolated_mode(self):
        with pytest.raises(ValueError, match="must be zero"):
            BacktestConfig(
                group_id="BTCUSDT_1h",
                initial_cross_margin_allocation=1_000,
            )


@pytest.mark.parametrize(
    "value",
    [
        timedelta(0),
        timedelta(seconds=-1),
        timedelta(hours=-1),
    ],
)
def test_invalid_bar_duration(value):
    with pytest.raises(ValueError, match="must be positive"):
        BacktestConfig(
            group_id="BTCUSDT_1h",
            bar_duration=value,
        )


@pytest.mark.parametrize(
    "value",
    [
        60,
        3600.0,
        "1h",
        None,
    ],
)
def test_bar_duration_must_be_timedelta(value):
    with pytest.raises(TypeError, match="must be a timedelta"):
        BacktestConfig(
            group_id="BTCUSDT_1h",
            bar_duration=value,
        )


def test_bar_duration_default():
    config = BacktestConfig(group_id="BTCUSDT_1h")

    assert config.bar_duration == timedelta(hours=1)


def test_custom_bar_duration():
    config = BacktestConfig(
        group_id="BTCUSDT_5m",
        bar_duration=timedelta(minutes=5),
    )

    assert config.bar_duration == timedelta(minutes=5)


@pytest.mark.parametrize(
    "field",
    [
        "initial_balance",
        "long_leverage",
        "short_leverage",
        "risk_percentage",
        "commission_rate",
        "slippage_rate",
        "maintenance_margin_rate",
        "liquidation_fee_rate",
    ],
)
def test_extremely_large_integer_values_are_rejected(field):
    with pytest.raises(ValueError, match="must be finite"):
        BacktestConfig(
            group_id="BTCUSDT_1h",
            **{field: 10**1000},
        )


def test_group_id_is_required():
    with pytest.raises(TypeError):
        BacktestConfig()


@pytest.mark.parametrize(
    "value",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
@pytest.mark.parametrize(
    "field",
    [
        "initial_balance",
        "long_leverage",
        "short_leverage",
        "risk_percentage",
        "commission_rate",
        "slippage_rate",
    ],
)
def test_non_finite_values(field, value):
    with pytest.raises(ValueError):
        BacktestConfig(
            group_id="BTCUSDT_1h",
            **{field: value},
        )


@pytest.mark.parametrize(
    "value",
    [
        "isolated",
        "cross",
        None,
        1,
    ],
)
def test_invalid_margin_mode(value):
    with pytest.raises(TypeError, match="must be a MarginMode"):
        BacktestConfig(
            group_id="BTCUSDT_1h",
            margin_mode=value,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("maintenance_margin_rate", -0.01),
        ("maintenance_margin_rate", 1),
        ("liquidation_fee_rate", -0.01),
        ("liquidation_fee_rate", 1),
    ],
)
def test_invalid_liquidation_rates(field, value):
    with pytest.raises(ValueError, match="must be between 0 and 1"):
        BacktestConfig(
            group_id="BTCUSDT_1h",
            **{field: value},
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("maintenance_margin_rate", True),
        ("maintenance_margin_rate", "0.005"),
        ("liquidation_fee_rate", False),
        ("liquidation_fee_rate", None),
    ],
)
def test_non_numeric_liquidation_rates(field, value):
    with pytest.raises(TypeError, match="must be numeric"):
        BacktestConfig(
            group_id="BTCUSDT_1h",
            **{field: value},
        )


@pytest.mark.parametrize(
    "field",
    [
        "maintenance_margin_rate",
        "liquidation_fee_rate",
    ],
)
@pytest.mark.parametrize(
    "value",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_non_finite_liquidation_rates(field, value):
    with pytest.raises(ValueError, match="must be finite"):
        BacktestConfig(
            group_id="BTCUSDT_1h",
            **{field: value},
        )


@pytest.mark.parametrize(
    "maintenance_rate,liquidation_rate",
    [
        (0.5, 0.5),
        (0.7, 0.4),
        (0.99, 0.01),
    ],
)
def test_liquidation_rates_sum_must_be_less_than_one(
    maintenance_rate,
    liquidation_rate,
):
    with pytest.raises(
        ValueError,
        match="must be less than 1",
    ):
        BacktestConfig(
            group_id="BTCUSDT_1h",
            maintenance_margin_rate=maintenance_rate,
            liquidation_fee_rate=liquidation_rate,
        )


class TestWithdrawalConfig:

    def test_default_withdrawal_settings(self):
        config = BacktestConfig(group_id="test")

        assert config.withdrawal_policy == "conservative"
        assert config.withdrawal_safety_buffer_mode == "fixed"
        assert config.withdrawal_safety_buffer_value == 0.0

    @pytest.mark.parametrize(
        "policy",
        ["conservative", "maintenance_only"],
    )
    def test_accepts_valid_withdrawal_policy(self, policy):
        config = BacktestConfig(
            group_id="test",
            withdrawal_policy=policy,
        )

        assert config.withdrawal_policy == policy

    @pytest.mark.parametrize(
        "policy",
        ["invalid", "", None],
    )
    def test_rejects_invalid_withdrawal_policy(self, policy):
        with pytest.raises((TypeError, ValueError)):
            BacktestConfig(
                group_id="test",
                withdrawal_policy=policy,
            )

    @pytest.mark.parametrize(
        "mode",
        ["fixed", "percentage"],
    )
    def test_accepts_valid_safety_buffer_mode(self, mode):
        config = BacktestConfig(
            group_id="test",
            withdrawal_safety_buffer_mode=mode,
        )

        assert config.withdrawal_safety_buffer_mode == mode

    @pytest.mark.parametrize(
        "mode",
        ["invalid", "", None],
    )
    def test_rejects_invalid_safety_buffer_mode(self, mode):
        with pytest.raises((TypeError, ValueError)):
            BacktestConfig(
                group_id="test",
                withdrawal_safety_buffer_mode=mode,
            )

    @pytest.mark.parametrize(
        "value",
        [-1.0, float("inf"), float("nan"), True],
    )
    def test_rejects_invalid_safety_buffer_value(self, value):
        with pytest.raises((TypeError, ValueError)):
            BacktestConfig(
                group_id="test",
                withdrawal_safety_buffer_value=value,
            )

    def test_accepts_fixed_safety_buffer(self):
        config = BacktestConfig(
            group_id="test",
            withdrawal_safety_buffer_mode="fixed",
            withdrawal_safety_buffer_value=100.0,
        )

        assert config.withdrawal_safety_buffer_value == 100.0

    def test_accepts_percentage_safety_buffer(self):
        config = BacktestConfig(
            group_id="test",
            withdrawal_safety_buffer_mode="percentage",
            withdrawal_safety_buffer_value=0.10,
        )

        assert config.withdrawal_safety_buffer_value == 0.10

    def test_rejects_percentage_safety_buffer_equal_to_one(self):
        with pytest.raises(ValueError):
            BacktestConfig(
                group_id="test",
                withdrawal_safety_buffer_mode="percentage",
                withdrawal_safety_buffer_value=1.0,
            )
