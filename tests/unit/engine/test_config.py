import pytest
from dataclasses import FrozenInstanceError
from datetime import timedelta
from backtester.engine.config import BacktestConfig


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
