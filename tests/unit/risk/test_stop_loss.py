import pytest

from backtester.core.signals import PositionSide
from backtester.indicators.models import SingleValueOutput
from backtester.risk import (
    ATRStopLossProvider,
    FixedPercentageStopLossProvider,
)


class TestFixedPercentageStopLossProvider:

    @pytest.fixture
    def provider(self):
        return FixedPercentageStopLossProvider(
            stop_loss_percentage=0.02
        )

    def test_calculate_long_stop_loss(self, provider):
        result = provider.calculate(PositionSide.LONG, 100, {})

        assert result == pytest.approx(98.0)

    def test_calculate_short_stop_loss(self, provider):
        result = provider.calculate(PositionSide.SHORT, 100, {})

        assert result == pytest.approx(102.0)

    def test_default_percentage(self):
        provider = FixedPercentageStopLossProvider()

        assert provider.stop_loss_percentage == pytest.approx(0.02)

    @pytest.mark.parametrize(
        "percentage",
        [
            0,
            -0.01,
            1,
            1.5,
            float("inf"),
            float("-inf"),
            float("nan"),
            True,
            "0.02",
            None,
        ],
    )
    def test_invalid_stop_loss_percentage(self, percentage):
        with pytest.raises(ValueError):
            FixedPercentageStopLossProvider(percentage)

    @pytest.mark.parametrize(
        "price",
        [
            0,
            -100,
            float("inf"),
            float("-inf"),
            float("nan"),
            True,
            "100",
            None,
        ],
    )
    def test_invalid_reference_entry_price(self, provider, price):
        with pytest.raises(ValueError):
            provider.calculate(PositionSide.LONG, price, {})

    def test_invalid_position_side(self, provider):
        with pytest.raises(TypeError):
            provider.calculate("long", 100, {})

    def test_rejects_integer_too_large_for_float_conversion(self):
        with pytest.raises(ValueError):
            FixedPercentageStopLossProvider(
                stop_loss_percentage=10**1000
            )


class TestATRStopLossProvider:

    @pytest.fixture
    def provider(self):
        return ATRStopLossProvider(
            atr_indicator_name="atr",
            multiplier=2.0,
        )

    @pytest.fixture
    def indicators(self):
        return {
            "atr": SingleValueOutput(value=3.0),
        }

    def test_calculate_long_stop_loss(self, provider, indicators):
        result = provider.calculate(
            PositionSide.LONG,
            100,
            indicators,
        )

        assert result == pytest.approx(94.0)

    def test_calculate_short_stop_loss(self, provider, indicators):
        result = provider.calculate(
            PositionSide.SHORT,
            100,
            indicators,
        )

        assert result == pytest.approx(106.0)

    def test_default_parameters(self):
        provider = ATRStopLossProvider()

        assert provider.atr_indicator_name == "atr"
        assert provider.multiplier == pytest.approx(2.0)

    @pytest.mark.parametrize(
        "multiplier",
        [
            0,
            -1,
            -0.5,
            float("inf"),
            float("-inf"),
            float("nan"),
            True,
            "2.0",
            None,
        ],
    )
    def test_invalid_multiplier(self, multiplier):
        with pytest.raises(ValueError):
            ATRStopLossProvider(multiplier=multiplier)

    @pytest.mark.parametrize(
        "indicator_name",
        [
            "",
            "   ",
            None,
            123,
            True,
        ],
    )
    def test_invalid_atr_indicator_name(self, indicator_name):
        with pytest.raises(ValueError):
            ATRStopLossProvider(atr_indicator_name=indicator_name)

    @pytest.mark.parametrize(
        "price",
        [
            0,
            -100,
            float("inf"),
            float("-inf"),
            float("nan"),
            True,
            "100",
            None,
        ],
    )
    def test_invalid_reference_entry_price(self, provider, indicators, price):
        with pytest.raises(ValueError):
            provider.calculate(
                PositionSide.LONG,
                price,
                indicators,
            )

    def test_invalid_position_side(self, provider, indicators):
        with pytest.raises(TypeError):
            provider.calculate(
                "long",
                100,
                indicators,
            )

    def test_invalid_indicators_type(self, provider):
        with pytest.raises(TypeError):
            provider.calculate(
                PositionSide.LONG,
                100,
                None,
            )

    def test_missing_atr_indicator(self, provider):
        with pytest.raises(KeyError):
            provider.calculate(
                PositionSide.LONG,
                100,
                {},
            )

    def test_atr_indicator_is_none(self, provider):
        with pytest.raises(TypeError):
            provider.calculate(
                PositionSide.LONG,
                100,
                {"atr": None},
            )

    def test_invalid_atr_output_type(self, provider):
        indicators = {
            "atr": "3.0",
        }

        with pytest.raises(TypeError):
            provider.calculate(
                PositionSide.LONG,
                100,
                indicators,
            )

    def test_rejects_other_indicator_output(self, provider):
        from backtester.indicators.models import BollingerBandsOutput

        indicators = {
            "atr": BollingerBandsOutput(
                middle=100,
                upper=110,
                lower=90,
            ),
        }

        with pytest.raises(TypeError):
            provider.calculate(
                PositionSide.LONG,
                100,
                indicators,
            )

    @pytest.mark.parametrize(
        "atr_value",
        [
            0,
            -1,
            -0.5,
        ],
    )
    def test_invalid_atr_value(self, provider, atr_value):
        indicators = {
            "atr": SingleValueOutput(value=atr_value),
        }

        with pytest.raises(ValueError):
            provider.calculate(
                PositionSide.LONG,
                100,
                indicators,
            )

    def test_long_stop_loss_must_be_positive(self):
        provider = ATRStopLossProvider(multiplier=2.0)
        indicators = {
            "atr": SingleValueOutput(value=60.0),
        }

        with pytest.raises(ValueError):
            provider.calculate(
                PositionSide.LONG,
                100,
                indicators,
            )

    def test_long_stop_loss_cannot_be_zero(self):
        provider = ATRStopLossProvider(multiplier=2.0)
        indicators = {
            "atr": SingleValueOutput(value=50.0),
        }

        with pytest.raises(ValueError):
            provider.calculate(
                PositionSide.LONG,
                100,
                indicators,
            )

    def test_rejects_integer_too_large_reference_price(
        self,
        provider,
        indicators,
    ):
        with pytest.raises(ValueError):
            provider.calculate(
                PositionSide.LONG,
                10**1000,
                indicators,
            )

    def test_rejects_integer_too_large_multiplier(self):
        with pytest.raises(ValueError):
            ATRStopLossProvider(multiplier=10**1000)

