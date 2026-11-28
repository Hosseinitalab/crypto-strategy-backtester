import pytest

from backtester.portfolio.sizing import RiskBasedPositionSizer
from fractions import Fraction


sizer = RiskBasedPositionSizer()


class TestRiskBasedPositionSizer:

    def test_calculate_quantity_with_commission(self):
        quantity = sizer.calculate_quantity(
            equity=1000,
            risk_percentage=0.01,
            entry_price=50000,
            stop_loss=49000,
            commission_rate=0.001,
        )

        expected_quantity = 10 / 1099

        assert quantity == pytest.approx(expected_quantity)

    def test_calculate_quantity_without_commission(self):
        quantity = sizer.calculate_quantity(
            equity=1000,
            risk_percentage=0.01,
            entry_price=50000,
            stop_loss=49000,
            commission_rate=0,
        )

        expected_quantity = 10 / 1000

        assert quantity == pytest.approx(expected_quantity)

    def test_calculate_quantity_for_short_position(self):
        quantity = sizer.calculate_quantity(
            equity=1000,
            risk_percentage=0.01,
            entry_price=50000,
            stop_loss=51000,
            commission_rate=0.001,
        )

        expected_quantity = 10 / 1101

        assert quantity == pytest.approx(expected_quantity)

    @pytest.mark.parametrize(
        "field_name, value",
        [
            ("equity", 0),
            ("equity", -100),
            ("risk_percentage", 0),
            ("risk_percentage", 1),
            ("risk_percentage", -0.01),
            ("risk_percentage", 1.5),
            ("entry_price", 0),
            ("entry_price", -100),
            ("stop_loss", 0),
            ("stop_loss", -100),
            ("commission_rate", -0.001),
            ("commission_rate", 1),
            ("commission_rate", 1.5),
        ],
    )
    def test_invalid_values_raise_value_error(self, field_name, value):
        parameters = {
            "equity": 1000,
            "risk_percentage": 0.01,
            "entry_price": 50000,
            "stop_loss": 49000,
            "commission_rate": 0.001,
        }

        parameters[field_name] = value

        with pytest.raises(ValueError):
            sizer.calculate_quantity(**parameters)

    def test_equal_entry_price_and_stop_loss_raise_error(self):
        with pytest.raises(ValueError):
            sizer.calculate_quantity(
                equity=1000,
                risk_percentage=0.01,
                entry_price=50000,
                stop_loss=50000,
                commission_rate=0.001,
            )

    @pytest.mark.parametrize(
        "field_name",
        [
            "equity",
            "risk_percentage",
            "entry_price",
            "stop_loss",
            "commission_rate",
        ],
    )
    def test_non_numeric_values_raise_type_error(self, field_name):
        parameters = {
            "equity": 1000,
            "risk_percentage": 0.01,
            "entry_price": 50000,
            "stop_loss": 49000,
            "commission_rate": 0.001,
        }

        parameters[field_name] = "invalid"

        with pytest.raises(TypeError):
            sizer.calculate_quantity(**parameters)

    @pytest.mark.parametrize(
        "field_name",
        [
            "equity",
            "risk_percentage",
            "entry_price",
            "stop_loss",
            "commission_rate",
        ],
    )
    def test_boolean_values_raise_type_error(self, field_name):
        parameters = {
            "equity": 1000,
            "risk_percentage": 0.01,
            "entry_price": 50000,
            "stop_loss": 49000,
            "commission_rate": 0.001,
        }

        parameters[field_name] = True

        with pytest.raises(TypeError):
            sizer.calculate_quantity(**parameters)

    @pytest.mark.parametrize(
        "field_name",
        [
            "equity",
            "risk_percentage",
            "entry_price",
            "stop_loss",
            "commission_rate",
        ],
    )
    @pytest.mark.parametrize(
        "value",
        [float("nan"), float("inf"), -float("inf")],
    )
    def test_non_finite_values_raise_value_error(
        self,
        field_name,
        value,
    ):
        parameters = {
            "equity": 1000,
            "risk_percentage": 0.01,
            "entry_price": 50000,
            "stop_loss": 49000,
            "commission_rate": 0.001,
        }

        parameters[field_name] = value

        with pytest.raises(ValueError):
            sizer.calculate_quantity(**parameters)

    def test_calculation_overflow_raises_value_error(self):
        with pytest.raises(
            ValueError,
            match="Position sizing calculation resulted in overflow",
        ):
            sizer.calculate_quantity(
                equity=1e308,
                risk_percentage=0.99,
                entry_price=1e308,
                stop_loss=1e-308,
                commission_rate=0.99,
            )

    def test_calculation_underflow_raises_value_error(self):
        with pytest.raises(
            ValueError,
            match="Calculated quantity must be finite and greater than zero",
        ):
            sizer.calculate_quantity(
                equity=1e-300,
                risk_percentage=1e-10,
                entry_price=1e300,
                stop_loss=1e299,
                commission_rate=0,
            )

    def test_risk_amount_underflow_raises_value_error(self):
        with pytest.raises(
            ValueError,
            match="Calculated risk amount must be greater than zero",
        ):
            sizer.calculate_quantity(
                equity=1e-300,
                risk_percentage=1e-100,
                entry_price=1.0,
                stop_loss=0.5,
                commission_rate=0,
            )

    def test_rejects_integer_too_large_for_float_conversion(self):
        with pytest.raises(ValueError):
            sizer.calculate_quantity(
                equity=10 ** 1000,
                risk_percentage=0.01,
                entry_price=100.0,
                stop_loss=95.0,
                commission_rate=0.001,
            )

    def test_fraction_quantity_overflow_raises_value_error(self):
        with pytest.raises(
            ValueError,
            match="Calculated quantity must be finite and greater than zero",
        ):
            sizer.calculate_quantity(
                equity=Fraction(10**308, 1),
                risk_percentage=Fraction(1, 2),
                entry_price=Fraction(1, 10**308),
                stop_loss=Fraction(2, 10**308),
                commission_rate=Fraction(0, 1),
            )