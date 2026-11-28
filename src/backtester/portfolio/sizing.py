
from math import isfinite
from numbers import Real

from backtester.portfolio.base import BasePositionSizer


def _is_finite(value: Real) -> bool:
    """Return whether a real number is finite, handling float conversion overflow."""
    try:
        return isfinite(value)
    except OverflowError:
        return False


class RiskBasedPositionSizer(BasePositionSizer):
    """Calculate position quantity based on risk management rules."""

    def calculate_quantity(
        self,
        equity: float,
        risk_percentage: float,
        entry_price: float,
        stop_loss: float,
        commission_rate: float,
    ) -> float:
        """
        Calculate position quantity based on a fixed risk percentage.

        The calculation includes estimated entry and exit commissions,
        but does not account for slippage or margin requirements.
        """

        values = {
            "equity": equity,
            "risk_percentage": risk_percentage,
            "entry_price": entry_price,
            "stop_loss": stop_loss,
            "commission_rate": commission_rate,
        }

        for field_name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be a real number")

            if not _is_finite(value):
                raise ValueError(
                    f"{field_name} must be finite and representable as a float"
                )

        if equity <= 0:
            raise ValueError("equity must be greater than zero")

        if not 0 < risk_percentage < 1:
            raise ValueError("risk_percentage must be between 0 and 1")

        if entry_price <= 0:
            raise ValueError("entry_price must be greater than zero")

        if stop_loss <= 0:
            raise ValueError("stop_loss must be greater than zero")

        if stop_loss == entry_price:
            raise ValueError("stop_loss must differ from entry_price")

        if not 0 <= commission_rate < 1:
            raise ValueError("commission_rate must be between 0 and 1")

        try:
            risk_amount = equity * risk_percentage

            if risk_amount <= 0:
                raise ValueError(
                    "Calculated risk amount must be greater than zero"
                )

            price_risk = abs(entry_price - stop_loss)

            entry_commission = entry_price * commission_rate
            exit_commission = stop_loss * commission_rate

            risk_per_unit = (
                price_risk
                + entry_commission
                + exit_commission
            )

            intermediate_values = (
                risk_amount,
                price_risk,
                entry_commission,
                exit_commission,
                risk_per_unit,
            )

            if not all(_is_finite(value) for value in intermediate_values):
                raise ValueError(
                    "Position sizing calculation resulted in overflow"
                )

            if risk_per_unit <= 0:
                raise ValueError(
                    "Calculated risk per unit must be greater than zero"
                )

            quantity = risk_amount / risk_per_unit

        except OverflowError as exc:
            raise ValueError(
                "Position sizing calculation resulted in overflow"
            ) from exc

        if not _is_finite(quantity) or quantity <= 0:
            raise ValueError(
                "Calculated quantity must be finite and greater than zero"
            )

        return quantity
