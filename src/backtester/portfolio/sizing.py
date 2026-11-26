
from math import isfinite
from numbers import Real


class PositionSizer:
    """Calculate position quantity based on risk management rules."""

    @staticmethod
    def calculate_quantity(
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

        Args:
            equity: Current account equity.
            risk_percentage: Fraction of equity allocated to trade risk.
            entry_price: Expected executed entry price.
            stop_loss: Stop-loss price.
            commission_rate: Commission rate applied to both entry and exit.

        Returns:
            Position quantity required to keep estimated loss within
            the specified risk amount, assuming execution at the stop-loss price.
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
                raise TypeError(
                    f"{field_name} must be a real number"
                )

            if not isfinite(value):
                raise ValueError(
                    f"{field_name} must be finite"
                )

        if equity <= 0:
            raise ValueError("equity must be greater than zero")

        if not 0 < risk_percentage < 1:
            raise ValueError(
                "risk_percentage must be between 0 and 1"
            )

        if entry_price <= 0:
            raise ValueError("entry_price must be greater than zero")

        if stop_loss <= 0:
            raise ValueError("stop_loss must be greater than zero")

        if stop_loss == entry_price:
            raise ValueError(
                "stop_loss must differ from entry_price"
            )

        if not 0 <= commission_rate < 1:
            raise ValueError(
                "commission_rate must be between 0 and 1"
            )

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

            if not all(isfinite(value) for value in intermediate_values):
                raise ValueError(
                    "Position sizing calculation resulted in overflow"
                )

            quantity = risk_amount / risk_per_unit

        except OverflowError as exc:
            raise ValueError(
                "Position sizing calculation resulted in overflow"
            ) from exc

        if not isfinite(quantity) or quantity <= 0:
            raise ValueError(
                "Calculated quantity must be finite and greater than zero"
            )

        return quantity
