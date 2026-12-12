from math import isfinite, isclose, inf
from numbers import Real
from abc import ABC, abstractmethod

from backtester.portfolio.margin_models import MarginSnapshot
from backtester.core.exceptions import InvalidParameterError



class WithdrawalPolicy(ABC):
    """Interface for cross-margin collateral withdrawal policies."""

    @abstractmethod
    def can_withdraw(
        self,
        snapshot: MarginSnapshot,
        withdrawal_amount: float,
        safety_buffer: float = 0.0,
    ) -> bool:
        """Determine whether a withdrawal is allowed."""
        raise NotImplementedError

    @staticmethod
    def _validate_snapshot(snapshot: MarginSnapshot) -> None:
        """Validate the integrity and internal consistency of a margin snapshot."""

        if not isinstance(snapshot, MarginSnapshot):
            raise TypeError("snapshot must be a MarginSnapshot")

        numeric_fields = (
            "balance",
            "unrealized_pnl",
            "equity",
            "used_margin",
            "free_margin",
            "maintenance_margin",
            "liquidation_fee_reserve",
            "margin_ratio",
        )

        # Validate numeric types and finite values.
        for field_name in numeric_fields:
            value = getattr(snapshot, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be a real number")

            if field_name == "margin_ratio" and value == inf:
                if snapshot.equity <= 0:
                    continue

                raise InvalidParameterError(
                    "margin_ratio must be finite when equity is positive"
                )

            try:
                finite = isfinite(value)
            except OverflowError:
                finite = False

            if not finite:
                raise InvalidParameterError(
                    f"{field_name} must be finite"
                )

        # Validate non-negative fields.
        non_negative_fields = (
            "balance",
            "used_margin",
            "maintenance_margin",
            "liquidation_fee_reserve",
        )

        for field_name in non_negative_fields:
            if getattr(snapshot, field_name) < 0:
                raise InvalidParameterError(
                    f"{field_name} cannot be negative"
                )

        # Validate optional market price.
        if snapshot.market_price is not None:
            if (
                isinstance(snapshot.market_price, bool)
                or not isinstance(snapshot.market_price, Real)
            ):
                raise TypeError("market_price must be a real number or None")

            if not isfinite(snapshot.market_price) or snapshot.market_price <= 0:
                raise InvalidParameterError(
                    "market_price must be finite and greater than zero"
                )

        # Validate optional liquidation price.
        if snapshot.liquidation_price is not None:
            if (
                isinstance(snapshot.liquidation_price, bool)
                or not isinstance(snapshot.liquidation_price, Real)
            ):
                raise TypeError(
                    "liquidation_price must be a real number or None"
                )

            if (
                not isfinite(snapshot.liquidation_price)
                or snapshot.liquidation_price <= 0
            ):
                raise InvalidParameterError(
                    "liquidation_price must be finite and greater than zero"
                )

        # Validate account equity.
        expected_equity = snapshot.balance + snapshot.unrealized_pnl

        if not isfinite(expected_equity):
            raise InvalidParameterError("Invalid equity calculation")

        if not isclose(
            snapshot.equity,
            expected_equity,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise InvalidParameterError(
                "Snapshot equity is inconsistent with balance and unrealized_pnl"
            )

        # Validate free margin.
        expected_free_margin = snapshot.equity - snapshot.used_margin

        if not isfinite(expected_free_margin):
            raise InvalidParameterError("Invalid free margin calculation")

        if not isclose(
            snapshot.free_margin,
            expected_free_margin,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise InvalidParameterError(
                "Snapshot free_margin is inconsistent with equity and used_margin"
            )

        # Validate margin ratio.
        expected_margin_ratio = (
            snapshot.maintenance_margin / snapshot.equity
            if snapshot.equity > 0
            else inf
        )

        if snapshot.margin_ratio != inf and not isclose(
            snapshot.margin_ratio,
            expected_margin_ratio,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise InvalidParameterError(
                "Snapshot margin_ratio is inconsistent with account values"
            )

        if snapshot.equity <= 0 and snapshot.margin_ratio != inf:
            raise InvalidParameterError(
                "margin_ratio must be infinity when equity is not positive"
            )


class ConservativeWithdrawalPolicy(WithdrawalPolicy):
    """Allow withdrawals only when account risk remains conservative."""

    def can_withdraw(
        self,
        snapshot: MarginSnapshot,
        withdrawal_amount: float,
        safety_buffer: float = 0.0,
    ) -> bool:

        self._validate_snapshot(snapshot)

        self._validate_amount(withdrawal_amount, "withdrawal_amount")
        self._validate_amount(safety_buffer, "safety_buffer")

        if withdrawal_amount <= 0:
            raise InvalidParameterError(
                "withdrawal_amount must be greater than zero"
            )

        equity_after = snapshot.equity - withdrawal_amount
        free_margin_after = snapshot.free_margin - withdrawal_amount

        required_equity = (
            snapshot.maintenance_margin
            + snapshot.liquidation_fee_reserve
            + safety_buffer
        )

        return (
            isfinite(equity_after)
            and isfinite(free_margin_after)
            and isfinite(required_equity)
            and equity_after > required_equity
            and free_margin_after >= 0
        )

    @staticmethod
    def _validate_amount(value: Real, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")

        try:
            finite = isfinite(value)
        except OverflowError:
            finite = False

        if not finite or value < 0:
            raise InvalidParameterError(
                f"{name} must be finite and non-negative"
            )


class MaintenanceOnlyWithdrawalPolicy(WithdrawalPolicy):
    """Allow withdrawals as long as maintenance requirements are met."""

    def can_withdraw(
        self,
        snapshot: MarginSnapshot,
        withdrawal_amount: float,
        safety_buffer: float = 0.0,
    ) -> bool:

        self._validate_snapshot(snapshot)

        ConservativeWithdrawalPolicy._validate_amount(
            withdrawal_amount,
            "withdrawal_amount",
        )
        ConservativeWithdrawalPolicy._validate_amount(
            safety_buffer,
            "safety_buffer",
        )

        if withdrawal_amount <= 0:
            raise InvalidParameterError(
                "withdrawal_amount must be greater than zero"
            )

        equity_after = snapshot.equity - withdrawal_amount

        required_equity = (
            snapshot.maintenance_margin + safety_buffer
        )

        return (
            isfinite(equity_after)
            and isfinite(required_equity)
            and equity_after > required_equity
        )
