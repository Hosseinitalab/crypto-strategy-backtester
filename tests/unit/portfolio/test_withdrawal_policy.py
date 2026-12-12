
import pytest

from dataclasses import replace
from math import inf, nan

from backtester.portfolio.margin_models import MarginSnapshot
from backtester.core.exceptions import InvalidParameterError
from backtester.portfolio.withdrawal_policy import (
    ConservativeWithdrawalPolicy,
    WithdrawalPolicy,
    MaintenanceOnlyWithdrawalPolicy,
)


def test_withdrawal_policy_is_abstract():
    with pytest.raises(TypeError):
        WithdrawalPolicy()

def create_snapshot(
    balance=None,
    market_price=50000.0,
    unrealized_pnl=0.0,
    equity=3000.0,
    used_margin=500.0,
    free_margin=None,
    maintenance_margin=25.0,
    liquidation_fee_reserve=25.0,
    margin_ratio=None,
    liquidation_price=45000.0,
):
    if balance is None:
        balance = equity - unrealized_pnl

    if free_margin is None:
        free_margin = equity - used_margin

    if margin_ratio is None:
        margin_ratio = (
            maintenance_margin / equity if equity > 0 else float("inf")
        )

    return MarginSnapshot(
        balance=balance,
        market_price=market_price,
        unrealized_pnl=unrealized_pnl,
        equity=equity,
        used_margin=used_margin,
        free_margin=free_margin,
        maintenance_margin=maintenance_margin,
        liquidation_fee_reserve=liquidation_fee_reserve,
        margin_ratio=margin_ratio,
        liquidation_price=liquidation_price,
    )



class TestConservativeWithdrawalPolicy:

    def test_withdrawal_is_allowed(self):
        policy = ConservativeWithdrawalPolicy()
        snapshot = create_snapshot()

        assert policy.can_withdraw(snapshot, 1000.0) is True

    def test_withdrawal_is_rejected_when_free_margin_becomes_negative(self):
        policy = ConservativeWithdrawalPolicy()
        snapshot = create_snapshot(
            free_margin=500.0,
            equity=1000.0,
            maintenance_margin=25.0,
            liquidation_fee_reserve=25.0,
        )

        assert policy.can_withdraw(snapshot, 600.0) is False

    def test_withdrawal_is_rejected_at_exact_equity_requirement(self):
        policy = ConservativeWithdrawalPolicy()
        snapshot = create_snapshot()

        # 3000 - 2950 = 50
        # Maintenance Margin + Fee Reserve = 50
        assert policy.can_withdraw(snapshot, 2950.0) is False

    def test_safety_buffer_is_applied(self):
        policy = ConservativeWithdrawalPolicy()
        snapshot = create_snapshot()

        assert policy.can_withdraw(
            snapshot,
            withdrawal_amount=2900.0,
            safety_buffer=100.0,
        ) is False

    def test_rejects_non_snapshot_input(self):
        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(TypeError):
            policy.can_withdraw(None, 100.0)

    def test_rejects_inconsistent_snapshot(self):
        policy = ConservativeWithdrawalPolicy()
        snapshot = create_snapshot(free_margin=2600.0)

        with pytest.raises(InvalidParameterError):
            policy.can_withdraw(snapshot, 100.0)


class TestMaintenanceOnlyWithdrawalPolicy:

    def test_withdrawal_is_allowed(self):
        policy = MaintenanceOnlyWithdrawalPolicy()
        snapshot = create_snapshot()

        assert policy.can_withdraw(snapshot, 1000.0) is True

    def test_withdrawal_is_allowed_even_when_free_margin_becomes_negative(self):
        policy = MaintenanceOnlyWithdrawalPolicy()
        snapshot = create_snapshot(
            free_margin=500.0,
            equity=1000.0,
            maintenance_margin=25.0,
            liquidation_fee_reserve=25.0,
        )

        assert policy.can_withdraw(snapshot, 600.0) is True

    def test_withdrawal_is_rejected_at_exact_maintenance_requirement(self):
        policy = MaintenanceOnlyWithdrawalPolicy()
        snapshot = create_snapshot()

        # 3000 - 2975 = 25
        assert policy.can_withdraw(snapshot, 2975.0) is False

    def test_safety_buffer_is_applied(self):
        policy = MaintenanceOnlyWithdrawalPolicy()
        snapshot = create_snapshot()

        assert policy.can_withdraw(
            snapshot,
            withdrawal_amount=2900.0,
            safety_buffer=100.0,
        ) is False

    def test_rejects_non_snapshot_input(self):
        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(TypeError):
            policy.can_withdraw(None, 100.0)

    def test_rejects_inconsistent_snapshot(self):
        policy = ConservativeWithdrawalPolicy()
        snapshot = create_snapshot(free_margin=2600.0)

        with pytest.raises(InvalidParameterError):
            policy.can_withdraw(snapshot, 100.0)


class TestSnapshotValidation:

    @pytest.mark.parametrize(
        "field_name, invalid_value",
        [
            ("balance", -1.0),
            ("used_margin", -1.0),
            ("maintenance_margin", -1.0),
            ("liquidation_fee_reserve", -1.0),
        ],
    )
    def test_rejects_negative_non_negative_fields(
        self, field_name, invalid_value
    ):
        snapshot = replace(
            create_snapshot(),
            **{field_name: invalid_value},
        )

        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(InvalidParameterError):
            policy.can_withdraw(snapshot, 100.0)

    @pytest.mark.parametrize(
        "field_name, invalid_value",
        [
            ("balance", True),
            ("unrealized_pnl", False),
            ("equity", True),
            ("used_margin", False),
            ("free_margin", True),
            ("maintenance_margin", False),
            ("liquidation_fee_reserve", True),
            ("margin_ratio", False),
        ],
    )
    def test_rejects_boolean_numeric_fields(
        self, field_name, invalid_value
    ):
        snapshot = replace(
            create_snapshot(),
            **{field_name: invalid_value},
        )

        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(TypeError):
            policy.can_withdraw(snapshot, 100.0)

    @pytest.mark.parametrize(
        "field_name",
        [
            "balance",
            "unrealized_pnl",
            "equity",
            "used_margin",
            "free_margin",
            "maintenance_margin",
            "liquidation_fee_reserve",
            "margin_ratio",
        ],
    )
    def test_rejects_nan_numeric_fields(self, field_name):
        snapshot = replace(
            create_snapshot(),
            **{field_name: nan},
        )

        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(InvalidParameterError):
            policy.can_withdraw(snapshot, 100.0)

    def test_rejects_inconsistent_equity(self):
        snapshot = replace(
            create_snapshot(),
            equity=2500.0,
        )

        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(InvalidParameterError):
            policy.can_withdraw(snapshot, 100.0)

    def test_rejects_inconsistent_margin_ratio(self):
        snapshot = replace(
            create_snapshot(),
            margin_ratio=0.5,
        )

        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(InvalidParameterError):
            policy.can_withdraw(snapshot, 100.0)

    def test_rejects_infinite_margin_ratio_when_equity_is_positive(self):
        snapshot = replace(
            create_snapshot(),
            margin_ratio=inf,
        )

        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(InvalidParameterError):
            policy.can_withdraw(snapshot, 100.0)

    def test_rejects_finite_margin_ratio_when_equity_is_not_positive(self):
        snapshot = create_snapshot(
            balance=0.0,
            equity=0.0,
            used_margin=0.0,
            free_margin=0.0,
            maintenance_margin=25.0,
            margin_ratio=0.0,
        )

        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(InvalidParameterError):
            policy.can_withdraw(snapshot, 100.0)

    @pytest.mark.parametrize(
        "field_name, invalid_value",
        [
            ("market_price", 0.0),
            ("market_price", -1.0),
            ("liquidation_price", 0.0),
            ("liquidation_price", -1.0),
        ],
    )
    def test_rejects_invalid_optional_prices(
        self, field_name, invalid_value
    ):
        snapshot = replace(
            create_snapshot(),
            **{field_name: invalid_value},
        )

        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(InvalidParameterError):
            policy.can_withdraw(snapshot, 100.0)

    @pytest.mark.parametrize(
        "field_name",
        ["market_price", "liquidation_price"],
    )
    def test_rejects_boolean_optional_prices(self, field_name):
        snapshot = replace(
            create_snapshot(),
            **{field_name: True},
        )

        policy = ConservativeWithdrawalPolicy()

        with pytest.raises(TypeError):
            policy.can_withdraw(snapshot, 100.0)
