
import pytest

from backtester.core.exceptions import InvalidParameterError
from backtester.portfolio.withdrawal_policy import (
    ConservativeWithdrawalPolicy,
    MaintenanceOnlyWithdrawalPolicy,
)
from backtester.portfolio.withdrawal_policy_factory import (
    WithdrawalPolicyFactory,
)


class TestWithdrawalPolicyFactory:

    def test_create_conservative_policy(self):
        policy = WithdrawalPolicyFactory.create("conservative")

        assert isinstance(policy, ConservativeWithdrawalPolicy)

    def test_create_maintenance_only_policy(self):
        policy = WithdrawalPolicyFactory.create("maintenance_only")

        assert isinstance(policy, MaintenanceOnlyWithdrawalPolicy)

    @pytest.mark.parametrize(
        "policy_name",
        ["invalid", "", "CONSERVATIVE"],
    )
    def test_rejects_unsupported_policy(self, policy_name):
        with pytest.raises(InvalidParameterError):
            WithdrawalPolicyFactory.create(policy_name)

    @pytest.mark.parametrize(
        "policy_name",
        [None, 123, True],
    )
    def test_rejects_non_string_policy_name(self, policy_name):
        with pytest.raises(TypeError):
            WithdrawalPolicyFactory.create(policy_name)
