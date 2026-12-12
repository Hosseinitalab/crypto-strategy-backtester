
from backtester.core.exceptions import InvalidParameterError
from backtester.portfolio.withdrawal_policy import (
    ConservativeWithdrawalPolicy,
    MaintenanceOnlyWithdrawalPolicy,
    WithdrawalPolicy,
)


class WithdrawalPolicyFactory:
    """Create withdrawal policies based on configuration."""

    @staticmethod
    def create(policy_name: str) -> WithdrawalPolicy:
        if not isinstance(policy_name, str):
            raise TypeError("policy_name must be a string")

        policies = {
            "conservative": ConservativeWithdrawalPolicy,
            "maintenance_only": MaintenanceOnlyWithdrawalPolicy,
        }

        policy_class = policies.get(policy_name)

        if policy_class is None:
            raise InvalidParameterError(
                f"Unsupported withdrawal policy: {policy_name}"
            )

        return policy_class()
