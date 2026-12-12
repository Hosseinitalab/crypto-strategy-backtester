
from math import isfinite
from numbers import Real


class CollateralPool:
    """Manage collateral allocated to a cross-margin account."""

    def __init__(
        self,
        initial_balance: float = 0.0,
        asset: str = "USDT",
        pool_id: str = "default",
    ) -> None:
        self._validate_amount(initial_balance)

        if initial_balance < 0:
            raise ValueError("initial_balance cannot be negative")

        if not isinstance(asset, str):
            raise TypeError("asset must be a string")

        if not asset.strip():
            raise ValueError("asset cannot be empty")

        if not isinstance(pool_id, str):
            raise TypeError("pool_id must be a string")

        if not pool_id.strip():
            raise ValueError("pool_id cannot be empty")

        self._balance = float(initial_balance)
        self._asset = asset.strip()
        self._pool_id = pool_id.strip()

    @staticmethod
    def _validate_amount(amount: Real) -> None:
        if isinstance(amount, bool) or not isinstance(amount, Real):
            raise TypeError("amount must be a real number")

        try:
            finite = isfinite(amount)
        except OverflowError:
            finite = False

        if not finite:
            raise ValueError("amount must be finite")

    @property
    def balance(self) -> float:
        """Return the current collateral balance."""
        return self._balance

    @property
    def asset(self) -> str:
        """Return the collateral asset."""
        return self._asset

    @property
    def pool_id(self) -> str:
        """Return the pool identifier."""
        return self._pool_id

    def _deposit(self, amount: float) -> None:
        """Increase the pool balance. Intended for Portfolio use."""
        self._validate_amount(amount)
        amount = float(amount)

        if amount <= 0:
            raise ValueError("deposit amount must be greater than zero")

        new_balance = self._balance + amount

        if not isfinite(new_balance):
            raise ValueError("Deposit would cause balance overflow")

        self._balance = new_balance

    def _withdraw(self, amount: float) -> None:
        """Decrease the pool balance. Intended for Portfolio use."""
        self._validate_amount(amount)
        amount = float(amount)

        if amount <= 0:
            raise ValueError("withdrawal amount must be greater than zero")

        if amount > self._balance:
            raise ValueError("Insufficient collateral balance")

        new_balance = self._balance - amount

        new_balance = self._balance - amount
        self._balance = new_balance
