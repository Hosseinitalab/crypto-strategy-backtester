
from math import isfinite
from numbers import Real

from backtester.core.exceptions import InvalidParameterError
from backtester.core.signals import PositionSide
from backtester.portfolio.margin_models import MarginSnapshot


class AccountMarginEngine:
    """Calculate account-level cross-margin metrics."""

    def __init__(
        self,
        maintenance_margin_rate: float,
        liquidation_fee_rate: float,
    ) -> None:
        self._validate_rate(
            maintenance_margin_rate,
            "maintenance_margin_rate",
        )
        self._validate_rate(
            liquidation_fee_rate,
            "liquidation_fee_rate",
        )

        if maintenance_margin_rate + liquidation_fee_rate >= 1:
            raise InvalidParameterError(
                "The sum of maintenance margin and liquidation "
                "fee rates must be less than 1"
            )

        self._maintenance_margin_rate = float(
            maintenance_margin_rate
        )
        self._liquidation_fee_rate = float(
            liquidation_fee_rate
        )

    @staticmethod
    def _validate_rate(value: Real, name: str) -> None:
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

    @property
    def maintenance_margin_rate(self) -> float:
        return self._maintenance_margin_rate

    @property
    def liquidation_fee_rate(self) -> float:
        return self._liquidation_fee_rate

    @staticmethod
    def _validate_non_negative_amount(value: Real, name: str) -> None:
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

    @staticmethod
    def _validate_market_price(market_price: Real) -> None:
        if isinstance(market_price, bool) or not isinstance(
            market_price, Real
        ):
            raise TypeError("market_price must be a real number")

        try:
            finite = isfinite(market_price)
        except OverflowError:
            finite = False

        if not finite or market_price <= 0:
            raise InvalidParameterError(
                "market_price must be finite and greater than zero"
            )

    def calculate_unrealized_pnl(
        self,
        position,
        market_price: float,
    ) -> float:
        self._validate_market_price(market_price)

        if position is None:
            return 0.0

        return position.calculate_unrealized_pnl(market_price)

    def calculate_equity(
        self,
        pool_balance: float,
        unrealized_pnl: float,
    ) -> float:
        self._validate_non_negative_amount(pool_balance, "pool_balance")

        if isinstance(unrealized_pnl, bool) or not isinstance(
            unrealized_pnl, Real
        ):
            raise TypeError("unrealized_pnl must be a real number")

        try:
            finite = isfinite(unrealized_pnl)
        except OverflowError:
            finite = False

        if not finite:
            raise InvalidParameterError(
                "unrealized_pnl must be finite"
            )

        equity = pool_balance + unrealized_pnl

        if not isfinite(equity):
            raise InvalidParameterError(
                "equity calculation produced a non-finite result"
            )

        return equity

    @staticmethod
    def calculate_used_margin(position) -> float:
        if position is None:
            return 0.0

        return position.margin

    def calculate_free_margin(
        self,
        equity: float,
        used_margin: float,
    ) -> float:
        if isinstance(equity, bool) or not isinstance(equity, Real):
            raise TypeError("equity must be a real number")

        try:
            finite = isfinite(equity)
        except OverflowError:
            finite = False

        if not finite:
            raise InvalidParameterError("equity must be finite")

        self._validate_non_negative_amount(used_margin, "used_margin")

        free_margin = equity - used_margin

        if not isfinite(free_margin):
            raise InvalidParameterError(
                "free margin calculation produced a non-finite result"
            )

        return free_margin

    def calculate_maintenance_margin(
        self,
        position,
        market_price: float,
    ) -> float:
        self._validate_market_price(market_price)

        if position is None:
            return 0.0

        current_notional = position.quantity * market_price

        result = current_notional * self._maintenance_margin_rate

        if not isfinite(result):
            raise InvalidParameterError(
                "maintenance margin calculation produced a non-finite result"
            )

        return result

    def calculate_liquidation_fee_reserve(
        self,
        position,
        market_price: float,
    ) -> float:
        self._validate_market_price(market_price)

        if position is None:
            return 0.0

        current_notional = position.quantity * market_price

        result = current_notional * self._liquidation_fee_rate

        if not isfinite(result):
            raise InvalidParameterError(
                "liquidation fee reserve calculation produced a non-finite result"
            )

        return result

    def calculate_liquidation_price(
        self,
        pool_balance: float,
        position,
    ) -> float | None:
        self._validate_non_negative_amount(pool_balance, "pool_balance")

        if position is None:
            return None

        quantity = position.quantity
        entry_price = position.entry_price

        if position.side == PositionSide.LONG:
            numerator = quantity * entry_price - pool_balance
            denominator = quantity * (
                1.0
                - self._maintenance_margin_rate
                - self._liquidation_fee_rate
            )
        else:
            numerator = pool_balance + quantity * entry_price
            denominator = quantity * (
                1.0
                + self._maintenance_margin_rate
                + self._liquidation_fee_rate
            )

        if not isfinite(numerator) or not isfinite(denominator):
            raise InvalidParameterError(
                "liquidation price calculation produced a non-finite intermediate result"
            )

        if denominator <= 0:
            raise InvalidParameterError(
                "liquidation price denominator must be positive"
            )

        result = numerator / denominator

        if not isfinite(result):
            raise InvalidParameterError(
                "liquidation price calculation produced a non-finite result"
            )

        if result <= 0:
            return None

        return result

    def calculate_snapshot(
        self,
        pool_balance: float,
        position,
        market_price: float | None,
    ):
        self._validate_non_negative_amount(
            pool_balance,
            "pool_balance",
        )

        if position is None:
            if market_price is not None:
                self._validate_market_price(market_price)

            unrealized_pnl = 0.0
            equity = pool_balance
            used_margin = 0.0
            free_margin = equity
            maintenance_margin = 0.0
            liquidation_fee_reserve = 0.0
            margin_ratio = 0.0 if equity > 0 else float("inf")
            liquidation_price = None

        else:
            if market_price is None:
                raise InvalidParameterError(
                    "market_price is required when a position is open"
                )

            self._validate_market_price(market_price)

            unrealized_pnl = self.calculate_unrealized_pnl(
                position,
                market_price,
            )

            equity = self.calculate_equity(
                pool_balance,
                unrealized_pnl,
            )

            used_margin = self.calculate_used_margin(position)

            free_margin = self.calculate_free_margin(
                equity,
                used_margin,
            )

            maintenance_margin = self.calculate_maintenance_margin(
                position,
                market_price,
            )

            liquidation_fee_reserve = (
                self.calculate_liquidation_fee_reserve(
                    position,
                    market_price,
                )
            )

            margin_ratio = (
                maintenance_margin / equity
                if equity > 0
                else float("inf")
            )

            liquidation_price = self.calculate_liquidation_price(
                pool_balance,
                position,
            )

        return MarginSnapshot(
            balance=float(pool_balance),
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

    def is_liquidation_required(
        self,
        equity: float,
        maintenance_margin: float,
        liquidation_fee_reserve: float,
    ) -> bool:
        """Determine whether the cross-margin account must be liquidated."""

        if isinstance(equity, bool) or not isinstance(equity, Real):
            raise TypeError("equity must be a real number")

        try:
            equity_is_finite = isfinite(equity)
        except OverflowError:
            equity_is_finite = False

        if not equity_is_finite:
            raise InvalidParameterError("equity must be finite")

        self._validate_non_negative_amount(
            maintenance_margin,
            "maintenance_margin",
        )

        self._validate_non_negative_amount(
            liquidation_fee_reserve,
            "liquidation_fee_reserve",
        )

        required_equity = maintenance_margin + liquidation_fee_reserve

        if not isfinite(required_equity):
            raise InvalidParameterError("Required equity must be finite")

        return equity <= required_equity
