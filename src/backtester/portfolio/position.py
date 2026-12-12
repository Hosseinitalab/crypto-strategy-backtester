
from dataclasses import dataclass
from datetime import datetime
from numbers import Real
from math import isclose, isfinite
from backtester.core.signals import PositionSide


@dataclass(frozen=True)
class Position:
    side: PositionSide
    quantity: float

    entry_price: float
    entry_timestamp: datetime
    entry_signal_timestamp: datetime
    entry_requested_price: float
    entry_slippage: float
    entry_commission: float

    stop_loss: float
    take_profit: float | None

    leverage: float

    def __post_init__(self):
        if not isinstance(self.side, PositionSide):
            raise TypeError("side must be a PositionSide")

        # Validate timestamps.
        for field_name in (
            "entry_timestamp",
            "entry_signal_timestamp",
        ):
            timestamp = getattr(self, field_name)

            if not isinstance(timestamp, datetime):
                raise TypeError(f"{field_name} must be a datetime")

            if (
                timestamp.tzinfo is None
                or timestamp.utcoffset() is None
            ):
                raise ValueError(
                    f"{field_name} must be timezone-aware"
                )

        if self.entry_signal_timestamp > self.entry_timestamp:
            raise ValueError(
                "entry_signal_timestamp cannot be later than entry_timestamp"
            )

        # Validate strictly positive numeric fields.
        for field_name in (
            "quantity",
            "entry_price",
            "entry_requested_price",
            "stop_loss",
            "leverage",
        ):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be a real number")

            try:
                finite = isfinite(value)
            except OverflowError:
                finite = False

            if not finite or value <= 0:
                raise ValueError(
                    f"{field_name} must be finite and greater than zero"
                )

            if field_name == "leverage" and value < 1:
                raise ValueError(
                    "leverage must be greater than or equal to 1"
                )

        # Validate non-negative numeric fields.
        for field_name in (
            "entry_slippage",
            "entry_commission",
        ):
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field_name} must be a real number")

            try:
                finite = isfinite(value)
            except OverflowError:
                finite = False

            if not finite or value < 0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative"
                )

        # Validate take profit.
        if self.take_profit is not None:
            if isinstance(self.take_profit, bool) or not isinstance(
                self.take_profit, Real
            ):
                raise TypeError("take_profit must be a real number or None")

            try:
                finite = isfinite(self.take_profit)
            except OverflowError:
                finite = False

            if not finite or self.take_profit <= 0:
                raise ValueError(
                    "take_profit must be finite and greater than zero"
                )

        # Validate stop-loss and take-profit direction.
        if self.side == PositionSide.LONG:
            if self.stop_loss >= self.entry_price:
                raise ValueError(
                    "LONG stop_loss must be below entry_price"
                )

            if (
                self.take_profit is not None
                and self.take_profit <= self.entry_price
            ):
                raise ValueError(
                    "LONG take_profit must be above entry_price"
                )

        elif self.side == PositionSide.SHORT:
            if self.stop_loss <= self.entry_price:
                raise ValueError(
                    "SHORT stop_loss must be above entry_price"
                )

            if (
                self.take_profit is not None
                and self.take_profit >= self.entry_price
            ):
                raise ValueError(
                    "SHORT take_profit must be below entry_price"
                )

        # Validate entry slippage consistency.
        try:
            expected_entry_slippage = (
                abs(self.entry_price - self.entry_requested_price)
                * self.quantity
            )
        except OverflowError:
            raise ValueError(
                "Entry slippage calculation resulted in overflow"
            ) from None

        if not isfinite(expected_entry_slippage):
            raise ValueError(
                "Entry slippage calculation resulted in a non-finite value"
            )

        if not isclose(
            self.entry_slippage,
            expected_entry_slippage,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "entry_slippage must equal "
                "abs(entry_price - entry_requested_price) * quantity"
            )

    @staticmethod
    def _validate_finite_result(value: float, name: str) -> float:
        try:
            finite = isfinite(value)
        except OverflowError:
            finite = False

        if not finite:
            raise ValueError(
                f"{name} calculation resulted in a non-finite value"
            )

        return value

    @property
    def notional_value(self) -> float:
        try:
            result = self.quantity * self.entry_price
        except OverflowError as exc:
            raise ValueError(
                "Notional value calculation overflowed"
            ) from exc

        return self._validate_finite_result(
            result, "Notional value"
        )

    @property
    def margin(self) -> float:
        try:
            result = self.notional_value / self.leverage
        except OverflowError as exc:
            raise ValueError(
                "Margin calculation overflowed"
            ) from exc

        return self._validate_finite_result(
            result, "Margin"
        )

    def calculate_liquidation_price(
        self,
        maintenance_margin_rate: float,
        liquidation_fee_rate: float,
    ) -> float | None:
        """Calculate the estimated liquidation price.

        The calculation assumes:
        - Isolated margin.
        - Initial margin = entry notional / leverage.
        - Maintenance margin and liquidation fee are calculated
        as percentages of the current position notional.

        Returns None for a LONG position with leverage 1,
        because no positive, finite liquidation price exists
        under this model.
        """

        rates = {
            "maintenance_margin_rate": maintenance_margin_rate,
            "liquidation_fee_rate": liquidation_fee_rate,
        }

        for field_name, value in rates.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{field_name} must be a real number"
                )

            try:
                finite = isfinite(value)
            except OverflowError:
                finite = False

            if not finite or value < 0:
                raise ValueError(
                    f"{field_name} must be finite and non-negative"
                )

        total_rate = (
            maintenance_margin_rate + liquidation_fee_rate
        )

        if not isfinite(total_rate) or total_rate >= 1:
            raise ValueError(
                "The sum of maintenance margin and liquidation "
                "fee rates must be less than 1"
            )

        if (
            self.leverage == 1
            and self.side == PositionSide.LONG
        ):
            return None

        try:
            if self.side == PositionSide.LONG:
                numerator = (
                    self.entry_price
                    * (1 - 1 / self.leverage)
                )
                denominator = 1 - total_rate

            else:
                numerator = (
                    self.entry_price
                    * (1 + 1 / self.leverage)
                )
                denominator = 1 + total_rate

            result = numerator / denominator

        except OverflowError as exc:
            raise ValueError(
                "Liquidation price calculation overflowed"
            ) from exc

        result = self._validate_finite_result(
            result, "Liquidation price"
        )

        if result <= 0:
            raise ValueError(
                "Liquidation price must be greater than zero"
            )

        return result

    def calculate_unrealized_pnl(self, current_price: float) -> float:
        if isinstance(current_price, bool) or not isinstance(
            current_price, Real
        ):
            raise TypeError("current_price must be a real number")

        try:
            finite = isfinite(current_price)
        except OverflowError:
            finite = False

        if not finite or current_price <= 0:
            raise ValueError(
                "current_price must be finite and greater than zero"
            )

        try:
            if self.side == PositionSide.LONG:
                result = (
                    current_price - self.entry_price
                ) * self.quantity
            else:
                result = (
                    self.entry_price - current_price
                ) * self.quantity

        except OverflowError as exc:
            raise ValueError(
                "Unrealized PnL calculation overflowed"
            ) from exc

        return self._validate_finite_result(
            result, "Unrealized PnL"
        )
