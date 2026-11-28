from math import isfinite

from backtester.analytics.models import OpenPositionMetrics
from backtester.portfolio.position import Position


class PositionAnalyzer:

    def analyze(
        self,
        position: Position | None,
        current_price: float | None,
    ) -> OpenPositionMetrics:

        if position is None:
            if current_price is not None:
                raise ValueError(
                    "current_price must be None when position is None"
                )

            return OpenPositionMetrics(
                has_open_position=False,
                side=None,
                quantity=None,
                entry_price=None,
                current_price=None,
                margin=None,
                unrealized_pnl=0.0,
                return_percentage=None,
            )

        if not isinstance(position, Position):
            raise TypeError("position must be a Position or None")

        if current_price is None:
            raise ValueError(
                "current_price is required when position is open"
            )

        unrealized_pnl = position.calculate_unrealized_pnl(
            current_price
        )

        margin = position.margin

        try:
            return_percentage = unrealized_pnl / margin
        except OverflowError:
            raise ValueError(
                "Return percentage calculation overflowed"
            ) from None

        if not isfinite(return_percentage):
            raise ValueError(
                "Return percentage must be finite"
            )

        return OpenPositionMetrics(
            has_open_position=True,
            side=position.side,
            quantity=position.quantity,
            entry_price=position.entry_price,
            current_price=current_price,
            margin=margin,
            unrealized_pnl=unrealized_pnl,
            return_percentage=return_percentage,
        )