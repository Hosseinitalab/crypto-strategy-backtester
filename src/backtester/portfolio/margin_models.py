
from dataclasses import dataclass


@dataclass(frozen=True)
class MarginSnapshot:
    """Immutable snapshot of a cross-margin account."""

    balance: float
    market_price: float | None

    unrealized_pnl: float
    equity: float

    used_margin: float
    free_margin: float

    maintenance_margin: float
    liquidation_fee_reserve: float

    margin_ratio: float
    liquidation_price: float | None
