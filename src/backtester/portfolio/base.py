from abc import ABC, abstractmethod


class BasePositionSizer(ABC):
    """Base interface for position sizing strategies."""

    @abstractmethod
    def calculate_quantity(
        self,
        equity: float,
        risk_percentage: float,
        entry_price: float,
        stop_loss: float,
        commission_rate: float,
    ) -> float:
        """
        Calculate the position quantity.

        Args:
            equity: Current account equity.
            risk_percentage: Fraction of equity allocated to trade risk.
            entry_price: Expected executed entry price.
            stop_loss: Stop-loss price.
            commission_rate: Commission rate applied to both entry and exit.

        Returns:
            Calculated position quantity.
        """
        raise NotImplementedError
    