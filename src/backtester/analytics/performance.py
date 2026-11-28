
from math import isfinite

from backtester.engine.models import BacktestResult
from backtester.analytics.models import PerformanceMetrics


def _is_finite(value: float) -> bool:
    try:
        return isfinite(value)
    except OverflowError:
        return False


class PerformanceAnalyzer:
    """Calculate account and closed-trade performance metrics."""

    def analyze(
        self,
        result: BacktestResult,
    ) -> PerformanceMetrics:

        if not isinstance(result, BacktestResult):
            raise TypeError(
                "result must be a BacktestResult instance"
            )

        initial_balance = result.initial_balance
        final_balance = result.final_balance
        final_equity = result.final_equity

        # Account-level performance.
        net_profit = final_equity - initial_balance
        total_return = net_profit / initial_balance

        # Closed-trade performance.
        gross_profit = sum(
            trade.gross_pnl
            for trade in result.trades
            if trade.gross_pnl > 0
        )

        gross_loss = sum(
            -trade.gross_pnl
            for trade in result.trades
            if trade.gross_pnl < 0
        )

        closed_trade_net_profit = sum(
            trade.net_pnl
            for trade in result.trades
        )

        # Profit Factor.
        profit_factor = (
            gross_profit / gross_loss
            if gross_loss > 0
            else None
        )

        calculated_values = {
            "net_profit": net_profit,
            "total_return": total_return,
            "gross_profit": gross_profit,
            "gross_loss": gross_loss,
            "closed_trade_net_profit": closed_trade_net_profit,
        }

        if profit_factor is not None:
            calculated_values["profit_factor"] = profit_factor

        for name, value in calculated_values.items():
            if not _is_finite(value):
                raise ValueError(
                    f"Calculated {name} must be finite"
                )

        return PerformanceMetrics(
            initial_balance=initial_balance,
            final_balance=final_balance,
            final_equity=final_equity,
            net_profit=net_profit,
            total_return=total_return,
            gross_profit=gross_profit,
            gross_loss=gross_loss,
            profit_factor=profit_factor,
            closed_trade_net_profit=closed_trade_net_profit,
        )
