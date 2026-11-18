
import pytest

from strategies import TradeResult
from settings import ExitReason


def create_trade_result():
    return TradeResult(
        exit_price=110,
        gross_pnl=20,
        entry_commission=0.2,
        exit_commission=0.22,
        net_pnl=19.58,
        trade_return=19.58,
        account_impact=19.58,
        reason=ExitReason.TAKE_PROFIT,
    )


def test_valid_trade_result():
    result = create_trade_result()

    assert result.exit_price == 110
    assert result.gross_pnl == 20
    assert result.net_pnl == pytest.approx(19.58)
    assert result.reason == ExitReason.TAKE_PROFIT


def test_net_pnl_calculation():
    result = create_trade_result()

    expected = (
        result.gross_pnl
        - result.entry_commission
        - result.exit_commission
        - result.liquidation_fee
    )

    assert result.net_pnl == pytest.approx(expected)


def test_liquidation_fee():
    result = TradeResult(
        exit_price=80,
        gross_pnl=-40,
        entry_commission=0.2,
        exit_commission=0.16,
        net_pnl=-40.56,
        trade_return=-20,
        account_impact=-20,
        reason=ExitReason.LIQUIDATION,
        liquidation_fee=0.2,
    )

    assert result.liquidation_fee == pytest.approx(0.2)


def test_trade_result_rejects_invalid_reason():
    with pytest.raises(TypeError):
        TradeResult(
            exit_price=110,
            gross_pnl=20,
            entry_commission=0.2,
            exit_commission=0.22,
            net_pnl=19.58,
            trade_return=19.58,
            account_impact=19.58,
            reason="Take Profit",
        )


def test_trade_result_rejects_inconsistent_net_pnl():
    with pytest.raises(ValueError):
        TradeResult(
            exit_price=110,
            gross_pnl=20,
            entry_commission=0.2,
            exit_commission=0.22,
            net_pnl=20,
            trade_return=19.58,
            account_impact=19.58,
            reason=ExitReason.TAKE_PROFIT,
        )
