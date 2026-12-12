import pytest

from datetime import datetime, timedelta, timezone
from uuid import uuid4
from backtester.analytics import trade
from backtester.core.signals import PositionSide
from backtester.portfolio.models import (
    EquityPoint,
    ExitReason,
    MarginMode,
    Trade,
    TradeCloseContext,
)


def make_trade(**overrides):
    entry_timestamp = datetime(
        2026, 1, 1, 10, 0, tzinfo=timezone.utc
    )
    exit_timestamp = datetime(
        2026, 1, 1, 12, 0, tzinfo=timezone.utc
    )

    values = {
        "trade_id": uuid4(),
        "side": PositionSide.LONG,
        "quantity": 0.01,
        "entry_price": 50000.0,
        "exit_price": 51000.0,
        "entry_timestamp": entry_timestamp,
        "exit_timestamp": exit_timestamp,
        "entry_signal_timestamp": entry_timestamp,
        "exit_signal_timestamp": exit_timestamp,
        "exit_reason": ExitReason.STRATEGY_SIGNAL,
        "initial_stop_loss": 49000.0,
        "initial_take_profit": 52000.0,
        "entry_requested_price": 50000.0,
        "exit_requested_price": 51000.0,
        "entry_slippage": 0.0,
        "exit_slippage": 0.0,
        "entry_commission": 0.5,
        "exit_commission": 0.51,
        "leverage": 2.0,
        "margin": 250.0,
        "mae": 0.0,
        "mfe": 0.0,
    }

    values.update(overrides)

    if "entry_requested_price" not in overrides:
        values["entry_requested_price"] = values["entry_price"]

    if "exit_requested_price" not in overrides:
        values["exit_requested_price"] = values["exit_price"]

    return Trade(**values)


@pytest.fixture
def long_trade():
    return make_trade()


def test_trade_gross_pnl_for_long_position(long_trade):
    assert long_trade.gross_pnl == pytest.approx(10.0)


def test_trade_net_pnl(long_trade):
    assert long_trade.net_pnl == pytest.approx(8.99)


def test_trade_net_pnl_includes_liquidation_fee():
    trade = make_trade(
        exit_reason=ExitReason.LIQUIDATION,
        exit_signal_timestamp=None,
        exit_price=49000.0,
        liquidation_fee=0.25,
    )

    assert trade.gross_pnl == pytest.approx(-10.0)
    assert trade.net_pnl == pytest.approx(-11.26)


def test_trade_rejects_liquidation_fee_for_non_liquidation_trade():
    with pytest.raises(
        ValueError,
        match="liquidation_fee and insurance_fund_loss",
    ):
        make_trade(liquidation_fee=0.25)


def test_trade_liquidation_fields_default_to_zero():

    trade = make_trade()

    assert trade.liquidation_fee == 0.0
    assert trade.insurance_fund_loss == 0.0


def test_trade_duration(long_trade):
    assert long_trade.duration == timedelta(hours=2)


def test_trade_gross_pnl_for_short_position(long_trade):
    trade = make_trade(
        side=PositionSide.SHORT,
        quantity=0.01,
        entry_price=50000.0,
        exit_price=49000.0,
        entry_timestamp=long_trade.entry_timestamp,
        exit_timestamp=long_trade.exit_timestamp,
        entry_commission=0.5,
        exit_commission=0.49,
        leverage=2.0,
        margin=250.0,
        initial_stop_loss=51000.0,
        initial_take_profit=48000.0,
    )

    assert trade.gross_pnl == pytest.approx(10.0)


def test_trade_net_pnl_can_be_negative(long_trade):
    trade = make_trade(
        side=PositionSide.LONG,
        quantity=0.01,
        entry_price=50000.0,
        exit_price=49000.0,
        entry_timestamp=long_trade.entry_timestamp,
        exit_timestamp=long_trade.exit_timestamp,
        entry_commission=0.5,
        exit_commission=0.49,
        leverage=2.0,
        margin=250.0,
    )

    assert trade.net_pnl == pytest.approx(-10.99)


def test_trade_rejects_naive_entry_timestamp(long_trade):
    with pytest.raises(ValueError, match="entry_timestamp must be timezone-aware"):
        make_trade(
            side=long_trade.side,
            quantity=long_trade.quantity,
            entry_price=long_trade.entry_price,
            exit_price=long_trade.exit_price,
            entry_timestamp=datetime(2026, 1, 1, 10, 0),
            exit_timestamp=long_trade.exit_timestamp,
            entry_commission=long_trade.entry_commission,
            exit_commission=long_trade.exit_commission,
            leverage=long_trade.leverage,
            margin=long_trade.margin,
        )


def test_trade_rejects_exit_before_entry(long_trade):
    with pytest.raises(ValueError, match="exit_timestamp must be later"):
        make_trade(
            side=long_trade.side,
            quantity=long_trade.quantity,
            entry_price=long_trade.entry_price,
            exit_price=long_trade.exit_price,
            entry_timestamp=long_trade.exit_timestamp,
            exit_timestamp=long_trade.entry_timestamp,
            entry_commission=long_trade.entry_commission,
            exit_commission=long_trade.exit_commission,
            leverage=long_trade.leverage,
            margin=long_trade.margin,
        )


@pytest.mark.parametrize(
    "field_name, invalid_value, error_type",
    [
        ("quantity", 0, ValueError),
        ("quantity", -1, ValueError),
        ("quantity", float("nan"), ValueError),
        ("entry_price", 0, ValueError),
        ("exit_price", -1, ValueError),
        ("leverage", 0, ValueError),
        ("margin", -1, ValueError),
        ("quantity", True, TypeError),
        ("entry_price", "50000", TypeError),
    ],
)
def test_trade_rejects_invalid_numeric_values(
    long_trade,
    field_name,
    invalid_value,
    error_type,
):
    values = {
        "side": long_trade.side,
        "quantity": long_trade.quantity,
        "entry_price": long_trade.entry_price,
        "exit_price": long_trade.exit_price,
        "entry_timestamp": long_trade.entry_timestamp,
        "exit_timestamp": long_trade.exit_timestamp,
        "entry_commission": long_trade.entry_commission,
        "exit_commission": long_trade.exit_commission,
        "leverage": long_trade.leverage,
        "margin": long_trade.margin,
    }

    values[field_name] = invalid_value

    with pytest.raises(error_type):
        make_trade(**values)


@pytest.mark.parametrize(
    "field_name, invalid_value, error_type",
    [
        ("entry_commission", -0.1, ValueError),
        ("exit_commission", float("inf"), ValueError),
        ("entry_commission", True, TypeError),
        ("exit_commission", "0.5", TypeError),

        ("liquidation_fee", -0.1, ValueError),
        ("liquidation_fee", float("inf"), ValueError),
        ("liquidation_fee", float("nan"), ValueError),
        ("liquidation_fee", True, TypeError),
        ("liquidation_fee", "0.5", TypeError),
    ],
)
def test_trade_rejects_invalid_fee_values(
    long_trade,
    field_name,
    invalid_value,
    error_type,
):
    values = {
        "side": long_trade.side,
        "quantity": long_trade.quantity,
        "entry_price": long_trade.entry_price,
        "exit_price": long_trade.exit_price,
        "entry_timestamp": long_trade.entry_timestamp,
        "exit_timestamp": long_trade.exit_timestamp,
        "entry_commission": long_trade.entry_commission,
        "exit_commission": long_trade.exit_commission,
        "leverage": long_trade.leverage,
        "margin": long_trade.margin,
    }

    values[field_name] = invalid_value

    with pytest.raises(error_type):
        make_trade(**values)


@pytest.fixture
def equity_point():
    return EquityPoint(
        timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        balance=1000.0,
        equity=1010.0,
        used_margin=250.0,
        free_margin=760.0,
        unrealized_pnl=10.0,
    )


def test_equity_point_creation(equity_point):
    assert equity_point.balance == 1000.0
    assert equity_point.equity == 1010.0
    assert equity_point.used_margin == 250.0
    assert equity_point.free_margin == 760.0
    assert equity_point.unrealized_pnl == 10.0


def test_equity_point_rejects_inconsistent_equity(equity_point):
    with pytest.raises(
        ValueError,
        match="equity must equal balance",
    ):
        EquityPoint(
            timestamp=equity_point.timestamp,
            balance=1000.0,
            equity=1050.0,
            used_margin=250.0,
            free_margin=800.0,
            unrealized_pnl=10.0,
        )


def test_equity_point_rejects_inconsistent_free_margin(equity_point):
    with pytest.raises(
        ValueError,
        match="free_margin must equal equity",
    ):
        EquityPoint(
            timestamp=equity_point.timestamp,
            balance=1000.0,
            equity=1010.0,
            used_margin=250.0,
            free_margin=700.0,
            unrealized_pnl=10.0,
        )


def test_equity_point_rejects_negative_used_margin(equity_point):
    with pytest.raises(ValueError, match="used_margin cannot be negative"):
        EquityPoint(
            timestamp=equity_point.timestamp,
            balance=1000.0,
            equity=1010.0,
            used_margin=-10.0,
            free_margin=1020.0,
            unrealized_pnl=10.0,
        )


def test_equity_point_rejects_naive_timestamp(equity_point):
    with pytest.raises(
        ValueError,
        match="timestamp must be timezone-aware",
    ):
        EquityPoint(
            timestamp=datetime(2026, 1, 1, 12, 0),
            balance=1000.0,
            equity=1010.0,
            used_margin=250.0,
            free_margin=760.0,
            unrealized_pnl=10.0,
        )


@pytest.mark.parametrize(
    "field_name, invalid_value, error_type",
    [
        ("balance", float("nan"), ValueError),
        ("equity", float("inf"), ValueError),
        ("used_margin", -1.0, ValueError),
        ("free_margin", "760", TypeError),
        ("unrealized_pnl", True, TypeError),
    ],
)
def test_equity_point_rejects_invalid_values(
    equity_point,
    field_name,
    invalid_value,
    error_type,
):
    values = {
        "timestamp": equity_point.timestamp,
        "balance": equity_point.balance,
        "equity": equity_point.equity,
        "used_margin": equity_point.used_margin,
        "free_margin": equity_point.free_margin,
        "unrealized_pnl": equity_point.unrealized_pnl,
    }

    values[field_name] = invalid_value

    with pytest.raises(error_type):
        EquityPoint(**values)

def test_trade_gross_pnl_overflow_raises_value_error(long_trade):
    trade = make_trade(
        side=PositionSide.LONG,
        quantity=1e308,
        entry_price=1e-308,
        exit_price=1e308,
        initial_stop_loss=5e-309,
        entry_timestamp=long_trade.entry_timestamp,
        exit_timestamp=long_trade.exit_timestamp,
        entry_commission=0.0,
        exit_commission=0.0,
        leverage=2.0,
        margin=0.5,
    )

    with pytest.raises(ValueError):
        _ = trade.gross_pnl


def test_trade_net_pnl_overflow_raises_value_error(long_trade):
    trade = make_trade(
        side=PositionSide.LONG,
        quantity=1e308,
        entry_price=1e-308,
        exit_price=1e-308,
        initial_stop_loss=5e-309,
        entry_timestamp=long_trade.entry_timestamp,
        exit_timestamp=long_trade.exit_timestamp,
        entry_commission=1e308,
        exit_commission=1e308,
        leverage=2.0,
        margin=0.5
    )

    with pytest.raises(
        ValueError,
        match="net_pnl calculation resulted in a non-finite value",
    ):
        _ = trade.net_pnl


def test_equity_point_equity_calculation_overflow_raises_value_error():
    with pytest.raises(
        ValueError,
        match="balance \\+ unrealized_pnl resulted in a non-finite value",
    ):
        EquityPoint(
            timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
            balance=1e308,
            equity=1e308,
            used_margin=1.0,
            free_margin=1e308,
            unrealized_pnl=1e308,
        )


def test_trade_accepts_zero_commissions(long_trade):
    trade = make_trade(
        side=PositionSide.LONG,
        quantity=0.01,
        entry_price=50000.0,
        exit_price=51000.0,
        entry_timestamp=long_trade.entry_timestamp,
        exit_timestamp=long_trade.exit_timestamp,
        entry_commission=0.0,
        exit_commission=0.0,
        leverage=2.0,
        margin=250.0,
    )

    assert trade.net_pnl == pytest.approx(10.0)


def test_equity_point_accepts_negative_free_margin():
    point = EquityPoint(
        timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        balance=100.0,
        equity=80.0,
        used_margin=200.0,
        free_margin=-120.0,
        unrealized_pnl=-20.0,
    )

    assert point.free_margin == pytest.approx(-120.0)


def test_equity_point_accepts_zero_used_margin():
    point = EquityPoint(
        timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        balance=1000.0,
        equity=1000.0,
        used_margin=0.0,
        free_margin=1000.0,
        unrealized_pnl=0.0,
    )

    assert point.used_margin == 0.0
    assert point.free_margin == 1000.0


def test_equity_point_free_margin_calculation_overflow_raises_value_error():
    with pytest.raises(
        ValueError,
        match="equity - used_margin resulted in a non-finite value",
    ):
        EquityPoint(
            timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
            balance=-1e308,
            equity=-1e308,
            used_margin=1e308,
            free_margin=-1e308,
            unrealized_pnl=0.0,
        )


def test_equity_point_accepts_negative_unrealized_pnl():
    point = EquityPoint(
        timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        balance=1000.0,
        equity=900.0,
        used_margin=200.0,
        free_margin=700.0,
        unrealized_pnl=-100.0,
    )

    assert point.unrealized_pnl == -100.0
    assert point.equity == 900.0


@pytest.fixture
def trade_close_context():
    return TradeCloseContext(
        exit_reason=ExitReason.STOP_LOSS,
        exit_signal_timestamp=None,
        mae=15.0,
        mfe=25.0,
    )


def test_trade_close_context_creation(trade_close_context):
    assert trade_close_context.exit_reason == ExitReason.STOP_LOSS
    assert trade_close_context.exit_signal_timestamp is None
    assert trade_close_context.mae == 15.0
    assert trade_close_context.mfe == 25.0


def test_trade_close_context_accepts_strategy_signal():
    timestamp = datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc)

    context = TradeCloseContext(
        exit_reason=ExitReason.STRATEGY_SIGNAL,
        exit_signal_timestamp=timestamp,
        mae=10.0,
        mfe=30.0,
    )

    assert context.exit_signal_timestamp == timestamp


@pytest.mark.parametrize(
    "field_name, invalid_value, error_type",
    [
        ("exit_reason", "stop_loss", TypeError),
        ("mae", -1.0, ValueError),
        ("mfe", -1.0, ValueError),
        ("mae", float("nan"), ValueError),
        ("mfe", float("inf"), ValueError),
        ("mae", True, TypeError),
        ("mfe", "10", TypeError),
    ],
)
def test_trade_close_context_rejects_invalid_values(
    trade_close_context,
    field_name,
    invalid_value,
    error_type,
):
    values = {
        "exit_reason": trade_close_context.exit_reason,
        "exit_signal_timestamp": trade_close_context.exit_signal_timestamp,
        "mae": trade_close_context.mae,
        "mfe": trade_close_context.mfe,
    }

    values[field_name] = invalid_value

    with pytest.raises(error_type):
        TradeCloseContext(**values)


def test_trade_close_context_rejects_naive_exit_signal_timestamp():
    with pytest.raises(
        ValueError,
        match="exit_signal_timestamp must be timezone-aware",
    ):
        TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=datetime(2026, 1, 1, 11, 0),
            mae=10.0,
            mfe=20.0,
        )


@pytest.mark.parametrize(
    "exit_reason",
    [
        ExitReason.STOP_LOSS,
        ExitReason.TAKE_PROFIT,
    ],
)
def test_price_based_exit_reasons_accept_none_timestamp(exit_reason):
    context = TradeCloseContext(
        exit_reason=exit_reason,
        exit_signal_timestamp=None,
        mae=10.0,
        mfe=20.0,
    )

    assert context.exit_reason == exit_reason
    assert context.exit_signal_timestamp is None


@pytest.mark.parametrize(
    "exit_reason",
    [
        ExitReason.STRATEGY_SIGNAL,
        ExitReason.REVERSAL,
    ],
)
def test_signal_based_exit_reasons_accept_timestamp(exit_reason):
    timestamp = datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc)

    context = TradeCloseContext(
        exit_reason=exit_reason,
        exit_signal_timestamp=timestamp,
        mae=10.0,
        mfe=20.0,
    )

    assert context.exit_reason == exit_reason
    assert context.exit_signal_timestamp == timestamp


@pytest.mark.parametrize(
    "exit_reason",
    [
        ExitReason.STOP_LOSS,
        ExitReason.TAKE_PROFIT,
    ],
)
def test_price_based_exit_reasons_reject_timestamp(exit_reason):
    timestamp = datetime(2026, 1, 1, 11, 0, tzinfo=timezone.utc)

    with pytest.raises(ValueError):
        TradeCloseContext(
            exit_reason=exit_reason,
            exit_signal_timestamp=timestamp,
            mae=10.0,
            mfe=20.0,
        )


@pytest.mark.parametrize(
    "exit_reason",
    [
        ExitReason.STRATEGY_SIGNAL,
        ExitReason.REVERSAL,
    ],
)
def test_signal_based_exit_reasons_reject_none_timestamp(exit_reason):
    with pytest.raises(ValueError):
        TradeCloseContext(
            exit_reason=exit_reason,
            exit_signal_timestamp=None,
            mae=10.0,
            mfe=20.0,
        )


def test_liquidation_loss_is_capped_at_position_margin():
    trade = make_trade(
        exit_reason=ExitReason.LIQUIDATION,
        exit_signal_timestamp=None,
        exit_price=1000.0,
        liquidation_fee=0.25,
        insurance_fund_loss=240.76,
    )

    assert trade.gross_pnl == pytest.approx(-490.0)
    assert trade.insurance_fund_loss == pytest.approx(240.76)
    assert trade.net_pnl == pytest.approx(-250.5)


def test_liquidation_within_margin_has_no_insurance_fund_loss():
    trade = make_trade(
        exit_reason=ExitReason.LIQUIDATION,
        exit_signal_timestamp=None,
        exit_price=49000.0,
        liquidation_fee=0.25,
        insurance_fund_loss=0.0,
    )

    assert trade.gross_pnl == pytest.approx(-10.0)
    assert trade.insurance_fund_loss == 0.0
    assert trade.net_pnl == pytest.approx(-11.26)


def test_liquidation_rejects_inconsistent_insurance_fund_loss():
    with pytest.raises(
        ValueError,
        match="insurance_fund_loss is inconsistent",
    ):
        make_trade(
            exit_reason=ExitReason.LIQUIDATION,
            exit_signal_timestamp=None,
            exit_price=1000.0,
            liquidation_fee=0.25,
            insurance_fund_loss=240.0,
        )


def test_non_liquidation_trade_rejects_insurance_fund_loss():
    with pytest.raises(
        ValueError,
        match="liquidation_fee and insurance_fund_loss",
    ):
        make_trade(insurance_fund_loss=1.0)


def test_cross_liquidation_within_pool_has_no_insurance_loss():
    trade = make_trade(
        exit_reason=ExitReason.LIQUIDATION,
        exit_signal_timestamp=None,
        exit_price=49000.0,
        liquidation_fee=0.25,
        margin_mode=MarginMode.CROSS,
        cross_pool_balance_before_liquidation=300.0,
        insurance_fund_loss=0.0,
    )

    assert trade.insurance_fund_loss == 0.0
    assert trade.net_pnl == pytest.approx(-11.26)


def test_cross_liquidation_exceeding_pool_records_insurance_loss():
    trade = make_trade(
        exit_reason=ExitReason.LIQUIDATION,
        exit_signal_timestamp=None,
        exit_price=1000.0,
        liquidation_fee=0.25,
        margin_mode=MarginMode.CROSS,
        cross_pool_balance_before_liquidation=300.0,
        insurance_fund_loss=190.76,
    )

    assert trade.insurance_fund_loss == pytest.approx(190.76)
    assert trade.net_pnl == pytest.approx(-300.5)


def test_cross_liquidation_with_zero_pool_balance():
    trade = make_trade(
        exit_reason=ExitReason.LIQUIDATION,
        exit_signal_timestamp=None,
        exit_price=1000.0,
        liquidation_fee=0.25,
        margin_mode=MarginMode.CROSS,
        cross_pool_balance_before_liquidation=0.0,
        insurance_fund_loss=490.76,
    )

    assert trade.insurance_fund_loss == pytest.approx(490.76)
    assert trade.net_pnl == pytest.approx(-0.5)


@pytest.mark.parametrize(
    "pool_balance",
    [
        -1.0,
        float("nan"),
        float("inf"),
        True,
        "300",
    ],
)
def test_cross_liquidation_rejects_invalid_pool_balance(pool_balance):
    with pytest.raises((TypeError, ValueError)):
        make_trade(
            exit_reason=ExitReason.LIQUIDATION,
            exit_signal_timestamp=None,
            exit_price=49000.0,
            liquidation_fee=0.25,
            margin_mode=MarginMode.CROSS,
            cross_pool_balance_before_liquidation=pool_balance,
            insurance_fund_loss=0.0,
        )


def test_cross_liquidation_requires_pool_balance():
    with pytest.raises(TypeError):
        make_trade(
            exit_reason=ExitReason.LIQUIDATION,
            exit_signal_timestamp=None,
            margin_mode=MarginMode.CROSS,
            cross_pool_balance_before_liquidation=None,
        )


def test_isolated_liquidation_rejects_cross_pool_balance():
    with pytest.raises(ValueError):
        make_trade(
            exit_reason=ExitReason.LIQUIDATION,
            exit_signal_timestamp=None,
            margin_mode=MarginMode.ISOLATED,
            cross_pool_balance_before_liquidation=300.0,
        )
