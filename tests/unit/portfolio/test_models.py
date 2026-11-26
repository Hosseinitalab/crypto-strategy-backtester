
from datetime import datetime, timedelta, timezone

import pytest

from backtester.core.signals import PositionSide
from backtester.portfolio.models import Trade
from backtester.portfolio.models import EquityPoint



@pytest.fixture
def long_trade():
    return Trade(
        side=PositionSide.LONG,
        quantity=0.01,
        entry_price=50000.0,
        exit_price=51000.0,
        entry_timestamp=datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc),
        exit_timestamp=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        entry_commission=0.5,
        exit_commission=0.51,
        leverage=2.0,
        margin=250.0,
    )


def test_trade_gross_pnl_for_long_position(long_trade):
    assert long_trade.gross_pnl == pytest.approx(10.0)


def test_trade_net_pnl(long_trade):
    assert long_trade.net_pnl == pytest.approx(8.99)


def test_trade_duration(long_trade):
    assert long_trade.duration == timedelta(hours=2)


def test_trade_gross_pnl_for_short_position(long_trade):
    trade = Trade(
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
    )

    assert trade.gross_pnl == pytest.approx(10.0)


def test_trade_net_pnl_can_be_negative(long_trade):
    trade = Trade(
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
        Trade(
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
        Trade(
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
        Trade(**values)


@pytest.mark.parametrize(
    "field_name, invalid_value, error_type",
    [
        ("entry_commission", -0.1, ValueError),
        ("exit_commission", float("inf"), ValueError),
        ("entry_commission", True, TypeError),
        ("exit_commission", "0.5", TypeError),
    ],
)
def test_trade_rejects_invalid_commissions(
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
        Trade(**values)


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
    trade = Trade(
        side=PositionSide.LONG,
        quantity=1e308,
        entry_price=1e308,
        exit_price=1e-308,
        entry_timestamp=long_trade.entry_timestamp,
        exit_timestamp=long_trade.exit_timestamp,
        entry_commission=0.0,
        exit_commission=0.0,
        leverage=2.0,
        margin=1.0,
    )

    with pytest.raises(
        ValueError,
        match="gross_pnl calculation resulted in a non-finite value",
    ):
        _ = trade.gross_pnl

def test_trade_net_pnl_overflow_raises_value_error(long_trade):
    trade = Trade(
        side=PositionSide.LONG,
        quantity=1e308,
        entry_price=1e-308,
        exit_price=1e-308,
        entry_timestamp=long_trade.entry_timestamp,
        exit_timestamp=long_trade.exit_timestamp,
        entry_commission=1e308,
        exit_commission=1e308,
        leverage=2.0,
        margin=1.0,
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
