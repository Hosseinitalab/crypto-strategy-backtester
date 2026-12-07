from datetime import datetime, timezone, timedelta
import pytest

from backtester.portfolio.models import ExitReason, TradeCloseContext
from backtester.core.signals import Signal, SignalType, PositionSide
from backtester.execution.factory import OrderFactory
from backtester.execution.simulator import ExecutionSimulator
from backtester.portfolio.portfolio import Portfolio
from backtester.portfolio.sizing import RiskBasedPositionSizer
from backtester.core.exceptions import (
    InvalidStateError,
    InvalidParameterError,
)
from backtester.execution.models import (
    Order,
    OrderSide,
    OrderType,
    OrderStatus,
    ExecutionResult,
)


def test_open_long_position_integration():

    # Arrange: configure the trading scenario
    initial_balance = 10_000.0
    risk_percentage = 0.01
    market_price = 100.0
    stop_loss = 95.0
    commission_rate = 0.001
    leverage = 2.0
    entry_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc)

    portfolio = Portfolio(initial_balance=initial_balance)
    sizer = RiskBasedPositionSizer()

    simulator = ExecutionSimulator(
        commission_rate=commission_rate,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=market_price,
        stop_loss=stop_loss,
    )

    # Act: calculate position quantity
    quantity = sizer.calculate_quantity(
        equity=portfolio.equity,
        risk_percentage=risk_percentage,
        entry_price=market_price,
        stop_loss=stop_loss,
        commission_rate=commission_rate,
    )

    # Act: create and execute the entry order
    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=market_price,
    )

    # Act: open the position in the portfolio
    portfolio.open_position(
        signal=signal,
        execution_result=execution_result,
        leverage=leverage,
        entry_timestamp=entry_timestamp,
        entry_signal_timestamp=signal.timestamp,
    )

    # Assert: verify the opened position
    position = portfolio.position

    assert position is not None
    assert position.side == PositionSide.LONG
    assert position.quantity == pytest.approx(quantity)
    assert position.entry_price == pytest.approx(market_price)
    assert position.stop_loss == pytest.approx(stop_loss)
    assert position.leverage == pytest.approx(leverage)

    # Assert: verify portfolio accounting
    expected_commission = (
        market_price * quantity * commission_rate
    )
    expected_used_margin = (
        quantity * market_price / leverage
    )
    expected_balance = initial_balance - expected_commission
    expected_equity = expected_balance
    expected_free_margin = expected_equity - expected_used_margin

    assert portfolio.balance == pytest.approx(expected_balance)
    assert portfolio.equity == pytest.approx(expected_equity)
    assert portfolio.used_margin == pytest.approx(expected_used_margin)
    assert portfolio.free_margin == pytest.approx(expected_free_margin)
    assert portfolio.unrealized_pnl == pytest.approx(0.0)

    # Assert: verify the execution result
    assert execution_result.executed_price == pytest.approx(market_price)
    assert execution_result.commission == pytest.approx(expected_commission)
    assert execution_result.slippage == pytest.approx(0.0)


def test_long_position_equity_updates_after_price_change():

    initial_balance = 10_000.0
    commission_rate = 0.001
    market_price = 100.0
    new_market_price = 110.0
    stop_loss = 95.0
    leverage = 2.0
    quantity = 10.0
    entry_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc)

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=commission_rate,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=market_price,
        stop_loss=stop_loss,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=market_price,
    )

    portfolio.open_position(
        signal=signal,
        execution_result=execution_result,
        leverage=leverage,
        entry_timestamp=entry_timestamp,
        entry_signal_timestamp=signal.timestamp,
    )

    # Act
    portfolio.update_equity(current_price=new_market_price)

    # Assert
    expected_unrealized_pnl = (
        new_market_price - market_price
    ) * quantity

    expected_balance = (
        initial_balance
        - market_price * quantity * commission_rate
    )

    expected_equity = expected_balance + expected_unrealized_pnl

    expected_used_margin = (
        quantity * market_price / leverage
    )

    expected_free_margin = (
        expected_equity - expected_used_margin
    )

    assert portfolio.balance == pytest.approx(expected_balance)
    assert portfolio.unrealized_pnl == pytest.approx(
        expected_unrealized_pnl
    )
    assert portfolio.equity == pytest.approx(expected_equity)
    assert portfolio.used_margin == pytest.approx(expected_used_margin)
    assert portfolio.free_margin == pytest.approx(expected_free_margin)


def test_close_long_position_and_realize_profit():

    initial_balance = 10_000.0
    commission_rate = 0.001
    entry_price = 100.0
    exit_price = 110.0
    stop_loss = 95.0
    quantity = 10.0
    leverage = 2.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=commission_rate,
        slippage_rate=0.0,
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=stop_loss,
    )

    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=leverage,
        entry_timestamp=entry_signal.timestamp,
        entry_signal_timestamp=entry_signal.timestamp,
    )

    # Create and execute the exit order
    exit_order = Order(
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=exit_price,
    )

    # Act
    exit_timestamp = datetime(
        2026, 1, 1, 1, tzinfo=timezone.utc
    )

    portfolio.close_position(
        execution_result=exit_result,
        exit_timestamp=exit_timestamp,
        context=TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=exit_timestamp,
            mae=0.0,
            mfe=(exit_price - entry_price) * quantity,
        ),
    )

    # Expected values
    entry_commission = entry_price * quantity * commission_rate
    exit_commission = exit_price * quantity * commission_rate
    gross_pnl = (exit_price - entry_price) * quantity

    expected_balance = (
        initial_balance
        - entry_commission
        + gross_pnl
        - exit_commission
    )

    # Assert
    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(expected_balance)
    assert portfolio.equity == pytest.approx(expected_balance)
    assert portfolio.unrealized_pnl == pytest.approx(0.0)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(expected_balance)

    assert len(portfolio.trades) == 1

    trade = portfolio.trades[0]

    assert trade.gross_pnl == pytest.approx(gross_pnl)
    assert trade.entry_commission == pytest.approx(entry_commission)
    assert trade.exit_commission == pytest.approx(exit_commission)
    assert trade.net_pnl == pytest.approx(
        gross_pnl - entry_commission - exit_commission
    )

    # Trade Tracking assertions
    assert trade.side == PositionSide.LONG
    assert trade.quantity == pytest.approx(quantity)

    assert trade.entry_price == pytest.approx(entry_price)
    assert trade.exit_price == pytest.approx(exit_price)

    assert trade.entry_timestamp == entry_signal.timestamp
    assert trade.entry_signal_timestamp == entry_signal.timestamp
    assert trade.exit_timestamp == exit_timestamp
    assert trade.exit_signal_timestamp == exit_timestamp

    assert trade.exit_reason == ExitReason.STRATEGY_SIGNAL

    assert trade.initial_stop_loss == pytest.approx(stop_loss)
    assert trade.initial_take_profit is None

    assert trade.entry_requested_price == pytest.approx(entry_price)
    assert trade.exit_requested_price == pytest.approx(exit_price)

    assert trade.entry_slippage == pytest.approx(0.0)
    assert trade.exit_slippage == pytest.approx(0.0)

    assert trade.leverage == pytest.approx(leverage)
    assert trade.margin == pytest.approx(
        quantity * entry_price / leverage
    )

    assert trade.mae == pytest.approx(0.0)
    assert trade.mfe == pytest.approx(
        (exit_price - entry_price) * quantity
    )

    assert trade.trade_id is not None
    assert trade.duration == timedelta(hours=1)



def test_equity_curve_records_open_and_closed_position():

    initial_balance = 10_000.0
    commission_rate = 0.001
    entry_price = 100.0
    market_price = 110.0
    exit_price = 110.0
    quantity = 10.0
    leverage = 2.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=commission_rate,
        slippage_rate=0.0,
    )

    entry_timestamp = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    update_timestamp = datetime(
        2026, 1, 1, 1, tzinfo=timezone.utc
    )

    exit_timestamp = datetime(
        2026, 1, 1, 2, tzinfo=timezone.utc
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=entry_timestamp,
        price=entry_price,
        stop_loss=95.0,
    )

    # Open position
    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=leverage,
        entry_timestamp=entry_timestamp,
        entry_signal_timestamp=entry_signal.timestamp,
    )

    # Record equity while position is open
    portfolio.update_equity(current_price=market_price)

    portfolio.record_equity(
        timestamp=update_timestamp,
        current_price=market_price,
    )

    # Close position
    exit_order = Order(
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=exit_price,
    )

    trade = portfolio.close_position(
        execution_result=exit_result,
        exit_timestamp=exit_timestamp,
        context=TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=exit_timestamp,
            mae=0.0,
            mfe=(market_price - entry_price) * quantity,
        ),
    )

    # Record equity after closing
    portfolio.record_equity(
        timestamp=exit_timestamp,
        current_price=exit_price,
    )

    # Assert equity curve
    equity_curve = portfolio.equity_curve

    assert len(equity_curve) == 2

    open_point = equity_curve[0]
    closed_point = equity_curve[1]

    entry_commission = entry_price * quantity * commission_rate
    exit_commission = exit_price * quantity * commission_rate
    gross_pnl = (exit_price - entry_price) * quantity

    expected_balance_after_entry = (
        initial_balance - entry_commission
    )

    expected_equity_while_open = (
        expected_balance_after_entry + gross_pnl
    )

    expected_free_margin_while_open = (
        expected_equity_while_open
        - (quantity * entry_price / leverage)
    )

    expected_final_balance = (
        initial_balance
        - entry_commission
        + gross_pnl
        - exit_commission
    )

    assert open_point.timestamp == update_timestamp
    assert open_point.balance == pytest.approx(
        expected_balance_after_entry
    )
    assert open_point.equity == pytest.approx(
        expected_equity_while_open
    )
    assert open_point.used_margin == pytest.approx(
        quantity * entry_price / leverage
    )
    assert open_point.free_margin == pytest.approx(
        expected_free_margin_while_open
    )
    assert open_point.unrealized_pnl == pytest.approx(gross_pnl)

    assert closed_point.timestamp == exit_timestamp
    assert closed_point.balance == pytest.approx(
        expected_final_balance
    )
    assert closed_point.equity == pytest.approx(
        expected_final_balance
    )
    assert closed_point.used_margin == pytest.approx(0.0)
    assert closed_point.free_margin == pytest.approx(
        expected_final_balance
    )
    assert closed_point.unrealized_pnl == pytest.approx(0.0)

    # Verify trade details
    assert trade.side == PositionSide.LONG
    assert trade.quantity == pytest.approx(quantity)

    assert trade.entry_price == pytest.approx(entry_price)
    assert trade.exit_price == pytest.approx(exit_price)

    assert trade.entry_timestamp == entry_signal.timestamp
    assert trade.exit_timestamp == exit_timestamp

    assert trade.leverage == pytest.approx(leverage)
    assert trade.margin == pytest.approx(
        quantity * entry_price / leverage
    )

    # Verify portfolio state
    assert portfolio.initial_balance == pytest.approx(initial_balance)
    assert len(portfolio.trades) == 1


def test_short_position_lifecycle():

    initial_balance = 10_000.0
    commission_rate = 0.001
    entry_price = 100.0
    exit_price = 90.0
    quantity = 10.0
    leverage = 2.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=commission_rate,
        slippage_rate=0.0,
    )

    entry_timestamp = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    exit_timestamp = datetime(
        2026, 1, 1, 1, tzinfo=timezone.utc
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.SHORT,
        timestamp=entry_timestamp,
        price=entry_price,
        stop_loss=105.0,
    )

    # Open SHORT position
    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=leverage,
        entry_timestamp=entry_timestamp,
        entry_signal_timestamp=entry_signal.timestamp,
    )

    # Update equity after price decrease
    portfolio.update_equity(current_price=exit_price)

    expected_unrealized_pnl = (
        entry_price - exit_price
    ) * quantity

    expected_entry_commission = (
        entry_price * quantity * commission_rate
    )

    expected_balance = (
        initial_balance - expected_entry_commission
    )

    expected_equity = (
        expected_balance + expected_unrealized_pnl
    )

    expected_used_margin = (
        quantity * entry_price / leverage
    )

    assert portfolio.position.side == PositionSide.SHORT
    assert portfolio.unrealized_pnl == pytest.approx(
        expected_unrealized_pnl
    )
    assert portfolio.equity == pytest.approx(expected_equity)
    assert portfolio.used_margin == pytest.approx(
        expected_used_margin
    )

    # Close SHORT position
    exit_order = Order(
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=exit_price,
    )

    trade = portfolio.close_position(
        execution_result=exit_result,
        exit_timestamp=exit_timestamp,
        context=TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=exit_timestamp,
            mae=0.0,
            mfe=(entry_price - exit_price) * quantity,
        ),
    )

    # Verify realized PnL and final portfolio state
    expected_exit_commission = (
        exit_price * quantity * commission_rate
    )

    gross_pnl = (
        entry_price - exit_price
    ) * quantity

    expected_final_balance = (
        initial_balance
        - expected_entry_commission
        + gross_pnl
        - expected_exit_commission
    )

    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(
        expected_final_balance
    )
    assert portfolio.equity == pytest.approx(
        expected_final_balance
    )
    assert portfolio.unrealized_pnl == pytest.approx(0.0)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(
        expected_final_balance
    )

    assert len(portfolio.trades) == 1
    assert trade.side == PositionSide.SHORT
    assert trade.gross_pnl == pytest.approx(gross_pnl)
    assert trade.net_pnl == pytest.approx(
        gross_pnl
        - expected_entry_commission
        - expected_exit_commission
    )
    # Verify completed trade details
    assert trade is portfolio.trades[0]

    assert trade.side == PositionSide.SHORT
    assert trade.quantity == pytest.approx(quantity)

    assert trade.entry_price == pytest.approx(entry_price)
    assert trade.exit_price == pytest.approx(exit_price)

    assert trade.entry_timestamp == entry_timestamp
    assert trade.exit_timestamp == exit_timestamp

    assert trade.entry_commission == pytest.approx(
        expected_entry_commission
    )
    assert trade.exit_commission == pytest.approx(
        expected_exit_commission
    )

    assert trade.leverage == pytest.approx(leverage)
    assert trade.margin == pytest.approx(
        quantity * entry_price / leverage
    )

    # Additional Trade Tracking assertions
    assert trade.entry_signal_timestamp == entry_timestamp
    assert trade.exit_signal_timestamp == exit_timestamp

    assert trade.exit_reason == ExitReason.STRATEGY_SIGNAL

    assert trade.initial_stop_loss == pytest.approx(105.0)
    assert trade.initial_take_profit is None

    assert trade.entry_requested_price == pytest.approx(entry_price)
    assert trade.exit_requested_price == pytest.approx(exit_price)

    assert trade.entry_slippage == pytest.approx(0.0)
    assert trade.exit_slippage == pytest.approx(0.0)

    assert trade.mae == pytest.approx(0.0)
    assert trade.mfe == pytest.approx(gross_pnl)

    assert trade.trade_id is not None
    assert trade.duration == timedelta(hours=1)


def test_rejected_entry_order_does_not_change_portfolio():

    initial_balance = 10_000.0

    portfolio = Portfolio(initial_balance=initial_balance)

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=100.0,
        stop_loss=95.0,
    )

    order = OrderFactory.create(
        side=OrderSide.BUY,
        quantity=10.0,
    )

    rejected_result = ExecutionResult(
        order=order,
        status=OrderStatus.REJECTED,
        requested_price=100.0,
        executed_price=None,
        commission=0.0,
        slippage=0.0,
        message="Insufficient liquidity",
    )

    # Act & Assert
    with pytest.raises(InvalidStateError):
        portfolio.open_position(
            signal=signal,
            execution_result=rejected_result,
            leverage=2.0,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    # Portfolio must remain unchanged
    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert portfolio.unrealized_pnl == pytest.approx(0.0)
    assert len(portfolio.trades) == 0
    assert len(portfolio.equity_curve) == 0


def test_rejected_exit_order_preserves_open_position():

    initial_balance = 10_000.0
    entry_price = 100.0
    quantity = 10.0
    commission_rate = 0.001
    leverage = 2.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=commission_rate,
        slippage_rate=0.0,
    )

    entry_timestamp = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=entry_timestamp,
        price=entry_price,
        stop_loss=95.0,
    )

    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=leverage,
        entry_timestamp=entry_signal.timestamp,
        entry_signal_timestamp=entry_signal.timestamp,
    )

    # Snapshot portfolio state before rejected exit
    position_before = portfolio.position
    balance_before = portfolio.balance
    equity_before = portfolio.equity
    used_margin_before = portfolio.used_margin
    free_margin_before = portfolio.free_margin
    equity_curve_length_before = len(portfolio.equity_curve)

    unrealized_pnl_before = portfolio.unrealized_pnl

    exit_order = Order(
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    rejected_exit_result = ExecutionResult(
        order=exit_order,
        status=OrderStatus.REJECTED,
        requested_price=105.0,
        executed_price=None,
        commission=0.0,
        slippage=0.0,
        message="Execution rejected",
    )

    # Act & Assert
    with pytest.raises(InvalidStateError):
        portfolio.close_position(
            execution_result=rejected_exit_result,
            exit_timestamp=datetime(
                2026, 1, 1, 1, tzinfo=timezone.utc
            ),
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                mae=0.0,
                mfe=0.0,
            ),
        )

    # The original position and accounting must remain unchanged
    assert portfolio.position is position_before
    assert portfolio.balance == pytest.approx(balance_before)
    assert portfolio.equity == pytest.approx(equity_before)
    assert portfolio.used_margin == pytest.approx(used_margin_before)
    assert portfolio.free_margin == pytest.approx(free_margin_before)

    assert len(portfolio.trades) == 0

    assert portfolio.unrealized_pnl == pytest.approx(
        unrealized_pnl_before
    )
    assert len(portfolio.equity_curve) == equity_curve_length_before


def test_open_position_rejected_when_free_margin_is_insufficient():

    initial_balance = 1_000.0
    quantity = 30.0
    entry_price = 100.0
    commission_rate = 0.001
    leverage = 2.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=commission_rate,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=95.0,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=entry_price,
    )

    balance_before = portfolio.balance
    equity_before = portfolio.equity
    free_margin_before = portfolio.free_margin

    # Required margin = 30 * 100 / 2 = 1500
    # Available equity after entry commission = 997
    # Therefore, opening must be rejected.

    with pytest.raises(InvalidStateError):
        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=leverage,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    # Portfolio must remain unchanged
    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(balance_before)
    assert portfolio.equity == pytest.approx(equity_before)
    assert portfolio.free_margin == pytest.approx(free_margin_before)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert len(portfolio.trades) == 0


def test_close_position_rejected_when_no_position_is_open():

    initial_balance = 10_000.0

    portfolio = Portfolio(initial_balance=initial_balance)

    order = Order(
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=10.0,
    )

    execution_result = ExecutionResult(
        order=order,
        status=OrderStatus.FILLED,
        requested_price=100.0,
        executed_price=100.0,
        commission=1.0,
        slippage=0.0,
    )

    with pytest.raises(InvalidStateError):
        portfolio.close_position(
            execution_result=execution_result,
            exit_timestamp=datetime(
                2026, 1, 1, 1, tzinfo=timezone.utc
            ),
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                mae=0.0,
                mfe=0.0,
            ),
        )

    # Portfolio must remain unchanged
    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert portfolio.unrealized_pnl == pytest.approx(0.0)
    assert len(portfolio.trades) == 0
    assert len(portfolio.equity_curve) == 0


def test_open_second_position_rejected():

    initial_balance = 10_000.0
    quantity = 10.0
    entry_price = 100.0
    leverage = 2.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    timestamp = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    # Open the first LONG position
    first_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=timestamp,
        price=entry_price,
        stop_loss=95.0,
    )

    first_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if first_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    first_result = simulator.execute(
        order=first_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=first_signal,
        execution_result=first_result,
        leverage=leverage,
        entry_timestamp=first_signal.timestamp,
        entry_signal_timestamp=first_signal.timestamp,
    )

    # Snapshot the current portfolio state
    position_before = portfolio.position
    balance_before = portfolio.balance
    equity_before = portfolio.equity
    free_margin_before = portfolio.free_margin

    # Attempt to open a second SHORT position
    second_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.SHORT,
        timestamp=datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        ),
        price=105.0,
        stop_loss=110.0,
    )

    second_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if second_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    second_result = simulator.execute(
        order=second_order,
        market_price=105.0,
    )

    with pytest.raises(InvalidStateError):
        portfolio.open_position(
            signal=second_signal,
            execution_result=second_result,
            leverage=leverage,
            entry_timestamp=second_signal.timestamp,
            entry_signal_timestamp=second_signal.timestamp,
        )

    # The first position must remain untouched
    assert portfolio.position is position_before
    assert portfolio.position.side == PositionSide.LONG
    assert portfolio.balance == pytest.approx(balance_before)
    assert portfolio.equity == pytest.approx(equity_before)
    assert portfolio.free_margin == pytest.approx(free_margin_before)
    assert len(portfolio.trades) == 0


def test_long_position_rejected_when_stop_loss_is_above_entry_price():

    initial_balance = 10_000.0
    entry_price = 100.0
    invalid_stop_loss = 105.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=invalid_stop_loss,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=entry_price,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2.0,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    # Portfolio must remain unchanged
    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert len(portfolio.trades) == 0


def test_short_position_rejected_when_stop_loss_is_below_entry_price():

    initial_balance = 10_000.0
    entry_price = 100.0
    invalid_stop_loss = 95.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.SHORT,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=invalid_stop_loss,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=entry_price,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2.0,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert len(portfolio.trades) == 0


def test_long_position_rejected_when_take_profit_is_below_entry_price():

    initial_balance = 10_000.0
    entry_price = 100.0
    stop_loss = 95.0
    invalid_take_profit = 90.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=stop_loss,
        take_profit=invalid_take_profit,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=entry_price,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2.0,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert len(portfolio.trades) == 0


def test_short_position_rejected_when_take_profit_is_above_entry_price():

    initial_balance = 10_000.0
    entry_price = 100.0
    stop_loss = 105.0
    invalid_take_profit = 110.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.SHORT,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=stop_loss,
        take_profit=invalid_take_profit,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=entry_price,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2.0,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert len(portfolio.trades) == 0


def test_long_position_rejected_when_stop_loss_equals_entry_price():

    initial_balance = 10_000.0
    entry_price = 100.0
    stop_loss = 100.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=stop_loss,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=entry_price,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2.0,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert len(portfolio.trades) == 0


def test_short_position_rejected_when_stop_loss_equals_entry_price():

    initial_balance = 10_000.0
    entry_price = 100.0
    stop_loss = 100.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.SHORT,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=stop_loss,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=entry_price,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2.0,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert len(portfolio.trades) == 0


def test_long_position_rejected_when_take_profit_equals_entry_price():

    initial_balance = 10_000.0
    entry_price = 100.0
    stop_loss = 95.0
    take_profit = 100.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=entry_price,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2.0,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert len(portfolio.trades) == 0


def test_short_position_rejected_when_take_profit_equals_entry_price():

    initial_balance = 10_000.0
    entry_price = 100.0
    stop_loss = 105.0
    take_profit = 100.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.SHORT,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
    )

    order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    execution_result = simulator.execute(
        order=order,
        market_price=entry_price,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2.0,
            entry_timestamp=signal.timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(initial_balance)
    assert portfolio.equity == pytest.approx(initial_balance)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(initial_balance)
    assert len(portfolio.trades) == 0


def test_close_position_with_invalid_timestamp_preserves_portfolio_state():

    initial_balance = 10_000.0
    entry_price = 100.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=95.0,
    )

    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=2.0,
        entry_timestamp=entry_signal.timestamp,
        entry_signal_timestamp=entry_signal.timestamp,
    )

    original_position = portfolio.position
    original_balance = portfolio.balance
    original_equity = portfolio.equity
    original_used_margin = portfolio.used_margin
    original_free_margin = portfolio.free_margin
    original_unrealized_pnl = portfolio.unrealized_pnl
    original_equity_curve_length = len(portfolio.equity_curve)

    exit_order = Order(
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=110.0,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.close_position(
            execution_result=exit_result,
            exit_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                mae=0.0,
                mfe=0.0,
            ),
        )

    assert portfolio.position is original_position
    assert portfolio.balance == pytest.approx(original_balance)
    assert portfolio.equity == pytest.approx(original_equity)
    assert portfolio.used_margin == pytest.approx(original_used_margin)
    assert portfolio.free_margin == pytest.approx(original_free_margin)
    assert len(portfolio.trades) == 0

    assert portfolio.unrealized_pnl == pytest.approx(
        original_unrealized_pnl
    )
    assert len(portfolio.equity_curve) == original_equity_curve_length


def test_close_position_with_earlier_timestamp_preserves_portfolio_state():

    initial_balance = 10_000.0
    entry_price = 100.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=95.0,
    )

    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=2.0,
        entry_timestamp=entry_signal.timestamp,
        entry_signal_timestamp=entry_signal.timestamp,
    )

    original_position = portfolio.position
    original_balance = portfolio.balance
    original_equity = portfolio.equity
    original_used_margin = portfolio.used_margin
    original_free_margin = portfolio.free_margin
    original_unrealized_pnl = portfolio.unrealized_pnl
    original_equity_curve_length = len(portfolio.equity_curve)

    exit_order = Order(
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=110.0,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.close_position(
            execution_result=exit_result,
            exit_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
                mae=0.0,
                mfe=0.0,
            ),
        )

    assert portfolio.position is original_position
    assert portfolio.balance == pytest.approx(original_balance)
    assert portfolio.equity == pytest.approx(original_equity)
    assert portfolio.used_margin == pytest.approx(original_used_margin)
    assert portfolio.free_margin == pytest.approx(original_free_margin)
    assert len(portfolio.trades) == 0
    assert portfolio.unrealized_pnl == pytest.approx(
        original_unrealized_pnl
    )
    assert len(portfolio.equity_curve) == original_equity_curve_length


def test_close_position_rejected_when_exit_quantity_does_not_match():

    initial_balance = 10_000.0
    entry_price = 100.0
    entry_quantity = 10.0
    exit_quantity = 9.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=95.0,
    )

    entry_order = OrderFactory.create(
        side=OrderSide.BUY,
        quantity=entry_quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=2.0,
        entry_timestamp=entry_signal.timestamp,
        entry_signal_timestamp=entry_signal.timestamp,
    )

    original_position = portfolio.position
    original_balance = portfolio.balance
    original_equity = portfolio.equity
    original_used_margin = portfolio.used_margin
    original_free_margin = portfolio.free_margin
    original_unrealized_pnl = portfolio.unrealized_pnl
    original_equity_curve_length = len(portfolio.equity_curve)

    exit_order = Order(
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=exit_quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=110.0,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.close_position(
            execution_result=exit_result,
            exit_timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
                mae=0.0,
                mfe=0.0,
            ),
                    )

    assert portfolio.position is original_position
    assert portfolio.balance == pytest.approx(original_balance)
    assert portfolio.equity == pytest.approx(original_equity)
    assert portfolio.used_margin == pytest.approx(original_used_margin)
    assert portfolio.free_margin == pytest.approx(original_free_margin)
    assert len(portfolio.trades) == 0
    assert portfolio.unrealized_pnl == pytest.approx(
        original_unrealized_pnl
    )
    assert len(portfolio.equity_curve) == original_equity_curve_length


def test_close_long_position_rejected_when_exit_order_has_wrong_side():

    initial_balance = 10_000.0
    entry_price = 100.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=95.0,
    )

    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=2.0,
        entry_timestamp=entry_signal.timestamp,
        entry_signal_timestamp=entry_signal.timestamp,
    )

    original_position = portfolio.position
    original_balance = portfolio.balance
    original_equity = portfolio.equity
    original_used_margin = portfolio.used_margin
    original_free_margin = portfolio.free_margin
    original_unrealized_pnl = portfolio.unrealized_pnl
    original_equity_curve_length = len(portfolio.equity_curve)

    # Incorrect side: BUY instead of SELL for closing a LONG position.
    exit_order = Order(
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=110.0,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.close_position(
            execution_result=exit_result,
            exit_timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
                mae=0.0,
                mfe=0.0,
            ),
        )

    assert portfolio.position is original_position
    assert portfolio.balance == pytest.approx(original_balance)
    assert portfolio.equity == pytest.approx(original_equity)
    assert portfolio.used_margin == pytest.approx(original_used_margin)
    assert portfolio.free_margin == pytest.approx(original_free_margin)
    assert len(portfolio.trades) == 0
    assert portfolio.unrealized_pnl == pytest.approx(
        original_unrealized_pnl
    )
    assert len(portfolio.equity_curve) == original_equity_curve_length


def test_close_short_position_rejected_when_exit_order_has_wrong_side():

    initial_balance = 10_000.0
    entry_price = 100.0
    quantity = 10.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.SHORT,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=entry_price,
        stop_loss=105.0,
    )

    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=2.0,
        entry_timestamp=entry_signal.timestamp,
        entry_signal_timestamp=entry_signal.timestamp,
    )

    original_position = portfolio.position
    original_balance = portfolio.balance
    original_equity = portfolio.equity
    original_used_margin = portfolio.used_margin
    original_free_margin = portfolio.free_margin
    original_unrealized_pnl = portfolio.unrealized_pnl
    original_equity_curve_length = len(portfolio.equity_curve)

    # Incorrect side: SELL instead of BUY for closing a SHORT position.
    exit_order = Order(
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=90.0,
    )

    with pytest.raises(InvalidParameterError):
        portfolio.close_position(
            execution_result=exit_result,
            exit_timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
            context=TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=datetime(2026, 1, 2, tzinfo=timezone.utc),
                mae=0.0,
                mfe=0.0,
            ),
        )

    assert portfolio.position is original_position
    assert portfolio.balance == pytest.approx(original_balance)
    assert portfolio.equity == pytest.approx(original_equity)
    assert portfolio.used_margin == pytest.approx(original_used_margin)
    assert portfolio.free_margin == pytest.approx(original_free_margin)
    assert len(portfolio.trades) == 0
    assert portfolio.unrealized_pnl == pytest.approx(
        original_unrealized_pnl
    )
    assert len(portfolio.equity_curve) == original_equity_curve_length


def test_close_long_position_and_realize_loss():

    initial_balance = 10_000.0
    commission_rate = 0.001
    entry_price = 100.0
    exit_price = 90.0
    quantity = 10.0
    leverage = 2.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=commission_rate,
        slippage_rate=0.0,
    )

    entry_timestamp = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    exit_timestamp = datetime(
        2026, 1, 1, 1, tzinfo=timezone.utc
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=entry_timestamp,
        price=entry_price,
        stop_loss=95.0,
    )

    # Open LONG position
    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=leverage,
        entry_timestamp=entry_timestamp,
        entry_signal_timestamp=entry_timestamp,
    )

    # Close LONG position at a loss
    exit_order = Order(
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=exit_price,
    )

    trade = portfolio.close_position(
        execution_result=exit_result,
        exit_timestamp=exit_timestamp,
        context=TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=exit_timestamp,
            mae=(entry_price - exit_price) * quantity,
            mfe=0.0,
        ),
    )

    # Expected values
    entry_commission = (
        entry_price * quantity * commission_rate
    )

    exit_commission = (
        exit_price * quantity * commission_rate
    )

    gross_pnl = (
        exit_price - entry_price
    ) * quantity

    expected_final_balance = (
        initial_balance
        - entry_commission
        + gross_pnl
        - exit_commission
    )

    expected_net_pnl = (
        gross_pnl
        - entry_commission
        - exit_commission
    )

    # Verify realized loss
    assert gross_pnl == pytest.approx(-100.0)
    assert expected_net_pnl == pytest.approx(-101.9)

    # Verify portfolio state
    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(
        expected_final_balance
    )
    assert portfolio.equity == pytest.approx(
        expected_final_balance
    )
    assert portfolio.unrealized_pnl == pytest.approx(0.0)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(
        expected_final_balance
    )

    # Verify completed trade
    assert len(portfolio.trades) == 1
    assert trade is portfolio.trades[0]

    assert trade.side == PositionSide.LONG
    assert trade.quantity == pytest.approx(quantity)

    assert trade.entry_price == pytest.approx(entry_price)
    assert trade.exit_price == pytest.approx(exit_price)

    assert trade.entry_timestamp == entry_timestamp
    assert trade.exit_timestamp == exit_timestamp

    assert trade.gross_pnl == pytest.approx(gross_pnl)
    assert trade.entry_commission == pytest.approx(
        entry_commission
    )
    assert trade.exit_commission == pytest.approx(
        exit_commission
    )
    assert trade.net_pnl == pytest.approx(expected_net_pnl)

    assert trade.leverage == pytest.approx(leverage)
    assert trade.margin == pytest.approx(
        quantity * entry_price / leverage
    )


def test_close_short_position_and_realize_loss():

    initial_balance = 10_000.0
    commission_rate = 0.001
    entry_price = 100.0
    exit_price = 110.0
    quantity = 10.0
    leverage = 2.0

    portfolio = Portfolio(initial_balance=initial_balance)

    simulator = ExecutionSimulator(
        commission_rate=commission_rate,
        slippage_rate=0.0,
    )

    entry_timestamp = datetime(
        2026, 1, 1, tzinfo=timezone.utc
    )

    exit_timestamp = datetime(
        2026, 1, 1, 1, tzinfo=timezone.utc
    )

    entry_signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.SHORT,
        timestamp=entry_timestamp,
        price=entry_price,
        stop_loss=105.0,
    )

    # Open SHORT position
    entry_order = OrderFactory.create(
        side=(
            OrderSide.BUY
            if entry_signal.side == PositionSide.LONG
            else OrderSide.SELL
        ),
        quantity=quantity,
    )

    entry_result = simulator.execute(
        order=entry_order,
        market_price=entry_price,
    )

    portfolio.open_position(
        signal=entry_signal,
        execution_result=entry_result,
        leverage=leverage,
        entry_timestamp=entry_timestamp,
        entry_signal_timestamp=entry_timestamp,
    )

    # Close SHORT position at a loss
    exit_order = Order(
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=quantity,
    )

    exit_result = simulator.execute(
        order=exit_order,
        market_price=exit_price,
    )

    trade = portfolio.close_position(
        execution_result=exit_result,
        exit_timestamp=exit_timestamp,
        context=TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=exit_timestamp,
            mae=(exit_price - entry_price) * quantity,
            mfe=0.0,
        ),
    )
    # Expected values
    entry_commission = (
        entry_price * quantity * commission_rate
    )

    exit_commission = (
        exit_price * quantity * commission_rate
    )

    gross_pnl = (
        entry_price - exit_price
    ) * quantity

    expected_final_balance = (
        initial_balance
        - entry_commission
        + gross_pnl
        - exit_commission
    )

    expected_net_pnl = (
        gross_pnl
        - entry_commission
        - exit_commission
    )

    # Verify realized loss
    assert gross_pnl == pytest.approx(-100.0)
    assert expected_net_pnl == pytest.approx(-102.1)

    # Verify portfolio state
    assert portfolio.position is None
    assert portfolio.balance == pytest.approx(
        expected_final_balance
    )
    assert portfolio.equity == pytest.approx(
        expected_final_balance
    )
    assert portfolio.unrealized_pnl == pytest.approx(0.0)
    assert portfolio.used_margin == pytest.approx(0.0)
    assert portfolio.free_margin == pytest.approx(
        expected_final_balance
    )

    # Verify completed trade
    assert len(portfolio.trades) == 1
    assert trade is portfolio.trades[0]

    assert trade.side == PositionSide.SHORT
    assert trade.quantity == pytest.approx(quantity)

    assert trade.entry_price == pytest.approx(entry_price)
    assert trade.exit_price == pytest.approx(exit_price)

    assert trade.entry_timestamp == entry_timestamp
    assert trade.exit_timestamp == exit_timestamp

    assert trade.gross_pnl == pytest.approx(gross_pnl)
    assert trade.entry_commission == pytest.approx(
        entry_commission
    )
    assert trade.exit_commission == pytest.approx(
        exit_commission
    )
    assert trade.net_pnl == pytest.approx(expected_net_pnl)

    assert trade.leverage == pytest.approx(leverage)
    assert trade.margin == pytest.approx(
        quantity * entry_price / leverage
    )
