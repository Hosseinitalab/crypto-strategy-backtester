from datetime import datetime, timezone

import pytest

from backtester.core.exceptions import (
    InvalidParameterError,
    InvalidStateError,
)
from backtester.core.signals import (
    PositionSide,
    Signal,
    SignalType,
)
from backtester.execution.models import (
    ExecutionResult,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
)
from backtester.portfolio.models import (
    EquityPoint,
    ExitReason,
    TradeCloseContext,
)
from backtester.portfolio.portfolio import Portfolio, TradeCloseContext
from backtester.portfolio.position import Position


class TestPortfolioInitialization:

    def test_initialization(self):
        portfolio = Portfolio(initial_balance=1000)

        assert portfolio.initial_balance == 1000
        assert portfolio.balance == 1000
        assert portfolio.equity == 1000
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == 1000
        assert portfolio.unrealized_pnl == 0

        assert portfolio.position is None
        assert portfolio.trades == ()
        assert portfolio.equity_curve == ()

    @pytest.mark.parametrize("value", [0, -100, -0.01])
    def test_invalid_initial_balance_raises_value_error(self, value):
        with pytest.raises(ValueError):
            Portfolio(initial_balance=value)

    @pytest.mark.parametrize("value", ["1000", None, [], {}])
    def test_non_numeric_initial_balance_raises_type_error(self, value):
        with pytest.raises(TypeError):
            Portfolio(initial_balance=value)

    def test_boolean_initial_balance_raises_type_error(self):
        with pytest.raises(TypeError):
            Portfolio(initial_balance=True)

    def test_initial_balance_too_large_raises_value_error(self):
        with pytest.raises(ValueError):
            Portfolio(initial_balance=10**1000)


class TestPortfolioProperties:

    def test_trades_property_returns_immutable_tuple(self):
        portfolio = Portfolio(initial_balance=1000)

        assert isinstance(portfolio.trades, tuple)

        with pytest.raises(AttributeError):
            portfolio.trades.append(None)

    def test_equity_curve_property_returns_immutable_tuple(self):
        portfolio = Portfolio(initial_balance=1000)

        assert isinstance(portfolio.equity_curve, tuple)

        with pytest.raises(AttributeError):
            portfolio.equity_curve.append(None)

    def test_properties_are_read_only(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(AttributeError):
            portfolio.balance = 2000

        with pytest.raises(AttributeError):
            portfolio.equity = 2000

        with pytest.raises(AttributeError):
            portfolio.position = None


class TestPortfolioUpdateEquity:

    @staticmethod
    def create_position(side=PositionSide.LONG):
        if side == PositionSide.LONG:
            stop_loss = 49000
        else:
            stop_loss = 51000

        return Position(
            side=side,
            quantity=0.01,
            entry_price=50000,
            entry_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            entry_signal_timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            entry_requested_price=50000,
            entry_slippage=0.0,
            entry_commission=0.5,
            stop_loss=stop_loss,
            take_profit=None,
            leverage=10,
        )

    def test_update_equity_without_open_position(self):
        portfolio = Portfolio(initial_balance=1000)

        portfolio.update_equity(current_price=50000)

        assert portfolio.unrealized_pnl == 0
        assert portfolio.equity == 1000
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == 1000

    def test_update_equity_with_profitable_long_position(self):
        portfolio = Portfolio(initial_balance=1000)
        portfolio._position = self.create_position(PositionSide.LONG)

        portfolio.update_equity(current_price=51000)

        assert portfolio.unrealized_pnl == pytest.approx(10)
        assert portfolio.equity == pytest.approx(1010)
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(960)

    def test_update_equity_with_losing_long_position(self):
        portfolio = Portfolio(initial_balance=1000)
        portfolio._position = self.create_position(PositionSide.LONG)

        portfolio.update_equity(current_price=48000)

        assert portfolio.unrealized_pnl == pytest.approx(-20)
        assert portfolio.equity == pytest.approx(980)
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(930)

    def test_update_equity_with_profitable_short_position(self):
        portfolio = Portfolio(initial_balance=1000)
        portfolio._position = self.create_position(PositionSide.SHORT)

        portfolio.update_equity(current_price=49000)

        assert portfolio.unrealized_pnl == pytest.approx(10)
        assert portfolio.equity == pytest.approx(1010)
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(960)

    def test_used_margin_remains_constant_when_price_changes(self):
        portfolio = Portfolio(initial_balance=1000)
        portfolio._position = self.create_position()

        portfolio.update_equity(current_price=51000)
        first_margin = portfolio.used_margin

        portfolio.update_equity(current_price=45000)

        assert portfolio.used_margin == first_margin
        assert portfolio.used_margin == pytest.approx(50)

    def test_negative_free_margin_is_allowed(self):
        portfolio = Portfolio(initial_balance=100)

        portfolio._position = self.create_position()

        portfolio.update_equity(current_price=0.01)

        assert portfolio.equity < 0
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin < 0

    @pytest.mark.parametrize(
        "current_price",
        [0, -1, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_current_price_is_rejected(self, current_price):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(ValueError):
            portfolio.update_equity(current_price)

    @pytest.mark.parametrize(
        "current_price",
        ["50000", None, [], {}, True],
    )
    def test_non_numeric_current_price_is_rejected(self, current_price):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(TypeError):
            portfolio.update_equity(current_price)

    def test_update_equity_with_too_large_price_raises_value_error(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(ValueError):
            portfolio.update_equity(current_price=10**1000)


class TestPortfolioOpenPosition:

    ENTRY_TIMESTAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)

    @staticmethod
    def create_signal(side=PositionSide.LONG, stop_loss=49000):
        return Signal(
            signal_type=SignalType.ENTRY,
            side=side,
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            price=50000,
            stop_loss=stop_loss,
            take_profit=None,
        )

    @staticmethod
    def create_execution_result(
        side=PositionSide.LONG,
        quantity=0.01,
        executed_price=50000,
        commission=0.5,
        status=OrderStatus.FILLED,
        requested_price=50000,
    ):

        order_side = (
            OrderSide.BUY
            if side == PositionSide.LONG
            else OrderSide.SELL
        )

        order = Order(
            side=order_side,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )

        is_filled = status == OrderStatus.FILLED

        return ExecutionResult(
            order=order,
            status=status,
            requested_price=requested_price,
            executed_price=executed_price if is_filled else None,
            commission=commission if is_filled else 0,
            slippage=(
                abs(executed_price - requested_price) * quantity
                if is_filled
                else 0
            ),
            message=None,
        )

    def test_open_long_position(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.position is not None
        assert portfolio.position.side == PositionSide.LONG
        assert portfolio.position.quantity == pytest.approx(0.01)
        assert portfolio.position.entry_price == pytest.approx(50000)
        assert portfolio.position.stop_loss == pytest.approx(49000)
        assert portfolio.position.leverage == pytest.approx(10)

        assert portfolio.balance == pytest.approx(999.5)
        assert portfolio.equity == pytest.approx(999.5)
        assert portfolio.used_margin == pytest.approx(50)
        assert portfolio.free_margin == pytest.approx(949.5)
        assert portfolio.unrealized_pnl == 0

    def test_open_short_position(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal(
            side=PositionSide.SHORT,
            stop_loss=51000,
        )
        execution = self.create_execution_result(
            side=PositionSide.SHORT,
        )

        portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.position.side == PositionSide.SHORT
        assert portfolio.position.stop_loss == pytest.approx(51000)
        assert portfolio.used_margin == pytest.approx(50)

    def test_open_position_with_take_profit(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            price=50000,
            stop_loss=49000,
            take_profit=52000,
        )
        execution = self.create_execution_result()

        portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.position.take_profit == pytest.approx(52000)

    def test_cannot_open_position_when_another_is_open(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        with pytest.raises(InvalidStateError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

    def test_rejected_execution_raises_error(self):

        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result(
            status=OrderStatus.REJECTED,
        )

        with pytest.raises(InvalidStateError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_entry_without_stop_loss_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            price=50000,
            stop_loss=None,
        )
        execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_invalid_stop_loss_after_execution_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal(stop_loss=49000)
        execution = self.create_execution_result(executed_price=48000)

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_insufficient_margin_is_rejected(self):
        portfolio = Portfolio(initial_balance=100)
        signal = self.create_signal()
        execution = self.create_execution_result(quantity=1)

        with pytest.raises(InvalidStateError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 100
        assert portfolio.position is None

    @pytest.mark.parametrize("leverage", [0, -1, float("inf"), float("nan")])
    def test_invalid_leverage_is_rejected(self, leverage):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=leverage, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_non_entry_signal_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = Signal(
            signal_type=SignalType.EXIT,
            side=PositionSide.LONG,
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_execution_side_mismatch_is_rejected(self):

        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal(side=PositionSide.LONG)
        execution = self.create_execution_result(side=PositionSide.SHORT)

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(signal, execution, leverage=10, entry_timestamp=self.ENTRY_TIMESTAMP, entry_signal_timestamp=signal.timestamp)

        assert portfolio.balance == 1000
        assert portfolio.position is None

    def test_open_position_uses_execution_timestamp(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        execution_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        portfolio.open_position(
            signal=signal,
            execution_result=execution,
            leverage=10,
            entry_timestamp=execution_timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

        assert portfolio.position.entry_timestamp == execution_timestamp
        assert portfolio.position.entry_timestamp != signal.timestamp

    def test_naive_entry_timestamp_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.open_position(
                signal=signal,
                execution_result=execution,
                leverage=10,
                entry_timestamp=datetime(2026, 1, 1, 1),
                entry_signal_timestamp=signal.timestamp,
            )

        assert portfolio.position is None
        assert portfolio.balance == 1000

    def test_invalid_entry_timestamp_type_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        with pytest.raises(TypeError):
            portfolio.open_position(
                signal=signal,
                execution_result=execution,
                leverage=10,
                entry_timestamp="2026-01-01 01:00:00",
                entry_signal_timestamp=signal.timestamp,
            )

        assert portfolio.position is None
        assert portfolio.balance == 1000

    def test_entry_timestamp_is_required(self):
        portfolio = Portfolio(initial_balance=1000)
        signal = self.create_signal()
        execution = self.create_execution_result()

        with pytest.raises(TypeError):
            portfolio.open_position(
                signal=signal,
                execution_result=execution,
                leverage=10,
                entry_signal_timestamp=signal.timestamp,
            )

        assert portfolio.position is None
        assert portfolio.balance == 1000


class TestPortfolioClosePosition:

    @staticmethod
    def create_close_context(exit_timestamp):
        return TradeCloseContext(
            exit_reason=ExitReason.STRATEGY_SIGNAL,
            exit_signal_timestamp=exit_timestamp,
            mae=0.0,
            mfe=0.0,
        )

    def create_execution_result(
        self,
        side: PositionSide = PositionSide.LONG,
        quantity: float = 0.01,
        requested_price: float = 52000,
        executed_price: float = 52000,
        commission: float = 0.52,
        status: OrderStatus = OrderStatus.FILLED,
    ) -> ExecutionResult:

        order_side = (
            OrderSide.SELL
            if side == PositionSide.LONG
            else OrderSide.BUY
        )

        order = Order(
            side=order_side,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )

        return ExecutionResult(
            order=order,
            status=status,
            requested_price=requested_price,
            executed_price=(
                executed_price
                if status == OrderStatus.FILLED
                else None
            ),
            commission=(
                commission
                if status == OrderStatus.FILLED
                else 0.0
            ),
            slippage=(
                abs(executed_price - requested_price) * quantity
                if status == OrderStatus.FILLED
                else 0.0
            ),
        )

    def test_close_long_position(self):
        portfolio = Portfolio(initial_balance=1000)

        entry_signal = TestPortfolioOpenPosition.create_signal()
        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result()
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        exit_execution = self.create_execution_result()

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=datetime(
                2026, 1, 1, 1, tzinfo=timezone.utc
            ),
            context=self.create_close_context(
                datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
            ),
        )

        assert trade.side == PositionSide.LONG
        assert trade.quantity == pytest.approx(0.01)
        assert trade.entry_price == pytest.approx(50000)
        assert trade.exit_price == pytest.approx(52000)

        assert trade.gross_pnl == pytest.approx(20)
        assert trade.net_pnl == pytest.approx(18.98)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(1018.98)
        assert portfolio.equity == pytest.approx(1018.98)
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == pytest.approx(1018.98)

        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade

    def test_close_short_position(self):

        portfolio = Portfolio(initial_balance=1000)

        entry_signal = TestPortfolioOpenPosition.create_signal(
            side=PositionSide.SHORT,
            stop_loss=51000,
        )
        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result(
                side=PositionSide.SHORT,
            )
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        exit_execution = self.create_execution_result(
            side=PositionSide.SHORT,
            executed_price=48000,
            commission=0.48,
        )

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=datetime(
                2026, 1, 1, 1, tzinfo=timezone.utc
            ),
            context=self.create_close_context(
                datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
            ),
        )

        assert trade.side == PositionSide.SHORT
        assert trade.quantity == pytest.approx(0.01)
        assert trade.entry_price == pytest.approx(50000)
        assert trade.exit_price == pytest.approx(48000)

        assert trade.gross_pnl == pytest.approx(20)
        assert trade.net_pnl == pytest.approx(19.02)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(1019.02)
        assert portfolio.equity == pytest.approx(1019.02)
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == pytest.approx(1019.02)

        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade

    def test_cannot_close_position_when_none_is_open(self):
        portfolio = Portfolio(initial_balance=1000)

        exit_execution = self.create_execution_result()

        with pytest.raises(InvalidStateError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

    def test_rejected_execution_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        entry_signal = open_position_test.create_signal()
        entry_execution = open_position_test.create_execution_result()

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        initial_balance = portfolio.balance
        initial_position = portfolio.position
        initial_trades = portfolio.trades

        exit_execution = self.create_execution_result(
            status=OrderStatus.REJECTED,
        )

        with pytest.raises(InvalidStateError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

        assert portfolio.balance == initial_balance
        assert portfolio.position == initial_position
        assert portfolio.trades == initial_trades

    def test_invalid_execution_result_type_raises_type_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        with pytest.raises(TypeError):
            portfolio.close_position(
                execution_result=None,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

    def test_invalid_exit_timestamp_type_raises_type_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        exit_execution = self.create_execution_result()

        with pytest.raises(TypeError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp="2026-01-01 01:00:00",
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

    def test_naive_exit_timestamp_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        initial_balance = portfolio.balance
        initial_position = portfolio.position
        initial_trades = portfolio.trades

        exit_execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(2026, 1, 1, 1),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

        assert portfolio.balance == initial_balance
        assert portfolio.position == initial_position
        assert portfolio.trades == initial_trades

    @pytest.mark.parametrize(
        "exit_timestamp",
        [
            datetime(2026, 1, 1, 0, tzinfo=timezone.utc),
            datetime(2025, 12, 31, 23, tzinfo=timezone.utc),
        ],
    )
    def test_exit_timestamp_must_be_later_than_entry(
        self,
        exit_timestamp,
    ):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        exit_execution = self.create_execution_result()

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=exit_timestamp,
                context=self.create_close_context(exit_timestamp),
            )

    def test_execution_side_mismatch_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        initial_balance = portfolio.balance
        initial_position = portfolio.position
        initial_trades = portfolio.trades

        exit_execution = self.create_execution_result(
            side=PositionSide.SHORT,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

        assert portfolio.balance == initial_balance
        assert portfolio.position == initial_position
        assert portfolio.trades == initial_trades

    def test_execution_quantity_mismatch_raises_error(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        initial_balance = portfolio.balance
        initial_position = portfolio.position
        initial_trades = portfolio.trades
        initial_equity = portfolio.equity
        initial_used_margin = portfolio.used_margin

        exit_execution = self.create_execution_result(
            quantity=0.02,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=exit_execution,
                exit_timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                context=self.create_close_context(
                    datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
                ),
            )

        assert portfolio.balance == initial_balance
        assert portfolio.position == initial_position
        assert portfolio.trades == initial_trades
        assert portfolio.equity == initial_equity
        assert portfolio.used_margin == initial_used_margin

    def test_close_losing_long_position(self):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=2,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        exit_execution = self.create_execution_result(
            side=PositionSide.LONG,
            executed_price=48000,
            commission=0.48,
        )

        trade = portfolio.close_position(
            execution_result=exit_execution,
            exit_timestamp=datetime(
                2026, 1, 1, 1, tzinfo=timezone.utc
            ),
            context=self.create_close_context(
                datetime(2026, 1, 1, 1, tzinfo=timezone.utc)
            ),
        )

        assert trade.gross_pnl == pytest.approx(-20)
        assert trade.net_pnl == pytest.approx(-20.98)

        assert portfolio.balance == pytest.approx(979.02)
        assert portfolio.equity == pytest.approx(979.02)
        assert portfolio.position is None
        assert len(portfolio.trades) == 1


class TestPortfolioRecordEquity:

    def test_record_equity_without_open_position(self):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        equity_point = portfolio.record_equity(
            timestamp=timestamp,
            current_price=50000,
        )

        assert isinstance(equity_point, EquityPoint)

        assert equity_point.timestamp == timestamp
        assert equity_point.balance == 1000
        assert equity_point.equity == 1000
        assert equity_point.used_margin == 0
        assert equity_point.free_margin == 1000
        assert equity_point.unrealized_pnl == 0

        assert len(portfolio.equity_curve) == 1
        assert portfolio.equity_curve[0] == equity_point

    def test_record_equity_with_open_position(self):
        portfolio = Portfolio(initial_balance=1000)

        entry_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        signal = Signal(
            signal_type=SignalType.ENTRY,
            side=PositionSide.LONG,
            timestamp=entry_timestamp,
            stop_loss=95,
        )

        execution_result = TestPortfolioOpenPosition.create_execution_result(
            side=PositionSide.LONG,
            quantity=2,
            executed_price=100,
            commission=0.2,
        )

        portfolio.open_position(
            signal=signal,
            execution_result=execution_result,
            leverage=2,
            entry_timestamp=entry_timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

        timestamp = datetime(
            2026, 1, 1, 2, tzinfo=timezone.utc
        )

        equity_point = portfolio.record_equity(
            timestamp=timestamp,
            current_price=110,
        )

        assert equity_point.timestamp == timestamp
        assert equity_point.balance == pytest.approx(999.8)
        assert equity_point.unrealized_pnl == pytest.approx(20)
        assert equity_point.equity == pytest.approx(1019.8)
        assert equity_point.used_margin == pytest.approx(100)
        assert equity_point.free_margin == pytest.approx(919.8)

        assert len(portfolio.equity_curve) == 1
        assert portfolio.equity_curve[0] == equity_point

    def test_naive_timestamp_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(InvalidParameterError):
            portfolio.record_equity(
                timestamp=datetime(2026, 1, 1, 1),
                current_price=50000,
            )

        assert portfolio.equity_curve == ()

    def test_duplicate_timestamp_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        portfolio.record_equity(
            timestamp=timestamp,
            current_price=50000,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.record_equity(
                timestamp=timestamp,
                current_price=51000,
            )

        assert len(portfolio.equity_curve) == 1
        assert portfolio.equity_curve[0].timestamp == timestamp
        assert portfolio.equity == 1000

    @pytest.mark.parametrize(
        "current_price",
        [
            0,
            -1,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
    )
    def test_invalid_current_price_is_rejected(self, current_price):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        with pytest.raises(ValueError):
            portfolio.record_equity(
                timestamp=timestamp,
                current_price=current_price,
            )

        assert portfolio.balance == 1000
        assert portfolio.equity == 1000
        assert portfolio.equity_curve == ()

    @pytest.mark.parametrize(
        "current_price",
        [
            "50000",
            None,
            [],
            {},
            True,
        ],
    )
    def test_non_numeric_current_price_is_rejected(
        self,
        current_price,
    ):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        with pytest.raises(TypeError):
            portfolio.record_equity(
                timestamp=timestamp,
                current_price=current_price,
            )

        assert portfolio.balance == 1000
        assert portfolio.equity == 1000
        assert portfolio.equity_curve == ()

    def test_out_of_order_timestamp_is_rejected(self):
        portfolio = Portfolio(initial_balance=1000)

        first_timestamp = datetime(
            2026, 1, 1, 2, tzinfo=timezone.utc
        )

        earlier_timestamp = datetime(
            2026, 1, 1, 1, tzinfo=timezone.utc
        )

        portfolio.record_equity(
            timestamp=first_timestamp,
            current_price=50000,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.record_equity(
                timestamp=earlier_timestamp,
                current_price=51000,
            )

        assert len(portfolio.equity_curve) == 1
        assert portfolio.equity_curve[0].timestamp == first_timestamp
        assert portfolio.equity == 1000

    def test_state_remains_unchanged_if_equity_calculation_fails(
        self,
        monkeypatch,
    ):
        portfolio = Portfolio(initial_balance=1000)

        open_position_test = TestPortfolioOpenPosition()

        portfolio.open_position(
            signal=open_position_test.create_signal(),
            execution_result=open_position_test.create_execution_result(),
            leverage=10,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=open_position_test.create_signal().timestamp,
        )

        initial_balance = portfolio.balance
        initial_equity = portfolio.equity
        initial_used_margin = portfolio.used_margin
        initial_free_margin = portfolio.free_margin
        initial_unrealized_pnl = portfolio.unrealized_pnl
        initial_equity_curve = portfolio.equity_curve

        def raise_error(self, current_price):
            raise RuntimeError("Simulated calculation failure")
        
        monkeypatch.setattr(
            Position,
            "calculate_unrealized_pnl",
            raise_error,
        )

        with pytest.raises(RuntimeError):
            portfolio.record_equity(
                timestamp=datetime(
                    2026, 1, 1, 1, tzinfo=timezone.utc
                ),
                current_price=51000,
            )

        assert portfolio.balance == initial_balance
        assert portfolio.equity == initial_equity
        assert portfolio.used_margin == initial_used_margin
        assert portfolio.free_margin == initial_free_margin
        assert portfolio.unrealized_pnl == initial_unrealized_pnl
        assert portfolio.equity_curve == initial_equity_curve

    def test_record_equity_with_too_large_price_raises_value_error(self):
        portfolio = Portfolio(initial_balance=1000)

        timestamp = datetime.now().astimezone()

        with pytest.raises(ValueError):
            portfolio.record_equity(
                timestamp=timestamp,
                current_price=10**1000,
            )


class TestPortfolioLiquidatePosition:

    EXIT_TIMESTAMP = datetime(
        2026, 1, 1, 1, tzinfo=timezone.utc
    )

    @staticmethod
    def create_open_position(
        side=PositionSide.LONG,
        leverage=2,
        initial_balance=1000,
    ):
        portfolio = Portfolio(initial_balance=initial_balance)

        entry_signal = TestPortfolioOpenPosition.create_signal(
            side=side,
            stop_loss=49000 if side == PositionSide.LONG else 51000,
        )

        entry_execution = (
            TestPortfolioOpenPosition.create_execution_result(
                side=side,
                quantity=0.01,
                executed_price=50000,
                commission=0.5,
            )
        )

        portfolio.open_position(
            signal=entry_signal,
            execution_result=entry_execution,
            leverage=leverage,
            entry_timestamp=TestPortfolioOpenPosition.ENTRY_TIMESTAMP,
            entry_signal_timestamp=entry_signal.timestamp,
        )

        return portfolio

    @staticmethod
    def create_execution_result(
        side=PositionSide.LONG,
        quantity=0.01,
        requested_price=40000,
        executed_price=40000,
        commission=0.4,
        status=OrderStatus.FILLED,
    ):
        order_side = (
            OrderSide.SELL
            if side == PositionSide.LONG
            else OrderSide.BUY
        )

        order = Order(
            side=order_side,
            order_type=OrderType.MARKET,
            quantity=quantity,
        )

        return ExecutionResult(
            order=order,
            status=status,
            requested_price=requested_price,
            executed_price=(
                executed_price
                if status == OrderStatus.FILLED
                else None
            ),
            commission=(
                commission
                if status == OrderStatus.FILLED
                else 0.0
            ),
            slippage=(
                abs(executed_price - requested_price) * quantity
                if status == OrderStatus.FILLED
                else 0.0
            ),
        )

    @staticmethod
    def create_context():
        return TradeCloseContext(
            exit_reason=ExitReason.LIQUIDATION,
            exit_signal_timestamp=None,
            mae=0.0,
            mfe=0.0,
        )

    def test_liquidate_long_position(self):
        portfolio = self.create_open_position()

        execution = self.create_execution_result()

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        assert trade.side == PositionSide.LONG
        assert trade.exit_reason == ExitReason.LIQUIDATION
        assert trade.exit_price == pytest.approx(40000)

        assert trade.gross_pnl == pytest.approx(-100)
        assert trade.exit_commission == pytest.approx(0.4)
        assert trade.liquidation_fee == pytest.approx(0.4)
        assert trade.insurance_fund_loss == pytest.approx(0)

        assert trade.net_pnl == pytest.approx(-101.3)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(898.7)
        assert portfolio.equity == pytest.approx(898.7)
        assert portfolio.used_margin == 0
        assert portfolio.free_margin == pytest.approx(898.7)

        assert len(portfolio.trades) == 1
        assert portfolio.trades[0] == trade

    def test_liquidate_short_position(self):
        portfolio = self.create_open_position(
            side=PositionSide.SHORT,
        )

        execution = self.create_execution_result(
            side=PositionSide.SHORT,
            requested_price=60000,
            executed_price=60000,
            commission=0.6,
        )

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        assert trade.side == PositionSide.SHORT
        assert trade.gross_pnl == pytest.approx(-100)
        assert trade.liquidation_fee == pytest.approx(0.6)
        assert trade.insurance_fund_loss == pytest.approx(0)
        assert trade.net_pnl == pytest.approx(-101.7)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(898.3)

    def test_liquidation_loss_is_capped_at_isolated_margin(self):
        portfolio = self.create_open_position(
            leverage=10,
        )

        execution = self.create_execution_result(
            requested_price=1000,
            executed_price=1000,
            commission=0.01,
        )

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        assert trade.margin == pytest.approx(50)
        assert trade.gross_pnl == pytest.approx(-490)
        assert trade.liquidation_fee == pytest.approx(0.01)

        total_loss = 490 + 0.01 + 0.01

        assert trade.insurance_fund_loss == pytest.approx(
            total_loss - trade.margin
        )
        assert trade.net_pnl == pytest.approx(-50.5)

        assert portfolio.position is None
        assert portfolio.balance == pytest.approx(949.5)

    def test_liquidation_fee_uses_actual_execution_price(self):
        portfolio = self.create_open_position()

        execution = self.create_execution_result(
            requested_price=40000,
            executed_price=39000,
            commission=0.39,
        )

        trade = portfolio.liquidate_position(
            execution_result=execution,
            exit_timestamp=self.EXIT_TIMESTAMP,
            liquidation_fee_rate=0.001,
            context=self.create_context(),
        )

        assert trade.exit_price == pytest.approx(39000)
        assert trade.liquidation_fee == pytest.approx(0.39)

    def test_liquidation_requires_open_position(self):
        portfolio = Portfolio(initial_balance=1000)

        with pytest.raises(InvalidStateError):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

    def test_rejected_liquidation_execution_is_rejected(self):
        portfolio = self.create_open_position()

        execution = self.create_execution_result(
            status=OrderStatus.REJECTED,
        )

        with pytest.raises(InvalidStateError):
            portfolio.liquidate_position(
                execution_result=execution,
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.balance == pytest.approx(999.5)
        assert portfolio.trades == ()

    def test_liquidation_execution_side_mismatch_is_rejected(self):
        portfolio = self.create_open_position(
            side=PositionSide.LONG,
        )

        execution = self.create_execution_result(
            side=PositionSide.SHORT,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=execution,
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_liquidation_execution_quantity_mismatch_is_rejected(self):
        portfolio = self.create_open_position()

        execution = self.create_execution_result(
            quantity=0.02,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=execution,
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    @pytest.mark.parametrize(
        "fee_rate",
        [
            -0.01,
            1,
            float("inf"),
            float("-inf"),
            float("nan"),
            True,
            "0.001",
            None,
        ],
    )
    def test_invalid_liquidation_fee_rate_is_rejected(
        self,
        fee_rate,
    ):
        portfolio = self.create_open_position()

        with pytest.raises((TypeError, InvalidParameterError)):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=fee_rate,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_non_liquidation_context_is_rejected(self):
        portfolio = self.create_open_position()

        context = TradeCloseContext(
            exit_reason=ExitReason.STOP_LOSS,
            exit_signal_timestamp=None,
            mae=0.0,
            mfe=0.0,
        )

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=self.EXIT_TIMESTAMP,
                liquidation_fee_rate=0.001,
                context=context,
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_liquidation_rejects_naive_exit_timestamp(self):
        portfolio = self.create_open_position()

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=datetime(2026, 1, 1, 1),
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_liquidation_rejects_exit_timestamp_before_entry(self):
        portfolio = self.create_open_position()

        with pytest.raises(InvalidParameterError):
            portfolio.liquidate_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=datetime(
                    2026, 1, 1, 0, tzinfo=timezone.utc
                ),
                liquidation_fee_rate=0.001,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()

    def test_close_position_rejects_liquidation_context(self):
        portfolio = self.create_open_position()

        with pytest.raises(InvalidParameterError):
            portfolio.close_position(
                execution_result=self.create_execution_result(),
                exit_timestamp=self.EXIT_TIMESTAMP,
                context=self.create_context(),
            )

        assert portfolio.position is not None
        assert portfolio.trades == ()
