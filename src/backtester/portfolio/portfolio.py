from datetime import datetime
from math import isfinite
from numbers import Real
from uuid import uuid4

from backtester.core.exceptions import (
    InvalidParameterError,
    InvalidStateError,
)
from backtester.core.signals import PositionSide, Signal, SignalType
from backtester.execution.models import (
    ExecutionResult,
    OrderSide,
    OrderStatus,
)
from backtester.portfolio.models import (
    EquityPoint,
    ExitReason,
    MarginMode,
    Trade,
    TradeCloseContext,
)
from backtester.portfolio.position import Position
from backtester.portfolio.collateral import CollateralPool
from backtester.portfolio.account_margin_engine import AccountMarginEngine
from backtester.portfolio.withdrawal_policy import WithdrawalPolicy


def _is_finite(value: Real) -> bool:
    try:
        return isfinite(value)
    except OverflowError:
        return False


class Portfolio:
    """Manage account balance, positions, trades, and equity."""

    def __init__(
        self,
        initial_balance: float,
        initial_cross_margin_allocation: float = 0.0,
        *,
        account_margin_engine: AccountMarginEngine | None = None,
        withdrawal_policy: WithdrawalPolicy | None = None,
        withdrawal_safety_buffer_mode: str = "fixed",
        withdrawal_safety_buffer_value: float = 0.0,
    ):
        if isinstance(initial_balance, bool) or not isinstance(
            initial_balance, Real
        ):
            raise TypeError("initial_balance must be a real number")

        if not _is_finite(initial_balance) or initial_balance <= 0:
            raise ValueError(
                "initial_balance must be finite and greater than zero"
            )

        if isinstance(initial_cross_margin_allocation, bool) or not isinstance(
            initial_cross_margin_allocation, Real
        ):
            raise TypeError(
                "initial_cross_margin_allocation must be a real number"
            )

        if (
            not _is_finite(initial_cross_margin_allocation)
            or initial_cross_margin_allocation < 0
        ):
            raise ValueError(
                "initial_cross_margin_allocation must be finite "
                "and non-negative"
            )

        if initial_cross_margin_allocation > initial_balance:
            raise ValueError(
                "initial_cross_margin_allocation cannot exceed initial_balance"
            )

        # Validate injected services.
        if account_margin_engine is not None and not isinstance(
            account_margin_engine, AccountMarginEngine
        ):
            raise TypeError(
                "account_margin_engine must be an AccountMarginEngine"
            )

        if withdrawal_policy is not None and not isinstance(
            withdrawal_policy, WithdrawalPolicy
        ):
            raise TypeError(
                "withdrawal_policy must be a WithdrawalPolicy"
            )

        if (account_margin_engine is None) != (withdrawal_policy is None):
            raise InvalidParameterError(
                "AccountMarginEngine and WithdrawalPolicy "
                "must be provided together"
            )

        # Validate safety buffer configuration.
        if not isinstance(withdrawal_safety_buffer_mode, str):
            raise TypeError(
                "withdrawal_safety_buffer_mode must be a string"
            )

        if withdrawal_safety_buffer_mode not in ("fixed", "percentage"):
            raise InvalidParameterError(
                "withdrawal_safety_buffer_mode must be "
                "'fixed' or 'percentage'"
            )

        if isinstance(withdrawal_safety_buffer_value, bool) or not isinstance(
            withdrawal_safety_buffer_value, Real
        ):
            raise TypeError(
                "withdrawal_safety_buffer_value must be a real number"
            )

        if (
            not _is_finite(withdrawal_safety_buffer_value)
            or withdrawal_safety_buffer_value < 0
        ):
            raise InvalidParameterError(
                "withdrawal_safety_buffer_value must be finite "
                "and non-negative"
            )

        if (
            withdrawal_safety_buffer_mode == "percentage"
            and withdrawal_safety_buffer_value >= 1
        ):
            raise InvalidParameterError(
                "Percentage safety buffer must be less than 1"
            )

        # Store initial account state.
        self._initial_balance = float(initial_balance)
        self._balance = float(initial_balance)

        self._collateral_pool = CollateralPool(
            initial_balance=float(initial_cross_margin_allocation),
        )

        # Store injected services and configuration.
        self._account_margin_engine = account_margin_engine
        self._withdrawal_policy = withdrawal_policy
        self._withdrawal_safety_buffer_mode = (
            withdrawal_safety_buffer_mode
        )
        self._withdrawal_safety_buffer_value = float(
            withdrawal_safety_buffer_value
        )

        # Initialize portfolio state.
        self._position: Position | None = None
        self._trades: list[Trade] = []
        self._equity_curve: list[EquityPoint] = []

        self._equity = self._balance
        self._used_margin = 0.0
        self._free_margin = self._equity
        self._unrealized_pnl = 0.0

    def open_position(
        self,
        signal: Signal,
        execution_result: ExecutionResult,
        leverage: float,
        entry_timestamp: datetime,
        entry_signal_timestamp: datetime,
    ) -> None:
        # Validate portfolio state.
        if self._position is not None:
            raise InvalidStateError(
                "Cannot open a new position while another position is open"
            )

        # Validate signal.
        if not isinstance(signal, Signal):
            raise TypeError("signal must be a Signal")

        if signal.signal_type != SignalType.ENTRY:
            raise InvalidParameterError(
                "Only ENTRY signals can open a position"
            )

        if signal.stop_loss is None:
            raise InvalidParameterError(
                "A stop loss is required to open a position"
            )

        # Validate entry timestamp.
        if not isinstance(entry_timestamp, datetime):
            raise TypeError("entry_timestamp must be a datetime")

        if (
            entry_timestamp.tzinfo is None
            or entry_timestamp.utcoffset() is None
        ):
            raise InvalidParameterError(
                "entry_timestamp must be timezone-aware"
            )

        # Validate entry signal timestamp.
        if not isinstance(entry_signal_timestamp, datetime):
            raise TypeError("entry_signal_timestamp must be a datetime")

        if (
            entry_signal_timestamp.tzinfo is None
            or entry_signal_timestamp.utcoffset() is None
        ):
            raise InvalidParameterError(
                "entry_signal_timestamp must be timezone-aware"
            )

        if entry_signal_timestamp > entry_timestamp:
            raise InvalidParameterError(
                "entry_signal_timestamp cannot be later than entry_timestamp"
            )

        # Validate execution result.
        if not isinstance(execution_result, ExecutionResult):
            raise TypeError(
                "execution_result must be an ExecutionResult"
            )

        if execution_result.status != OrderStatus.FILLED:
            raise InvalidStateError(
                "Cannot open a position with an unfilled order"
            )

        expected_order_side = (
            OrderSide.BUY
            if signal.side == PositionSide.LONG
            else OrderSide.SELL
        )

        if execution_result.order.side != expected_order_side:
            raise InvalidParameterError(
                "Execution order side does not match signal side"
            )

        # Validate leverage.
        if isinstance(leverage, bool) or not isinstance(leverage, Real):
            raise TypeError("leverage must be a real number")

        if not _is_finite(leverage) or leverage < 1:
            raise InvalidParameterError(
                "leverage must be finite and greater than or equal to 1"
            )

        # Extract execution information.
        entry_price = execution_result.executed_price
        entry_commission = execution_result.commission
        quantity = execution_result.order.quantity
        stop_loss = signal.stop_loss
        take_profit = signal.take_profit
        entry_requested_price = execution_result.requested_price
        entry_slippage = execution_result.slippage

        # Validate stop-loss direction against actual execution price.
        if signal.side == PositionSide.LONG:
            if stop_loss >= entry_price:
                raise InvalidParameterError(
                    "Stop loss must be below entry price for a LONG position"
                )

            if take_profit is not None and take_profit <= entry_price:
                raise InvalidParameterError(
                    "Take profit must be above entry price for a LONG position"
                )

        elif signal.side == PositionSide.SHORT:
            if stop_loss <= entry_price:
                raise InvalidParameterError(
                    "Stop loss must be above entry price for a SHORT position"
                )

            if take_profit is not None and take_profit >= entry_price:
                raise InvalidParameterError(
                    "Take profit must be below entry price for a SHORT position"
                )

        # Build the new position before modifying portfolio state.
        new_position = Position(
            side=signal.side,
            quantity=quantity,
            entry_price=entry_price,
            entry_timestamp=entry_timestamp,
            entry_signal_timestamp=entry_signal_timestamp,
            entry_requested_price=entry_requested_price,
            entry_slippage=entry_slippage,
            entry_commission=entry_commission,
            stop_loss=stop_loss,
            take_profit=take_profit,
            leverage=leverage,
        )


        # Determine the active margin mode.
        is_cross_margin = self._account_margin_engine is not None

        required_margin = new_position.margin

        if is_cross_margin:
            # Calculate the resulting Cross Pool balance.
            new_pool_balance = (
                self._collateral_pool.balance - entry_commission
            )

            new_pool_balance = self._validate_finite_result(
                new_pool_balance,
                "Cross Pool balance",
            )

            if new_pool_balance < 0:
                raise InvalidStateError(
                    "Insufficient Cross Margin collateral to pay entry commission"
                )

            # Calculate the resulting total Portfolio balance.
            new_balance = self._balance - entry_commission

            new_balance = self._validate_finite_result(
                new_balance,
                "Balance",
            )

            # Calculate the account margin state after opening the position.
            snapshot = self._account_margin_engine.calculate_snapshot(
                pool_balance=new_pool_balance,
                position=new_position,
                market_price=entry_price,
            )

            # Use the Cross snapshot to validate account-level margin.
            if snapshot.free_margin < 0:
                raise InvalidStateError(
                    "Insufficient Cross Margin free margin to open the position"
                )

            # Portfolio metrics represent the total account.
            new_equity = new_balance
            new_used_margin = snapshot.used_margin
            new_free_margin = new_equity - new_used_margin

        else:
            # Preserve the existing Isolated Margin accounting.
            new_balance = self._balance - entry_commission

            new_equity = new_balance
            new_used_margin = required_margin
            new_free_margin = new_equity - new_used_margin

        # Validate calculation results.
        new_balance = self._validate_finite_result(
            new_balance,
            "Balance",
        )

        new_equity = self._validate_finite_result(
            new_equity,
            "Equity",
        )

        new_used_margin = self._validate_finite_result(
            new_used_margin,
            "Used margin",
        )

        new_free_margin = self._validate_finite_result(
            new_free_margin,
            "Free margin",
        )

        if new_free_margin < 0:
            raise InvalidStateError(
                "Insufficient free margin to open the position"
            )

        # Commit the new state only after all calculations succeed.
        if is_cross_margin and entry_commission > 0:
            self._collateral_pool._withdraw(entry_commission)

        self._balance = new_balance
        self._position = new_position
        self._unrealized_pnl = 0.0
        self._equity = new_equity
        self._used_margin = new_used_margin
        self._free_margin = new_free_margin

    def close_position(
        self,
        execution_result: ExecutionResult,
        exit_timestamp: datetime,
        context: TradeCloseContext,
    ) -> Trade:

        # Validate portfolio state.
        if self._position is None:
            raise InvalidStateError(
                "Cannot close a position when no position is open"
            )

        # Validate execution result.
        if not isinstance(execution_result, ExecutionResult):
            raise TypeError(
                "execution_result must be an ExecutionResult"
            )

        if execution_result.status != OrderStatus.FILLED:
            raise InvalidStateError(
                "Cannot close a position with an unfilled order"
            )

        # Validate close context.
        if not isinstance(context, TradeCloseContext):
            raise TypeError(
                "context must be a TradeCloseContext"
            )

        if context.exit_reason == ExitReason.LIQUIDATION:
            raise InvalidParameterError(
                "Liquidation must be processed through liquidate_position"
            )

        # Validate exit timestamp.
        if not isinstance(exit_timestamp, datetime):
            raise TypeError("exit_timestamp must be a datetime")

        if (
            exit_timestamp.tzinfo is None
            or exit_timestamp.utcoffset() is None
        ):
            raise InvalidParameterError(
                "exit_timestamp must be timezone-aware"
            )

        position = self._position

        if exit_timestamp <= position.entry_timestamp:
            raise InvalidParameterError(
                "exit_timestamp must be later than entry_timestamp"
            )

        # Validate execution order.
        expected_order_side = (
            OrderSide.SELL
            if position.side == PositionSide.LONG
            else OrderSide.BUY
        )

        if execution_result.order.side != expected_order_side:
            raise InvalidParameterError(
                "Execution order side does not match closing direction"
            )

        if execution_result.order.quantity != position.quantity:
            raise InvalidParameterError(
                "Execution quantity must match position quantity"
            )

        # Extract execution information.
        exit_price = execution_result.executed_price
        exit_requested_price = execution_result.requested_price
        exit_slippage = execution_result.slippage
        exit_commission = execution_result.commission

        # Calculate realized PnL.
        gross_pnl = position.calculate_unrealized_pnl(exit_price)

        gross_pnl = self._validate_finite_result(
            gross_pnl, "Gross PnL"
        )

        # Determine the active margin mode.
        is_cross_margin = self._account_margin_engine is not None

        margin_mode = (
            MarginMode.CROSS
            if is_cross_margin
            else MarginMode.ISOLATED
        )

        # Calculate the realized balance change.
        balance_change = gross_pnl - exit_commission

        balance_change = self._validate_finite_result(
            balance_change, "Balance change"
        )

        new_balance = self._balance + balance_change

        new_balance = self._validate_finite_result(
            new_balance, "Balance"
        )

        # Calculate the resulting Cross Pool balance.
        new_pool_balance = None

        if is_cross_margin:
            new_pool_balance = (
                self._collateral_pool.balance + balance_change
            )

            new_pool_balance = self._validate_finite_result(
                new_pool_balance, "Cross Pool balance"
            )

            if new_pool_balance < 0:
                raise InvalidStateError(
                    "Insufficient Cross Margin collateral "
                    "to settle the position"
                )


        # Build the completed trade before modifying portfolio state.
        trade = Trade(
            trade_id=uuid4(),
            side=position.side,
            quantity=position.quantity,
            entry_price=position.entry_price,
            exit_price=exit_price,
            entry_timestamp=position.entry_timestamp,
            exit_timestamp=exit_timestamp,
            entry_signal_timestamp=position.entry_signal_timestamp,
            exit_signal_timestamp=context.exit_signal_timestamp,
            exit_reason=context.exit_reason,
            initial_stop_loss=position.stop_loss,
            initial_take_profit=position.take_profit,
            entry_requested_price=position.entry_requested_price,
            exit_requested_price=exit_requested_price,
            entry_slippage=position.entry_slippage,
            exit_slippage=exit_slippage,
            entry_commission=position.entry_commission,
            exit_commission=exit_commission,
            leverage=position.leverage,
            margin=position.margin,
            mae=context.mae,
            mfe=context.mfe,
            margin_mode=margin_mode,
        )

        # Commit the Cross Pool balance.
        if is_cross_margin and balance_change > 0:
            self._collateral_pool._deposit(balance_change)

        elif is_cross_margin and balance_change < 0:
            self._collateral_pool._withdraw(-balance_change)

        # Commit the new state.
        self._balance = new_balance
        self._position = None

        self._unrealized_pnl = 0.0
        self._equity = new_balance
        self._used_margin = 0.0
        self._free_margin = new_balance

        self._trades.append(trade)

        return trade

    def liquidate_position(
        self,
        execution_result: ExecutionResult,
        exit_timestamp: datetime,
        liquidation_fee_rate: float,
        context: TradeCloseContext,
    ) -> Trade:
        # Validate portfolio state.
        if self._position is None:
            raise InvalidStateError(
                "Cannot liquidate a position when no position is open"
            )

        # Validate execution result.
        if not isinstance(execution_result, ExecutionResult):
            raise TypeError(
                "execution_result must be an ExecutionResult"
            )

        if execution_result.status != OrderStatus.FILLED:
            raise InvalidStateError(
                "Cannot liquidate a position with an unfilled order"
            )

        # Validate close context.
        if not isinstance(context, TradeCloseContext):
            raise TypeError(
                "context must be a TradeCloseContext"
            )

        if context.exit_reason != ExitReason.LIQUIDATION:
            raise InvalidParameterError(
                "Liquidation requires an LIQUIDATION exit reason"
            )

        # Validate exit timestamp.
        if not isinstance(exit_timestamp, datetime):
            raise TypeError("exit_timestamp must be a datetime")

        if (
            exit_timestamp.tzinfo is None
            or exit_timestamp.utcoffset() is None
        ):
            raise InvalidParameterError(
                "exit_timestamp must be timezone-aware"
            )

        position = self._position

        if exit_timestamp <= position.entry_timestamp:
            raise InvalidParameterError(
                "exit_timestamp must be later than entry_timestamp"
            )

        # Validate liquidation fee rate.
        if isinstance(liquidation_fee_rate, bool) or not isinstance(
            liquidation_fee_rate, Real
        ):
            raise TypeError(
                "liquidation_fee_rate must be a real number"
            )

        if (
            not _is_finite(liquidation_fee_rate)
            or liquidation_fee_rate < 0
            or liquidation_fee_rate >= 1
        ):
            raise InvalidParameterError(
                "liquidation_fee_rate must be finite and in [0, 1)"
            )

        # Validate execution order.
        expected_order_side = (
            OrderSide.SELL
            if position.side == PositionSide.LONG
            else OrderSide.BUY
        )

        if execution_result.order.side != expected_order_side:
            raise InvalidParameterError(
                "Execution order side does not match closing direction"
            )

        if execution_result.order.quantity != position.quantity:
            raise InvalidParameterError(
                "Execution quantity must match position quantity"
            )

        # Extract execution information.
        exit_price = execution_result.executed_price
        exit_requested_price = execution_result.requested_price
        exit_slippage = execution_result.slippage
        exit_commission = execution_result.commission

        # Calculate realized PnL using the actual execution price.
        gross_pnl = position.calculate_unrealized_pnl(exit_price)

        gross_pnl = self._validate_finite_result(
            gross_pnl, "Gross PnL"
        )

        # Calculate liquidation fee using actual exit notional.
        liquidation_fee = (
            position.quantity
            * exit_price
            * liquidation_fee_rate
        )

        liquidation_fee = self._validate_finite_result(
            liquidation_fee, "Liquidation fee"
        )

        # Calculate total liquidation loss.
        total_liquidation_loss = (
            -gross_pnl
            + exit_commission
            + liquidation_fee
        )

        total_liquidation_loss = self._validate_finite_result(
            total_liquidation_loss,
            "Total liquidation loss",
        )

        total_liquidation_loss = max(
            0.0,
            total_liquidation_loss,
        )

        # Determine the active margin mode.
        is_cross_margin = self._account_margin_engine is not None

        margin_mode = (
            MarginMode.CROSS
            if is_cross_margin
            else MarginMode.ISOLATED
        )

        # Determine the trader's maximum liquidation loss.
        pool_balance_before_liquidation = (
            self._collateral_pool.balance
            if is_cross_margin
            else None
        )

        loss_limit = (
            pool_balance_before_liquidation
            if is_cross_margin
            else position.margin
        )

        trader_liquidation_loss = min(
            loss_limit,
            total_liquidation_loss,
        )

        insurance_fund_loss = max(
            0.0,
            total_liquidation_loss - loss_limit,
        )

        # Calculate the resulting total Portfolio balance.
        new_balance = self._balance - trader_liquidation_loss

        new_balance = self._validate_finite_result(
            new_balance, "Balance"
        )

        # Calculate the resulting Cross Pool balance.
        new_pool_balance = None

        if is_cross_margin:
            new_pool_balance = (
                pool_balance_before_liquidation
                - trader_liquidation_loss
            )

            new_pool_balance = self._validate_finite_result(
                new_pool_balance,
                "Cross Pool balance",
            )

            if new_pool_balance < 0:
                raise InvalidStateError(
                    "Cross Pool balance cannot become negative"
                )

        # Build the completed trade before modifying portfolio state.
        trade = Trade(
            trade_id=uuid4(),
            side=position.side,
            quantity=position.quantity,
            entry_price=position.entry_price,
            exit_price=exit_price,
            entry_timestamp=position.entry_timestamp,
            exit_timestamp=exit_timestamp,
            entry_signal_timestamp=position.entry_signal_timestamp,
            exit_signal_timestamp=None,
            exit_reason=ExitReason.LIQUIDATION,
            initial_stop_loss=position.stop_loss,
            initial_take_profit=position.take_profit,
            entry_requested_price=position.entry_requested_price,
            exit_requested_price=exit_requested_price,
            entry_slippage=position.entry_slippage,
            exit_slippage=exit_slippage,
            entry_commission=position.entry_commission,
            exit_commission=exit_commission,
            leverage=position.leverage,
            margin=position.margin,
            mae=context.mae,
            mfe=context.mfe,
            liquidation_fee=liquidation_fee,
            insurance_fund_loss=insurance_fund_loss,
            margin_mode=margin_mode,
            cross_pool_balance_before_liquidation=(
                pool_balance_before_liquidation
            ),
        )

        # Commit the Cross Pool balance.
        if is_cross_margin and trader_liquidation_loss > 0:
            self._collateral_pool._withdraw(
                trader_liquidation_loss
            )

        # Commit the Portfolio state.
        self._balance = new_balance
        self._position = None

        self._unrealized_pnl = 0.0
        self._equity = new_balance
        self._used_margin = 0.0
        self._free_margin = new_balance

        # Register the completed trade after successful state updates.
        self._trades.append(trade)

        return trade

    def allocate_to_cross_pool(self, amount: float) -> None:
        """Transfer unallocated balance into the Cross Margin pool."""

        if isinstance(amount, bool) or not isinstance(amount, Real):
            raise TypeError("amount must be a real number")

        if not _is_finite(amount) or amount <= 0:
            raise InvalidParameterError(
                "amount must be finite and greater than zero"
            )

        if amount > self.unallocated_balance:
            raise InvalidStateError(
                "Insufficient unallocated balance"
            )

        self._collateral_pool._deposit(float(amount))

    def withdraw_from_cross_pool(
        self,
        amount: float,
        market_price: float | None = None,
    ) -> None:
        """Transfer collateral from the Cross Margin pool to unallocated balance."""

        # Ensure Cross Margin services are configured.
        if (
            self._account_margin_engine is None
            or self._withdrawal_policy is None
        ):
            raise InvalidStateError(
                "Cross Margin withdrawal services are not configured"
            )

        # Validate withdrawal amount.
        if isinstance(amount, bool) or not isinstance(amount, Real):
            raise TypeError("amount must be a real number")

        if not _is_finite(amount) or amount <= 0:
            raise InvalidParameterError(
                "amount must be finite and greater than zero"
            )

        amount = float(amount)

        # Validate available collateral.
        if amount > self._collateral_pool.balance:
            raise InvalidStateError(
                "Insufficient collateral balance"
            )

        # Validate market price when a position is open.
        if self._position is not None:
            if market_price is None:
                raise InvalidParameterError(
                    "market_price is required when a position is open"
                )

        elif market_price is not None:
            if isinstance(market_price, bool) or not isinstance(
                market_price, Real
            ):
                raise TypeError("market_price must be a real number")

            if not _is_finite(market_price) or market_price <= 0:
                raise InvalidParameterError(
                    "market_price must be finite and positive"
                )

        # Calculate the current account margin snapshot.
        snapshot = self._account_margin_engine.calculate_snapshot(
            pool_balance=self._collateral_pool.balance,
            position=self._position,
            market_price=market_price,
        )

        # Calculate the absolute safety buffer.
        if self._withdrawal_safety_buffer_mode == "fixed":
            safety_buffer = self._withdrawal_safety_buffer_value

        else:
            safety_buffer = (
                snapshot.maintenance_margin
                + snapshot.liquidation_fee_reserve
            ) * self._withdrawal_safety_buffer_value

        safety_buffer = self._validate_finite_result(
            safety_buffer,
            "Withdrawal safety buffer",
        )

        # Delegate the withdrawal decision to the policy.
        if not self._withdrawal_policy.can_withdraw(
            snapshot=snapshot,
            withdrawal_amount=amount,
            safety_buffer=safety_buffer,
        ):
            raise InvalidStateError(
                "Withdrawal rejected by the active withdrawal policy"
            )

        # Commit the transfer only after all validations succeed.
        self._collateral_pool._withdraw(amount)

    def update_equity(self, current_price: float) -> None:
        if isinstance(current_price, bool) or not isinstance(
            current_price, Real
        ):
            raise TypeError("current_price must be a real number")

        if not _is_finite(current_price) or current_price <= 0:
            raise ValueError("current_price must be finite and positive")

        current_price = float(current_price)

        (
            new_unrealized_pnl,
            new_equity,
            new_used_margin,
            new_free_margin,
        ) = self._calculate_equity_state(current_price)

        self._unrealized_pnl = new_unrealized_pnl
        self._equity = new_equity
        self._used_margin = new_used_margin
        self._free_margin = new_free_margin

    def record_equity(
        self,
        timestamp: datetime,
        current_price: float,
    ) -> EquityPoint:
        """Update portfolio equity and record an equity point."""

        if not isinstance(timestamp, datetime):
            raise TypeError("timestamp must be a datetime.")

        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise InvalidParameterError(
                "timestamp must be timezone-aware."
            )

        if self._equity_curve and timestamp <= self._equity_curve[-1].timestamp:
            raise InvalidParameterError(
                "timestamp must be later than the previous equity point."
            )

        if (
            isinstance(current_price, bool)
            or not isinstance(current_price, Real)
        ):
            raise TypeError("current_price must be a real number.")

        if not _is_finite(current_price) or current_price <= 0:
            raise ValueError("current_price must be finite and positive.")

        current_price = float(current_price)

        (
            new_unrealized_pnl,
            new_equity,
            new_used_margin,
            new_free_margin,
        ) = self._calculate_equity_state(current_price)

        equity_point = EquityPoint(
            timestamp=timestamp,
            balance=self._balance,
            equity=new_equity,
            used_margin=new_used_margin,
            free_margin=new_free_margin,
            unrealized_pnl=new_unrealized_pnl,
        )

        # Commit state only after successful validation and construction.
        self._unrealized_pnl = new_unrealized_pnl
        self._equity = new_equity
        self._used_margin = new_used_margin
        self._free_margin = new_free_margin

        self._equity_curve.append(equity_point)

        return equity_point

    def _calculate_equity_state(
        self,
        current_price: float,
    ) -> tuple[float, float, float, float]:
        """Calculate unrealized PnL, equity, used margin, and free margin."""

        if self._position is None:
            unrealized_pnl = 0.0
            equity = self._balance
            used_margin = 0.0
            free_margin = equity

        else:
            unrealized_pnl = self._position.calculate_unrealized_pnl(
                current_price
            )

            unrealized_pnl = self._validate_finite_result(
                unrealized_pnl, "Unrealized PnL"
            )

            equity = self._balance + unrealized_pnl

            equity = self._validate_finite_result(
                equity, "Equity"
            )

            used_margin = self._position.margin

            used_margin = self._validate_finite_result(
                used_margin, "Used margin"
            )

            free_margin = equity - used_margin

            free_margin = self._validate_finite_result(
                free_margin, "Free margin"
            )

        return unrealized_pnl, equity, used_margin, free_margin

    @staticmethod
    def _validate_finite_result(value: float, name: str) -> float:
        if not _is_finite(value):
            raise InvalidStateError(
                f"{name} calculation resulted in a non-finite value"
            )

        return value

    @property
    def initial_balance(self) -> float:
        return self._initial_balance

    @property
    def balance(self) -> float:
        return self._balance

    @property
    def equity(self) -> float:
        return self._equity

    @property
    def used_margin(self) -> float:
        return self._used_margin

    @property
    def free_margin(self) -> float:
        return self._free_margin

    @property
    def unrealized_pnl(self) -> float:
        return self._unrealized_pnl

    @property
    def position(self) -> Position | None:
        return self._position

    @property
    def trades(self) -> tuple[Trade, ...]:
        return tuple(self._trades)

    @property
    def equity_curve(self) -> tuple[EquityPoint, ...]:
        return tuple(self._equity_curve)

    @property
    def account_margin_engine(self) -> AccountMarginEngine | None:
        """Return the Cross Margin account engine, if configured."""
        return self._account_margin_engine

    @property
    def collateral_pool(self) -> CollateralPool:
        """Return the Cross Margin collateral pool."""
        return self._collateral_pool

    @property
    def unallocated_balance(self) -> float:
        """Return the balance not allocated to the Cross Margin pool."""
        return self._balance - self._collateral_pool.balance
