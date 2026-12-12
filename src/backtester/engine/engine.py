from collections.abc import Iterable
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import chain
from math import isfinite
from numbers import Real
from uuid import uuid4

from backtester.core.exceptions import DataSequenceError, InvalidStateError
from backtester.core.signals import PositionSide, Signal, SignalType
from backtester.data.models import Bar, MarketDataInfo
from backtester.engine.config import BacktestConfig
from backtester.engine.models import (
    BacktestMetadata,
    BacktestResult,
    OrderAction,
    PendingOrder,
    LiquidationStatus,
)
from backtester.execution.factory import OrderFactory
from backtester.execution.models import (
    ExecutionResult,
    OrderSide,
    OrderStatus,
)
from backtester.execution.simulator import ExecutionSimulator
from backtester.indicators.engine import IndicatorEngine
from backtester.portfolio.base import BasePositionSizer
from backtester.portfolio.models import (
    EquityPoint,
    ExitReason,
    MarginMode,
    Trade,
    TradeCloseContext,
)
from backtester.portfolio.portfolio import Portfolio
from backtester.risk.base import BaseStopLossProvider
from backtester.strategies.base import BaseStrategy


class BacktestingEngine:
    """Coordinate the execution of a complete backtest."""

    def __init__(
        self,
        strategy: BaseStrategy,
        indicator_engine: IndicatorEngine,
        execution_simulator: ExecutionSimulator,
        portfolio: Portfolio,
        position_sizer: BasePositionSizer,
        stop_loss_provider: BaseStopLossProvider,
        config: BacktestConfig,
        market_data: MarketDataInfo,
    ) -> None:

        # Validate dependencies.
        dependencies = {
            "strategy": (strategy, BaseStrategy),
            "indicator_engine": (indicator_engine, IndicatorEngine),
            "execution_simulator": (
                execution_simulator,
                ExecutionSimulator,
            ),
            "portfolio": (portfolio, Portfolio),
            "position_sizer": (
                position_sizer,
                BasePositionSizer,
            ),
            "stop_loss_provider": (
                stop_loss_provider,
                BaseStopLossProvider,
            ),
            "config": (config, BacktestConfig),
            "market_data": (market_data, MarketDataInfo),
        }

        for name, (value, expected_type) in dependencies.items():
            if not isinstance(value, expected_type):
                raise TypeError(
                    f"{name} must be an instance of "
                    f"{expected_type.__name__}"
                )

        self._strategy = strategy
        self._indicator_engine = indicator_engine
        self._execution_simulator = execution_simulator
        self._portfolio = portfolio
        self._position_sizer = position_sizer
        self._stop_loss_provider = stop_loss_provider
        self._config = config

        self._validate_execution_rates()
        self._validate_initial_portfolio()

        self._has_run = False
        self._market_data = market_data
        self._position_highest_price: float | None = None
        self._position_lowest_price: float | None = None
        self._rejected_orders: list[ExecutionResult] = []

    def run(
        self,
        bars: Iterable[Bar],
        cancel_event=None,
    ) -> BacktestResult:

        if self._has_run:
            raise InvalidStateError(
                "BacktestingEngine has already been run"
            )

        validated_bars = iter(self._iter_validated_bars(bars))
        first_bar = next(validated_bars)

        self._has_run = True
        self._strategy.reset()
        self._indicator_engine.reset()

        # Capture metadata at the beginning of the run.
        run_id = str(uuid4())
        created_at = datetime.now(timezone.utc)

        strategy_parameters = tuple(
            self._strategy.parameters.items()
        )

        indicator_configurations = tuple(
            self._indicator_engine.configurations.items()
        )

        pending_order = None
        last_bar = first_bar

        for bar in chain((first_bar,), validated_bars):

            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Backtest cancelled by user.")

            last_bar = bar

            # Check whether the position that existed at the
            # beginning of this bar must be liquidated.
            liquidation_status = self._process_liquidation(bar)

            if liquidation_status is LiquidationStatus.NOT_TRIGGERED:
                position_before_pending = self._portfolio.position

                self._process_pending_order(
                    pending_order=pending_order,
                    bar=bar,
                )

                position_after_pending = self._portfolio.position

                # Check liquidation again if a new position was opened.
                if (
                    position_after_pending is not None
                    and position_after_pending is not position_before_pending
                ):
                    liquidation_status = self._process_liquidation(bar)

                if liquidation_status is LiquidationStatus.NOT_TRIGGERED:
                    self._process_stop_conditions(bar)

            # Track the full bar range if the position is still open.
            if self._portfolio.position is not None:
                self._update_position_extremes(bar)

            indicators = self._update_indicators(bar)

            self._record_equity(bar)

            signal = self._generate_signal(
                bar=bar,
                indicators=indicators,
            )

            pending_order = self._create_pending_order(
                signal=signal,
                bar=bar,
            )

        unfilled_orders = (
            (pending_order,)
            if pending_order is not None
            else ()
        )

        metadata = BacktestMetadata(
            run_id=run_id,
            created_at=created_at,
            strategy_name=self._strategy.name,
            strategy_parameters=strategy_parameters,
            indicator_configurations=indicator_configurations,
            market_data=self._market_data,
            config=self._config,
            data_start_time=first_bar.timestamp,
            data_end_time=last_bar.timestamp + self._config.bar_duration,
            group_id=self._config.group_id,
        )

        return BacktestResult(
            initial_balance=self._portfolio.initial_balance,
            final_balance=self._portfolio.balance,
            final_equity=self._portfolio.equity,
            final_position=self._portfolio.position,
            final_price=last_bar.close,
            trades=self._portfolio.trades,
            equity_curve=self._portfolio.equity_curve,
            unfilled_orders=unfilled_orders,
            rejected_orders=tuple(self._rejected_orders),
            metadata=metadata,
        )

    def _validate_execution_rates(self) -> None:
        """Ensure execution rates match the backtest configuration."""

        if (
            self._execution_simulator.commission_rate
            != self._config.commission_rate
        ):
            raise ValueError(
                "ExecutionSimulator commission_rate must match "
                "BacktestConfig commission_rate"
            )

        if (
            self._execution_simulator.slippage_rate
            != self._config.slippage_rate
        ):
            raise ValueError(
                "ExecutionSimulator slippage_rate must match "
                "BacktestConfig slippage_rate"
            )

    def _validate_initial_portfolio(self) -> None:
        """Ensure the portfolio is ready for a fresh backtest."""

        if (
            self._portfolio.initial_balance
            != self._config.initial_balance
        ):
            raise ValueError(
                "Portfolio initial_balance must match "
                "BacktestConfig initial_balance"
            )

        if self._portfolio.position is not None:
            raise InvalidStateError(
                "Portfolio must not have an open position"
            )

        if self._portfolio.trades:
            raise InvalidStateError(
                "Portfolio must not contain previous trades"
            )

        if self._portfolio.equity_curve:
            raise InvalidStateError(
                "Portfolio equity curve must be empty"
            )

        if self._portfolio.balance != self._portfolio.initial_balance:
            raise InvalidStateError(
                "Portfolio balance is not in its initial state"
            )

        if self._portfolio.equity != self._portfolio.initial_balance:
            raise InvalidStateError(
                "Portfolio equity is not in its initial state"
            )

        if self._portfolio.used_margin != 0:
            raise InvalidStateError(
                "Portfolio used margin must be zero"
            )

        if self._portfolio.unrealized_pnl != 0:
            raise InvalidStateError(
                "Portfolio unrealized PnL must be zero"
            )

        # Ensure the configured margin mode matches the Portfolio.
        has_cross_services = (
            self._portfolio.account_margin_engine is not None
        )

        if self._config.margin_mode is MarginMode.CROSS:
            if not has_cross_services:
                raise InvalidStateError(
                    "Cross Margin mode requires Cross Margin "
                    "Portfolio services"
                )

            pool_balance = self._portfolio.collateral_pool.balance

            snapshot = (
                self._portfolio.account_margin_engine.calculate_snapshot(
                    pool_balance=pool_balance,
                    position=None,
                    market_price=None,
                )
            )

            if pool_balance != self._config.initial_cross_margin_allocation:
                raise InvalidStateError(
                    "Cross Margin account balance is not in its "
                    "initial state"
                )

            if snapshot.equity != pool_balance:
                raise InvalidStateError(
                    "Cross Margin account equity is not in its "
                    "initial state"
                )

            if snapshot.free_margin != pool_balance:
                raise InvalidStateError(
                    "Cross Margin account free margin is not in its "
                    "initial state"
                )

            if (
                snapshot.unrealized_pnl != 0
                or snapshot.used_margin != 0
                or snapshot.maintenance_margin != 0
                or snapshot.liquidation_fee_reserve != 0
                or snapshot.liquidation_price is not None
                or snapshot.market_price is not None
            ):
                raise InvalidStateError(
                    "Cross Margin account metrics are not in their "
                    "initial state"
                )

        elif has_cross_services:
            raise InvalidStateError(
                "Isolated Margin mode cannot use Cross Margin "
                "Portfolio services"
            )

        if self._config.margin_mode is MarginMode.ISOLATED:
            if (
                self._portfolio.free_margin
                != self._portfolio.initial_balance
            ):
                raise InvalidStateError(
                    "Portfolio free margin is not in its initial state"
                )

    def _iter_validated_bars(self, bars: Iterable[Bar]):
        """Yield bars while validating their chronological sequence."""

        if isinstance(bars, (str, bytes)) or not isinstance(bars, Iterable):
            raise TypeError("bars must be an iterable of Bar instances")

        previous_timestamp = None
        has_bar = False

        for bar in bars:

            if not isinstance(bar, Bar):
                raise TypeError("All items in bars must be Bar instances")

            if previous_timestamp is not None:

                elapsed = bar.timestamp - previous_timestamp

                if elapsed <= timedelta(0):
                    raise DataSequenceError(
                        "Bar timestamps must be strictly increasing"
                    )

                if elapsed != self._config.bar_duration:
                    raise DataSequenceError(
                        "Bar timestamps must be consecutive without gaps "
                        "according to the configured bar_duration"
                    )

            previous_timestamp = bar.timestamp
            has_bar = True

            yield bar

        if not has_bar:
            raise ValueError("bars cannot be empty")

    def _execute_open_order(
        self,
        pending_order: PendingOrder,
        market_price: float,
        timestamp,
    ):
        """Execute a pending entry order at the current market price."""

        if not isinstance(pending_order, PendingOrder):
            raise TypeError("pending_order must be a PendingOrder")

        if pending_order.action != OrderAction.OPEN:
            raise ValueError("pending_order action must be OPEN")

        signal = pending_order.signal

        if signal.signal_type != SignalType.ENTRY:
            raise ValueError("OPEN order must contain an ENTRY signal")

        if self._portfolio.position is not None:
            raise InvalidStateError(
                "Cannot open a position while another position is open"
            )

        if timestamp != pending_order.created_at:
            raise InvalidStateError(
                "Order execution timestamp must match created_at"
            )

        # Determine the execution side.
        if signal.side == PositionSide.LONG:
            order_side = OrderSide.BUY
            leverage = self._config.long_leverage
        else:
            order_side = OrderSide.SELL
            leverage = self._config.short_leverage

        # Estimate entry price after slippage.
        estimated_entry_price = (
            self._execution_simulator.estimate_price(
                side=order_side,
                market_price=market_price,
            )
        )

        # Calculate Stop Loss if it was not provided by the strategy.
        if signal.stop_loss is None:
            stop_loss = self._stop_loss_provider.calculate(
                side=signal.side,
                reference_entry_price=estimated_entry_price,
                indicators=self._indicator_engine.get_all(),
            )
        else:
            stop_loss = signal.stop_loss

        # Create an updated signal containing the actual Stop Loss.
        execution_signal = replace(
            signal,
            stop_loss=stop_loss,
        )

        # Calculate position quantity based on risk.
        if self._config.margin_mode is MarginMode.CROSS:
            cross_snapshot = (
                self._portfolio.account_margin_engine.calculate_snapshot(
                    pool_balance=self._portfolio.collateral_pool.balance,
                    position=None,
                    market_price=None,
                )
            )
            equity = cross_snapshot.equity
            available_margin = cross_snapshot.free_margin
        else:
            equity = self._portfolio.equity
            available_margin = equity

        risk_based_quantity = self._position_sizer.calculate_quantity(
            equity=equity,
            risk_percentage=self._config.risk_percentage,
            entry_price=estimated_entry_price,
            stop_loss=stop_loss,
            commission_rate=self._config.commission_rate,
        )

        self._validate_quantity(risk_based_quantity)

        # Calculate the maximum quantity allowed by available margin.
        margin_per_unit = estimated_entry_price / leverage
        commission_per_unit = (
            estimated_entry_price * self._config.commission_rate
        )

        cost_per_unit = margin_per_unit + commission_per_unit

        margin_safety_factor = 0.99

        max_margin_quantity = (
            available_margin * margin_safety_factor
        ) / cost_per_unit

        # Respect both risk and margin constraints.
        quantity = min(
            risk_based_quantity,
            max_margin_quantity,
        )

        self._validate_quantity(quantity)

        # Create and execute the market order.
        order = OrderFactory.create(
            side=order_side,
            quantity=quantity,
        )

        execution_result = self._execution_simulator.execute(
            order=order,
            market_price=market_price,
        )

        # Handle rejected execution.
        if execution_result.status == OrderStatus.REJECTED:
            self._rejected_orders.append(execution_result)
            return execution_result

        # Open the position only after successful execution.
        self._portfolio.open_position(
            signal=execution_signal,
            execution_result=execution_result,
            leverage=leverage,
            entry_timestamp=timestamp,
            entry_signal_timestamp=signal.timestamp,
        )

        self._position_highest_price = execution_result.executed_price
        self._position_lowest_price = execution_result.executed_price

        return execution_result

    def _execute_close_order(
        self,
        pending_order: PendingOrder,
        market_price: float,
        timestamp: datetime,
        context: TradeCloseContext,
    ) -> Trade | None:
        """Execute a pending exit order at the current market price."""

        if not isinstance(pending_order, PendingOrder):
            raise TypeError("pending_order must be a PendingOrder")

        if pending_order.action != OrderAction.CLOSE:
            raise ValueError("pending_order action must be CLOSE")

        signal = pending_order.signal

        if signal.signal_type != SignalType.EXIT:
            raise ValueError("CLOSE order must contain an EXIT signal")

        if timestamp != pending_order.created_at:
            raise InvalidStateError(
                "Order execution timestamp must match created_at"
            )

        if not isinstance(context, TradeCloseContext):
            raise TypeError("context must be a TradeCloseContext")

        position = self._portfolio.position

        if position is None:
            raise InvalidStateError(
                "Cannot close a position when no position is open"
            )

        if signal.side != position.side:
            raise InvalidStateError(
                "Exit signal side does not match the open position"
            )

        # Determine the opposite order side.
        if position.side == PositionSide.LONG:
            order_side = OrderSide.SELL
        else:
            order_side = OrderSide.BUY

        order = OrderFactory.create(
            side=order_side,
            quantity=position.quantity,
        )

        execution_result = self._execution_simulator.execute(
            order=order,
            market_price=market_price,
        )

        # Handle rejected execution.
        if execution_result.status == OrderStatus.REJECTED:
            self._rejected_orders.append(execution_result)
            return None

        # Close the position only after successful execution.
        trade = self._portfolio.close_position(
            execution_result=execution_result,
            exit_timestamp=timestamp,
            context=context,
        )

        # Reset price trackers after a successful close.
        self._position_highest_price = None
        self._position_lowest_price = None

        return trade

    def _check_stop_conditions(
        self,
        bar: Bar,
    ) -> tuple[float, ExitReason, bool] | None:
        """Determine the exit price, reason, and whether it is a gap exit."""

        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar instance")

        position = self._portfolio.position

        if position is None:
            return None

        stop_loss = position.stop_loss
        take_profit = position.take_profit

        if position.side == PositionSide.LONG:
            stop_gap = bar.open <= stop_loss
            take_gap = (
                take_profit is not None
                and bar.open >= take_profit
            )

            stop_hit = stop_gap or bar.low <= stop_loss
            take_hit = (
                take_gap
                or (
                    take_profit is not None
                    and bar.high >= take_profit
                )
            )

        else:
            stop_gap = bar.open >= stop_loss
            take_gap = (
                take_profit is not None
                and bar.open <= take_profit
            )

            stop_hit = stop_gap or bar.high >= stop_loss
            take_hit = (
                take_gap
                or (
                    take_profit is not None
                    and bar.low <= take_profit
                )
            )

        # Stop Loss always has priority.
        if stop_hit:
            exit_price = bar.open if stop_gap else stop_loss
            return exit_price, ExitReason.STOP_LOSS, stop_gap

        if take_hit:
            exit_price = bar.open if take_gap else take_profit
            return exit_price, ExitReason.TAKE_PROFIT, take_gap

        return None

    def _process_pending_order(
        self,
        pending_order: PendingOrder | None,
        bar: Bar,
    ) -> None:
        """Process a pending order at the opening of the current bar."""

        if pending_order is None:
            return

        if not isinstance(pending_order, PendingOrder):
            raise TypeError(
                "pending_order must be a PendingOrder or None"
            )

        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar instance")

        if pending_order.action == OrderAction.OPEN:
            if self._is_reversal(pending_order.signal):
                self._process_reversal(
                    pending_order=pending_order,
                    bar=bar,
                )
            elif self._portfolio.position is None:
                self._execute_open_order(
                    pending_order=pending_order,
                    market_price=bar.open,
                    timestamp=bar.timestamp,
                )

            return

        elif pending_order.action == OrderAction.CLOSE:

            position = self._portfolio.position

            if position is None:
                return

            if pending_order.signal.side != position.side:
                return

            self._update_position_extremes(
                bar,
                include_bar_range=False,
            )

            mae, mfe = self._calculate_mae_mfe()

            context = TradeCloseContext(
                exit_reason=ExitReason.STRATEGY_SIGNAL,
                exit_signal_timestamp=pending_order.signal.timestamp,
                mae=mae,
                mfe=mfe,
            )

            self._execute_close_order(
                pending_order=pending_order,
                market_price=bar.open,
                timestamp=bar.timestamp,
                context=context,
            )

            return

        else:
            raise ValueError("Unsupported pending order action")

    def _process_stop_conditions(self, bar: Bar) -> None:
        """Check and execute Stop Loss or Take Profit exits."""

        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar instance")

        position = self._portfolio.position

        if position is None:
            return

        result = self._check_stop_conditions(bar)

        if result is None:
            return

        exit_price, exit_reason, is_gap_exit = result

        # Always include the opening price.
        # Include High/Low only for intrabar exits.
        self._update_position_extremes(
            bar,
            include_bar_range=not is_gap_exit,
        )

        mae, mfe = self._calculate_mae_mfe()

        exit_timestamp = (
            bar.timestamp + self._config.bar_duration
        )

        signal = Signal(
            signal_type=SignalType.EXIT,
            side=position.side,
            timestamp=exit_timestamp,
            price=exit_price,
        )

        pending_order = PendingOrder(
            signal=signal,
            created_at=exit_timestamp,
            action=OrderAction.CLOSE,
        )

        context = TradeCloseContext(
            exit_reason=exit_reason,
            exit_signal_timestamp=None,
            mae=mae,
            mfe=mfe,
        )

        self._execute_close_order(
            pending_order=pending_order,
            market_price=exit_price,
            timestamp=exit_timestamp,
            context=context,
        )

    def _update_indicators(self, bar: Bar) -> dict:
        """Update indicators using the completed bar."""

        return self._indicator_engine.update(
            bar=bar,
            group_id=self._config.group_id,
        )

    def _update_position_extremes(
        self,
        bar: Bar,
        include_bar_range: bool = True,
    ) -> None:
        """Track price extremes while a position is open."""

        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar instance")

        if not isinstance(include_bar_range, bool):
            raise TypeError("include_bar_range must be a bool")

        position = self._portfolio.position

        if position is None:
            self._position_highest_price = None
            self._position_lowest_price = None
            return

        if self._position_highest_price is None:
            self._position_highest_price = position.entry_price
            self._position_lowest_price = position.entry_price

        # Always include the opening price.
        self._position_highest_price = max(
            self._position_highest_price,
            bar.open,
        )

        self._position_lowest_price = min(
            self._position_lowest_price,
            bar.open,
        )

        # Include High and Low only when the position
        # remains exposed during the bar.
        if include_bar_range:
            self._position_highest_price = max(
                self._position_highest_price,
                bar.high,
            )

            self._position_lowest_price = min(
                self._position_lowest_price,
                bar.low,
            )

    def _calculate_mae_mfe(self) -> tuple[float, float]:
        """Calculate MAE and MFE in quote currency."""

        position = self._portfolio.position

        if position is None:
            raise InvalidStateError(
                "Cannot calculate MAE/MFE without an open position"
            )

        if (
            self._position_highest_price is None
            or self._position_lowest_price is None
        ):
            raise InvalidStateError(
                "Position price extremes have not been initialized"
            )

        entry_price = position.entry_price
        quantity = position.quantity

        if position.side == PositionSide.LONG:
            mfe = max(
                0.0,
                (self._position_highest_price - entry_price) * quantity,
            )

            mae = max(
                0.0,
                (entry_price - self._position_lowest_price) * quantity,
            )

        else:
            mfe = max(
                0.0,
                (entry_price - self._position_lowest_price) * quantity,
            )

            mae = max(
                0.0,
                (self._position_highest_price - entry_price) * quantity,
            )

        return mae, mfe

    def _generate_signal(
        self,
        bar: Bar,
        indicators: dict,
    ) -> Signal | None:
        """Generate a trading signal from the completed bar."""

        signal = self._strategy.on_bar(
            bar=bar,
            indicators=indicators,
        )

        if signal is not None and not isinstance(signal, Signal):
            raise TypeError(
                "Strategy must return Signal or None"
            )

        return signal

    def _create_pending_order(
        self,
        signal: Signal | None,
        bar: Bar,
    ) -> PendingOrder | None:
        """Create a pending order from a signal."""

        if signal is None:
            return None

        if not isinstance(signal, Signal):
            raise TypeError("signal must be a Signal or None")

        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar")

        if signal.timestamp != bar.timestamp:
            raise ValueError(
                "Signal timestamp must match the source bar timestamp"
            )

        if signal.signal_type == SignalType.ENTRY:
            action = OrderAction.OPEN
        elif signal.signal_type == SignalType.EXIT:
            action = OrderAction.CLOSE
        else:
            raise ValueError("Unsupported signal type")

        return PendingOrder(
            signal=signal,
            created_at=bar.timestamp + self._config.bar_duration,
            action=action,
        )

    def _record_equity(self, bar: Bar) -> EquityPoint:
        """Record portfolio equity at the end of the bar."""

        return self._portfolio.record_equity(
            timestamp=bar.timestamp + self._config.bar_duration,
            current_price=bar.close,
        )

    def _is_reversal(self, signal: Signal) -> bool:
        """Check whether an entry signal reverses the current position."""

        position = self._portfolio.position

        if position is None:
            return False

        if signal.signal_type != SignalType.ENTRY:
            return False

        return signal.side != position.side

    def _process_reversal(
        self,
        pending_order: PendingOrder,
        bar: Bar,
    ) -> None:
        """Close the current position and open the opposite position."""

        if not self._is_reversal(pending_order.signal):
            raise ValueError("Pending order is not a reversal")

        position = self._portfolio.position

        close_signal = Signal(
            signal_type=SignalType.EXIT,
            side=position.side,
            timestamp=bar.timestamp,
            price=bar.open,
        )

        close_order = PendingOrder(
            signal=close_signal,
            created_at=bar.timestamp,
            action=OrderAction.CLOSE,
        )

        self._update_position_extremes(
            bar,
            include_bar_range=False,
        )

        mae, mfe = self._calculate_mae_mfe()

        context = TradeCloseContext(
            exit_reason=ExitReason.REVERSAL,
            exit_signal_timestamp=pending_order.signal.timestamp,
            mae=mae,
            mfe=mfe,
        )

        closed_trade = self._execute_close_order(
            pending_order=close_order,
            market_price=bar.open,
            timestamp=bar.timestamp,
            context=context,
        )

        # Do not open the opposite position if closing was rejected.
        if closed_trade is None:
            return

        self._execute_open_order(
            pending_order=pending_order,
            market_price=bar.open,
            timestamp=bar.timestamp,
        )

    def _process_liquidation(self, bar: Bar) -> LiquidationStatus:
        """Check and execute position liquidation."""

        if not isinstance(bar, Bar):
            raise TypeError("bar must be a Bar instance")

        position = self._portfolio.position

        if position is None:
            return LiquidationStatus.NOT_TRIGGERED

        if self._config.margin_mode is MarginMode.CROSS:
            cross_snapshot = (
                self._portfolio.account_margin_engine.calculate_snapshot(
                    pool_balance=self._portfolio.collateral_pool.balance,
                    position=position,
                    market_price=bar.open,
                )
            )

            liquidation_price = cross_snapshot.liquidation_price

        else:
            liquidation_price = position.calculate_liquidation_price(
                maintenance_margin_rate=(
                    self._config.maintenance_margin_rate
                ),
                liquidation_fee_rate=(
                    self._config.liquidation_fee_rate
                ),
            )

        # No liquidation is possible at this leverage.
        if liquidation_price is None:
            return LiquidationStatus.NOT_TRIGGERED

        # Determine whether liquidation has been triggered.
        if position.side == PositionSide.LONG:
            is_gap_exit = bar.open <= liquidation_price
            is_liquidated = is_gap_exit or bar.low <= liquidation_price

            order_side = OrderSide.SELL

        else:
            is_gap_exit = bar.open >= liquidation_price
            is_liquidated = is_gap_exit or bar.high >= liquidation_price

            order_side = OrderSide.BUY

        if not is_liquidated:
            return LiquidationStatus.NOT_TRIGGERED

        # A gap exit executes at the opening price.
        # An intrabar exit executes at the liquidation price.
        execution_price = (
            bar.open if is_gap_exit else liquidation_price
        )

        # Update MAE/MFE using only the price range
        # during which the position was exposed.
        self._update_position_extremes(
            bar,
            include_bar_range=not is_gap_exit,
        )

        mae, mfe = self._calculate_mae_mfe()

        # Create the opposite market order.
        order = OrderFactory.create(
            side=order_side,
            quantity=position.quantity,
        )

        execution_result = self._execution_simulator.execute(
            order=order,
            market_price=execution_price,
        )

        # Keep the position open if execution is rejected.
        if execution_result.status == OrderStatus.REJECTED:
            self._rejected_orders.append(execution_result)
            return LiquidationStatus.REJECTED

        exit_timestamp = (
            bar.timestamp + self._config.bar_duration
        )

        context = TradeCloseContext(
            exit_reason=ExitReason.LIQUIDATION,
            exit_signal_timestamp=None,
            mae=mae,
            mfe=mfe,
        )

        self._portfolio.liquidate_position(
            execution_result=execution_result,
            exit_timestamp=exit_timestamp,
            liquidation_fee_rate=(
                self._config.liquidation_fee_rate
            ),
            context=context,
        )

        # Reset price trackers after successful liquidation.
        self._position_highest_price = None
        self._position_lowest_price = None

        return LiquidationStatus.EXECUTED

    @staticmethod
    def _validate_quantity(quantity: float) -> None:
        """Validate a calculated position quantity."""

        if isinstance(quantity, bool) or not isinstance(quantity, Real):
            raise TypeError("Position quantity must be numeric")

        try:
            finite = isfinite(quantity)
        except OverflowError:
            finite = False

        if not finite or quantity <= 0:
            raise ValueError(
                "Position quantity must be finite and positive"
            )

