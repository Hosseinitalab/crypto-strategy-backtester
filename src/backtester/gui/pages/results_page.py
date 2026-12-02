
from datetime import timezone, timedelta
from backtester.application.models import BacktestRunResult
from backtester.application.strategy_config import (
    MovingAverageCrossoverConfig,
    RSIThresholdCrossoverConfig,
)
from backtester.application.stop_loss_config import (
    FixedPercentageStopLossConfig,
    ATRStopLossConfig,
)

import pyqtgraph as pg
import numpy as np

from pyqtgraph import DateAxisItem

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QLabel,
    QVBoxLayout,
    QHBoxLayout,
    QWidget,
    QScrollArea,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QHeaderView,
    QDialog,
    QDialogButtonBox,
    QComboBox,
    QSlider,
    QStackedWidget,
    QSizePolicy
)


class SortableTableWidgetItem(QTableWidgetItem):

    def __lt__(self, other) -> bool:
        self_value = self.data(Qt.ItemDataRole.UserRole)
        other_value = other.data(Qt.ItemDataRole.UserRole)

        if self_value is not None and other_value is not None:
            return self_value < other_value

        return super().__lt__(other)


class TradeDetailsDialog(QDialog):

    def __init__(self, trade, parent=None) -> None:
        super().__init__(parent)

        self.setWindowTitle("Trade Details")
        self.setMinimumWidth(550)

        self._setup_ui(trade)

    def _setup_ui(self, trade) -> None:

        main_layout = QVBoxLayout(self)

        # Identification
        identification_group = QGroupBox("Identification")
        identification_layout = QFormLayout(
            identification_group
        )

        identification_layout.addRow(
            "Trade ID:",
            QLabel(str(trade.trade_id)),
        )

        identification_layout.addRow(
            "Side:",
            QLabel(trade.side.name),
        )

        identification_layout.addRow(
            "Exit Reason:",
            QLabel(trade.exit_reason.name),
        )

        identification_layout.addRow(
            "Duration:",
            QLabel(self._format_duration(trade.duration)),
        )

        main_layout.addWidget(identification_group)

        # Execution
        execution_group = QGroupBox("Execution")
        execution_layout = QFormLayout(execution_group)

        execution_fields = [
            (
                "Entry Time:",
                self._format_datetime(trade.entry_timestamp),
            ),
            (
                "Exit Time:",
                self._format_datetime(trade.exit_timestamp),
            ),
            (
                "Entry Signal Time:",
                self._format_datetime(
                    trade.entry_signal_timestamp
                ),
            ),
            (
                "Exit Signal Time:",
                self._format_datetime(
                    trade.exit_signal_timestamp
                ),
            ),
            (
                "Entry Requested Price:",
                f"{trade.entry_requested_price:,.6f}",
            ),
            (
                "Entry Executed Price:",
                f"{trade.entry_price:,.6f}",
            ),
            (
                "Exit Requested Price:",
                f"{trade.exit_requested_price:,.6f}",
            ),
            (
                "Exit Executed Price:",
                f"{trade.exit_price:,.6f}",
            ),
            (
                "Quantity:",
                f"{trade.quantity:,.6f}",
            ),
            (
                "Entry Slippage:",
                f"{trade.entry_slippage:,.6f}",
            ),
            (
                "Exit Slippage:",
                f"{trade.exit_slippage:,.6f}",
            ),
        ]

        for label, value in execution_fields:
            execution_layout.addRow(label, QLabel(value))

        main_layout.addWidget(execution_group)

        # Financial
        financial_group = QGroupBox("Financial")
        financial_layout = QFormLayout(financial_group)

        financial_fields = [
            ("Gross PnL:", f"{trade.gross_pnl:,.4f}"),
            (
                "Entry Commission:",
                f"{trade.entry_commission:,.4f}",
            ),
            (
                "Exit Commission:",
                f"{trade.exit_commission:,.4f}",
            ),
            ("Margin:", f"{trade.margin:,.4f}"),
            ("Leverage:", f"{trade.leverage:.2f}x"),
        ]

        for label, value in financial_fields:
            financial_layout.addRow(label, QLabel(value))

        net_pnl_label = QLabel(f"{trade.net_pnl:,.4f}")
        net_pnl_label.setStyleSheet(
            "font-weight: bold; font-size: 14px;"
        )

        if trade.net_pnl > 0:
            net_pnl_label.setStyleSheet(
                "color: #A6E3A1; font-weight: bold; font-size: 14px;"
            )
        elif trade.net_pnl < 0:
            net_pnl_label.setStyleSheet(
                "color: #F38BA8; font-weight: bold; font-size: 14px;"
            )

        financial_layout.insertRow(
            1,
            "Net PnL:",
            net_pnl_label,
        )

        main_layout.addWidget(financial_group)

        # Risk Management
        risk_group = QGroupBox("Risk Management")
        risk_layout = QFormLayout(risk_group)

        risk_fields = [
            (
                "Initial Stop Loss:",
                f"{trade.initial_stop_loss:,.6f}",
            ),
            (
                "Initial Take Profit:",
                f"{trade.initial_take_profit:,.6f}"
                if trade.initial_take_profit is not None
                else "Not Set",
            ),
            ("MAE:", f"{trade.mae:,.6f}"),
            ("MFE:", f"{trade.mfe:,.6f}"),
        ]

        for label, value in risk_fields:
            risk_layout.addRow(label, QLabel(value))

        main_layout.addWidget(risk_group)

        # Close Button
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Close
        )
        buttons.rejected.connect(self.reject)

        main_layout.addWidget(buttons)

    @staticmethod
    def _format_datetime(value) -> str:
        if value is None:
            return "N/A"

        return value.astimezone(timezone.utc).strftime(
            "%Y-%m-%d %H:%M:%S UTC"
        )

    @staticmethod
    def _format_duration(duration) -> str:
        if duration is None:
            return "N/A"

        total_seconds = int(duration.total_seconds())

        days, remainder = divmod(total_seconds, 86400)
        hours, remainder = divmod(remainder, 3600)
        minutes, seconds = divmod(remainder, 60)

        parts = []

        if days:
            parts.append(f"{days}d")

        if hours:
            parts.append(f"{hours}h")

        if minutes:
            parts.append(f"{minutes}m")

        if seconds or not parts:
            parts.append(f"{seconds}s")

        return " ".join(parts)


class DynamicStackedWidget(QStackedWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )

        self.currentChanged.connect(self.updateGeometry)

    def sizeHint(self):
        current_widget = self.currentWidget()

        if current_widget is None:
            return super().sizeHint()

        return current_widget.sizeHint()

    def minimumSizeHint(self):
        current_widget = self.currentWidget()

        if current_widget is None:
            return super().minimumSizeHint()

        return current_widget.minimumSizeHint()
    

class ResultsPage(QWidget):

    def __init__(self) -> None:
        super().__init__()

        self.setObjectName("pageContainer")
        self._setup_ui()

    def _setup_ui(self) -> None:

        main_layout = QVBoxLayout(self)

        self.tabs = QTabWidget()

        # Overview Tab
        overview_widget = QWidget()
        overview_widget.setObjectName("pageContent")
        overview_layout = QVBoxLayout(overview_widget)

        overview_scroll = QScrollArea()
        overview_scroll.setWidgetResizable(True)
        overview_scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        overview_content = QWidget()
        overview_content.setObjectName("pageContent")
        self.overview_layout = QVBoxLayout(overview_content)

        overview_scroll.setWidget(overview_content)
        overview_layout.addWidget(overview_scroll)

        # Charts Tab
        charts_scroll = QScrollArea()
        charts_scroll.setWidgetResizable(True)
        charts_scroll.setFrameShape(QScrollArea.Shape.NoFrame)

        charts_widget = QWidget()
        charts_widget.setObjectName("pageContent")
        charts_layout = QVBoxLayout(charts_widget)

        charts_layout.setContentsMargins(10, 10, 10, 10)
        charts_layout.setSpacing(20)

        charts_scroll.setWidget(charts_widget)

        # Add tabs
        self.tabs.addTab(overview_widget, "Overview")
        self.tabs.addTab(charts_scroll, "Charts")
        self.tabs.addTab(self._create_trade_history_tab(), "Trade History")

        main_layout.addWidget(self.tabs)

        title = QLabel("Backtest Results")
        title.setObjectName("pageTitle")

        self.overview_layout.addWidget(title)

        # Backtest Summary
        summary_group = QGroupBox("Backtest Summary")
        summary_layout = QFormLayout(summary_group)
        summary_group.setObjectName("resultsGroupBox")

        self.strategy_label = QLabel("-")
        self.symbol_label = QLabel("-")
        self.timeframe_label = QLabel("-")
        self.start_time_label = QLabel("-")
        self.end_time_label = QLabel("-")

        summary_layout.addRow("Strategy:", self.strategy_label)
        summary_layout.addRow("Symbol:", self.symbol_label)
        summary_layout.addRow("Timeframe:", self.timeframe_label)
        summary_layout.addRow("Start Time:", self.start_time_label)
        summary_layout.addRow("End Time:", self.end_time_label)

        self.overview_layout.addWidget(summary_group)

        # Market Data Information
        market_group = QGroupBox("Market Data Information")
        market_layout = QFormLayout(market_group)
        market_group.setObjectName("resultsGroupBox")

        self.exchange_label = QLabel("-")
        self.total_bars_label = QLabel("-")

        market_layout.addRow("Exchange:", self.exchange_label)
        market_layout.addRow("Total Bars:", self.total_bars_label)

        self.overview_layout.addWidget(market_group)

        # Strategy Configuration
        strategy_group = QGroupBox("Strategy Configuration")
        strategy_group.setObjectName("resultsGroupBox")

        strategy_group_layout = QVBoxLayout(strategy_group)
        self.strategy_config_stack = DynamicStackedWidget()

        # Moving Average Configuration
        ma_widget = QWidget()
        ma_layout = QFormLayout(ma_widget)

        self.ma_price_source_label = QLabel("-")
        self.fast_period_label = QLabel("-")
        self.slow_period_label = QLabel("-")

        ma_layout.addRow("Price Source:", self.ma_price_source_label)
        ma_layout.addRow("Fast Period:", self.fast_period_label)
        ma_layout.addRow("Slow Period:", self.slow_period_label)

        self.strategy_config_stack.addWidget(ma_widget)

        # RSI Configuration
        rsi_widget = QWidget()
        rsi_layout = QFormLayout(rsi_widget)

        self.rsi_price_source_label = QLabel("-")
        self.rsi_period_label = QLabel("-")
        self.oversold_level_label = QLabel("-")
        self.overbought_level_label = QLabel("-")

        rsi_layout.addRow("Price Source:", self.rsi_price_source_label)
        rsi_layout.addRow("RSI Period:", self.rsi_period_label)
        rsi_layout.addRow("Oversold Level:", self.oversold_level_label)
        rsi_layout.addRow("Overbought Level:", self.overbought_level_label)

        self.strategy_config_stack.addWidget(rsi_widget)

        strategy_group_layout.addWidget(self.strategy_config_stack)

        self.overview_layout.addWidget(strategy_group)

        # Stop Loss Configuration
        stop_loss_group = QGroupBox("Stop Loss Configuration")
        stop_loss_group.setObjectName("resultsGroupBox")

        stop_loss_group_layout = QVBoxLayout(stop_loss_group)
        self.stop_loss_config_stack = DynamicStackedWidget()

        # Fixed Percentage Configuration
        fixed_widget = QWidget()
        fixed_layout = QFormLayout(fixed_widget)

        self.stop_loss_percentage_label = QLabel("-")

        fixed_layout.addRow(
            "Stop Loss Percentage:",
            self.stop_loss_percentage_label,
        )

        self.stop_loss_config_stack.addWidget(fixed_widget)

        # ATR Configuration
        atr_widget = QWidget()
        atr_layout = QFormLayout(atr_widget)

        self.atr_period_label = QLabel("-")
        self.atr_multiplier_label = QLabel("-")

        atr_layout.addRow("ATR Period:", self.atr_period_label)
        atr_layout.addRow("ATR Multiplier:", self.atr_multiplier_label)

        self.stop_loss_config_stack.addWidget(atr_widget)

        stop_loss_group_layout.addWidget(self.stop_loss_config_stack)

        self.overview_layout.addWidget(stop_loss_group)


        # Risk & Execution Configuration
        config_group = QGroupBox("Risk & Execution Configuration")
        config_layout = QFormLayout(config_group)
        config_group.setObjectName("resultsGroupBox")

        self.initial_balance_label = QLabel("-")
        self.risk_percentage_label = QLabel("-")
        self.long_leverage_label = QLabel("-")
        self.short_leverage_label = QLabel("-")
        self.commission_label = QLabel("-")
        self.slippage_label = QLabel("-")

        config_layout.addRow("Initial Balance:", self.initial_balance_label)
        config_layout.addRow("Risk Percentage:", self.risk_percentage_label)
        config_layout.addRow("Long Leverage:", self.long_leverage_label)
        config_layout.addRow("Short Leverage:", self.short_leverage_label)
        config_layout.addRow("Commission:", self.commission_label)
        config_layout.addRow("Slippage:", self.slippage_label)

        self.overview_layout.addWidget(config_group)


        # Financial Performance
        financial_group = QGroupBox("Financial Performance")
        financial_group.setObjectName("resultsGroupBox")
        financial_layout = QFormLayout(financial_group)

        self.final_balance_label = QLabel("-")
        self.final_equity_label = QLabel("-")
        self.net_profit_label = QLabel("-")
        self.total_return_label = QLabel("-")
        self.gross_profit_label = QLabel("-")
        self.gross_loss_label = QLabel("-")
        self.profit_factor_label = QLabel("-")
        self.closed_trade_net_profit_label = QLabel("-")

        financial_layout.addRow("Final Balance:", self.final_balance_label)
        financial_layout.addRow("Final Equity:", self.final_equity_label)
        financial_layout.addRow("Net Profit:", self.net_profit_label)
        financial_layout.addRow("Total Return:", self.total_return_label)
        financial_layout.addRow("Gross Profit:", self.gross_profit_label)
        financial_layout.addRow("Gross Loss:", self.gross_loss_label)
        financial_layout.addRow("Profit Factor:", self.profit_factor_label)
        financial_layout.addRow("Closed Trade Net Profit:", self.closed_trade_net_profit_label)

        self.overview_layout.addWidget(financial_group)

        # Risk Metrics
        risk_group = QGroupBox("Risk Metrics")
        risk_group.setObjectName("resultsGroupBox")
        risk_layout = QFormLayout(risk_group)

        self.max_drawdown_label = QLabel("-")
        self.max_drawdown_amount_label = QLabel("-")
        self.max_drawdown_duration_label = QLabel("-")
        self.sharpe_ratio_label = QLabel("-")
        self.sortino_ratio_label = QLabel("-")

        risk_layout.addRow("Maximum Drawdown:", self.max_drawdown_label)
        risk_layout.addRow("Maximum Drawdown Amount:", self.max_drawdown_amount_label)
        risk_layout.addRow("Maximum Drawdown Duration:", self.max_drawdown_duration_label)
        risk_layout.addRow("Sharpe Ratio:", self.sharpe_ratio_label)
        risk_layout.addRow("Sortino Ratio:", self.sortino_ratio_label)

        self.overview_layout.addWidget(risk_group)

        # Trade Statistics
        trade_group = QGroupBox("Trade Statistics")
        trade_group.setObjectName("resultsGroupBox")
        trade_layout = QFormLayout(trade_group)

        self.total_trades_label = QLabel("-")
        self.winning_trades_label = QLabel("-")
        self.losing_trades_label = QLabel("-")
        self.breakeven_trades_label = QLabel("-")
        self.win_rate_label = QLabel("-")
        self.average_win_label = QLabel("-")
        self.average_loss_label = QLabel("-")
        self.largest_win_label = QLabel("-")
        self.largest_loss_label = QLabel("-")
        self.expectancy_label = QLabel("-")
        self.average_trade_duration_label = QLabel("-")
        self.max_consecutive_wins_label = QLabel("-")
        self.max_consecutive_losses_label = QLabel("-")

        trade_layout.addRow("Total Trades:", self.total_trades_label)
        trade_layout.addRow("Winning Trades:", self.winning_trades_label)
        trade_layout.addRow("Losing Trades:", self.losing_trades_label)
        trade_layout.addRow("Breakeven Trades:", self.breakeven_trades_label)
        trade_layout.addRow("Win Rate:", self.win_rate_label)
        trade_layout.addRow("Average Win:", self.average_win_label)
        trade_layout.addRow("Average Loss:", self.average_loss_label)
        trade_layout.addRow("Largest Win:", self.largest_win_label)
        trade_layout.addRow("Largest Loss:", self.largest_loss_label)
        trade_layout.addRow("Expectancy:", self.expectancy_label)
        trade_layout.addRow("Average Trade Duration:", self.average_trade_duration_label)
        trade_layout.addRow("Max Consecutive Wins:", self.max_consecutive_wins_label)
        trade_layout.addRow("Max Consecutive Losses:", self.max_consecutive_losses_label)

        self.overview_layout.addWidget(trade_group)
        self.overview_layout.addStretch()

        # Equity Curve
        self.equity_group = QGroupBox("Equity Curve")
        self.equity_group.setObjectName("resultsGroupBox")

        equity_layout = QVBoxLayout(self.equity_group)
        equity_layout.setContentsMargins(10, 15, 10, 15)

        # Legend Layout
        self.equity_legend_layout = QHBoxLayout()
        self.equity_legend_layout.setContentsMargins(0, 0, 0, 0)
        self.equity_legend_layout.setSpacing(15)

        self.equity_legend_layout.addStretch()

        equity_layout.addLayout(self.equity_legend_layout)

        self.equity_legend_layout.addWidget(
            self._create_legend_item(
                color="#89B4FA",
                label="Equity Curve",
            )
        )

        self.equity_legend_layout.addWidget(
            self._create_legend_item(
                color="#A6ADC8",
                label="Initial Capital",
                dashed=True,
            )
        )

        self.equity_plot = pg.PlotWidget(
            axisItems={
                "bottom": DateAxisItem(orientation="bottom")
            }
        )
        self.equity_plot.setMinimumHeight(250)
        self.equity_plot.setBackground("#1E1E2E")
        self.equity_plot.showGrid(x=True, y=True, alpha=0.25)
        self.equity_plot.setLabel("left", "Equity (USDT)")
        self.equity_plot.setLabel("bottom", "Time")
        self._apply_dark_plot_theme(self.equity_plot)

        equity_layout.addWidget(self.equity_plot)
        charts_layout.addWidget(self.equity_group, stretch=1)

        # Drawdown Curve
        self.drawdown_group = QGroupBox("Drawdown")
        self.drawdown_group.setObjectName("resultsGroupBox")

        drawdown_layout = QVBoxLayout(self.drawdown_group)
        drawdown_layout.setContentsMargins(10, 15, 10, 15)

        self.drawdown_plot = pg.PlotWidget(
            axisItems={
                "bottom": DateAxisItem(orientation="bottom")
            }
        )
        self.drawdown_plot.setMinimumHeight(250)
        self.drawdown_plot.setBackground("#1E1E2E")
        self.drawdown_plot.showGrid(x=True, y=True, alpha=0.25)
        self.drawdown_plot.setLabel("left", "Drawdown (%)")
        self.drawdown_plot.setLabel("bottom", "Time")
        self._apply_dark_plot_theme(self.drawdown_plot)

        drawdown_layout.addWidget(self.drawdown_plot)
        charts_layout.addWidget(self.drawdown_group, stretch=1)


        # PnL Distribution
        self.pnl_distribution_group = QGroupBox(
            "PnL Distribution"
        )
        self.pnl_distribution_group.setObjectName(
            "resultsGroupBox"
        )

        pnl_distribution_layout = QVBoxLayout(
            self.pnl_distribution_group
        )
        pnl_distribution_layout.setContentsMargins(
            10, 15, 10, 15
        )

        self.pnl_distribution_plot = pg.PlotWidget(
            enableMenu=False
        )
        self.pnl_distribution_plot.setMinimumHeight(250)
        self.pnl_distribution_plot.setBackground("#1E1E2E")
        self._apply_dark_plot_theme(self.pnl_distribution_plot)
        self.pnl_distribution_plot.showGrid(
            x=True,
            y=True,
            alpha=0.25,
        )
        self.pnl_distribution_plot.setLabel(
            "left",
            "Number of Trades",
        )
        self.pnl_distribution_plot.setLabel(
            "bottom",
            "Net PnL (USDT)",
        )

        # Histogram Controls
        self.histogram_mode = QComboBox()
        self.histogram_mode.addItems(["Auto", "Manual"])

        self.histogram_bins_slider = QSlider(
            Qt.Orientation.Horizontal
        )
        self.histogram_bins_slider.setRange(5, 50)
        self.histogram_bins_slider.setValue(15)
        self.histogram_bins_slider.setEnabled(False)

        self.histogram_bins_value = QLabel("15")
        self.histogram_bins_value.setMinimumWidth(30)

        histogram_controls_layout = QHBoxLayout()

        histogram_controls_layout.addWidget(
            QLabel("Mode:")
        )
        histogram_controls_layout.addWidget(
            self.histogram_mode
        )

        histogram_controls_layout.addSpacing(15)

        histogram_controls_layout.addWidget(
            QLabel("Number of Bins:")
        )
        histogram_controls_layout.addWidget(
            self.histogram_bins_slider,
            stretch=1,
        )
        histogram_controls_layout.addWidget(
            self.histogram_bins_value
        )

        pnl_distribution_layout.addLayout(
            histogram_controls_layout
        )

        # Store the latest trades for chart updates
        self._pnl_trades = ()

        # Connect controls
        self.histogram_mode.currentTextChanged.connect(
            self._on_histogram_mode_changed
        )

        self.histogram_bins_slider.valueChanged.connect(
            self._on_histogram_bins_changed
        )

        pnl_distribution_layout.addWidget(
            self.pnl_distribution_plot
        )

        charts_layout.addWidget(
            self.pnl_distribution_group,
            stretch=1,
        )

    def update_from_result(
        self,
        result: BacktestRunResult,
    ) -> None:

        metadata = result.backtest.metadata
        market_data = metadata.market_data

        configuration = result.configuration
        strategy_config = configuration.strategy_config
        stop_loss_config = configuration.stop_loss_config
        config = configuration.backtest_config

        # Backtest Summary
        self.strategy_label.setText(metadata.strategy_name)
        self.symbol_label.setText(market_data.symbol)
        self.timeframe_label.setText(market_data.timeframe)

        start_time = metadata.data_start_time
        end_time = metadata.data_end_time

        self.start_time_label.setText(
            start_time.astimezone(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )
        )

        self.end_time_label.setText(
            end_time.astimezone(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )
        )

        # Market Data Information
        self.exchange_label.setText(market_data.exchange)
        self.total_bars_label.setText(
            f"{market_data.total_bars:,}"
        )

        # Strategy Configuration
        if isinstance(strategy_config, MovingAverageCrossoverConfig):
            self.strategy_config_stack.setCurrentIndex(0)

            self.ma_price_source_label.setText(
                strategy_config.source.upper()
            )
            self.fast_period_label.setText(
                str(strategy_config.fast_period)
            )
            self.slow_period_label.setText(
                str(strategy_config.slow_period)
            )

        elif isinstance(strategy_config, RSIThresholdCrossoverConfig):
            self.strategy_config_stack.setCurrentIndex(1)

            self.rsi_price_source_label.setText(
                strategy_config.source.upper()
            )
            self.rsi_period_label.setText(
                str(strategy_config.period)
            )
            self.oversold_level_label.setText(
                f"{strategy_config.oversold_level:.2f}"
            )
            self.overbought_level_label.setText(
                f"{strategy_config.overbought_level:.2f}"
            )

        # Stop Loss Configuration
        if isinstance(stop_loss_config, FixedPercentageStopLossConfig):
            self.stop_loss_config_stack.setCurrentIndex(0)

            self.stop_loss_percentage_label.setText(
                f"{stop_loss_config.stop_loss_percentage * 100:.2f}%"
            )

        elif isinstance(stop_loss_config, ATRStopLossConfig):
            self.stop_loss_config_stack.setCurrentIndex(1)

            self.atr_period_label.setText(
                str(stop_loss_config.period)
            )
            self.atr_multiplier_label.setText(
                f"{stop_loss_config.multiplier:.2f}"
            )


        # Risk & Execution Configuration
        self.initial_balance_label.setText(
            f"{config.initial_balance:,.2f}"
        )
        self.risk_percentage_label.setText(
            f"{config.risk_percentage * 100:.2f}%"
        )
        self.long_leverage_label.setText(
            f"{config.long_leverage:.2f}x"
        )
        self.short_leverage_label.setText(
            f"{config.short_leverage:.2f}x"
        )
        self.commission_label.setText(
            f"{config.commission_rate * 100:.3f}%"
        )
        self.slippage_label.setText(
            f"{config.slippage_rate * 100:.3f}%"
        )


        # Financial Performance
        performance = result.analytics.performance

        self.final_balance_label.setText(
            f"{performance.final_balance:,.2f}"
        )
        self.final_equity_label.setText(
            f"{performance.final_equity:,.2f}"
        )
        self.net_profit_label.setText(
            f"{performance.net_profit:,.2f}"
        )
        self.total_return_label.setText(
            f"{performance.total_return * 100:.2f}%"
        )
        self.gross_profit_label.setText(
            f"{performance.gross_profit:,.2f}"
        )
        self.gross_loss_label.setText(
            f"{performance.gross_loss:,.2f}"
        )

        profit_factor = performance.profit_factor

        self.profit_factor_label.setText(
            f"{profit_factor:.2f}"
            if profit_factor is not None
            else "N/A (zero gross loss)"
        )

        self.closed_trade_net_profit_label.setText(
            f"{performance.closed_trade_net_profit:,.2f}"
        )

        # Risk Metrics
        risk = result.analytics.risk

        self.max_drawdown_label.setText(
            f"{risk.max_drawdown * 100:.2f}%"
        )
        self.max_drawdown_amount_label.setText(
            f"{risk.max_drawdown_amount:,.2f}"
        )
        self.max_drawdown_duration_label.setText(
            self._format_duration(risk.max_drawdown_duration)
        )
        self.sharpe_ratio_label.setText(
            f"{risk.sharpe_ratio:.3f}"
            if risk.sharpe_ratio is not None
            else "N/A"
        )
        self.sortino_ratio_label.setText(
            f"{risk.sortino_ratio:.3f}"
            if risk.sortino_ratio is not None
            else "N/A"
        )

        # Trade Statistics
        trades = result.analytics.trades

        self.total_trades_label.setText(
            f"{trades.total_trades:,}"
        )
        self.winning_trades_label.setText(
            f"{trades.winning_trades:,}"
        )
        self.losing_trades_label.setText(
            f"{trades.losing_trades:,}"
        )
        self.breakeven_trades_label.setText(
            f"{trades.breakeven_trades:,}"
        )
        self.win_rate_label.setText(
            f"{trades.win_rate * 100:.2f}%"
        )
        self.average_win_label.setText(
            f"{trades.average_win:,.2f}"
            if trades.average_win is not None
            else "N/A"
        )
        self.average_loss_label.setText(
            f"{trades.average_loss:,.2f}"
            if trades.average_loss is not None
            else "N/A"
        )
        self.largest_win_label.setText(
            f"{trades.largest_win:,.2f}"
            if trades.largest_win is not None
            else "N/A"
        )
        self.largest_loss_label.setText(
            f"{trades.largest_loss:,.2f}"
            if trades.largest_loss is not None
            else "N/A"
        )
        self.expectancy_label.setText(
            f"{trades.expectancy:,.2f}"
            if trades.expectancy is not None
            else "N/A"
        )
        self.average_trade_duration_label.setText(
            self._format_duration(trades.average_trade_duration)
        )
        self.max_consecutive_wins_label.setText(
            str(trades.max_consecutive_wins)
        )
        self.max_consecutive_losses_label.setText(
            str(trades.max_consecutive_losses)
        )

        # Charts
        equity_curve = result.backtest.equity_curve

        self._plot_equity_curve(
            equity_curve,
            result.backtest.initial_balance,
        )

        self._plot_drawdown(equity_curve)

        self._plot_pnl_distribution(
            result.backtest.trades
        )

        # Trade History
        self._populate_trade_table(
            result.backtest.trades
        )

    def _create_legend_item(
        self,
        color: str,
        label: str,
        dashed: bool = False,
    ) -> QWidget:

        item = QWidget()
        layout = QHBoxLayout(item)

        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        line = QLabel()
        line.setFixedSize(25, 4)

        line.setStyleSheet(
            f"background-color: {color};"
            if not dashed
            else (
                f"background-color: transparent;"
                f"border-top: 2px dashed {color};"
            )
        )

        text = QLabel(label)

        layout.addWidget(line)
        layout.addWidget(text)

        return item

    def _plot_equity_curve(
        self,
        equity_curve,
        initial_capital: float,
    ) -> None:
        self.equity_plot.clear()

        if not equity_curve:
            return

        timestamps = [
            point.timestamp.timestamp()
            for point in equity_curve
        ]

        equity_values = [
            point.equity
            for point in equity_curve
        ]

        # Equity Curve
        self.equity_plot.plot(
            timestamps,
            equity_values,
            pen=pg.mkPen("#89B4FA", width=2),
        )

        # Initial Capital Reference Line
        self.equity_plot.plot(
            [timestamps[0], timestamps[-1]],
            [initial_capital, initial_capital],
            pen=pg.mkPen(
                "#A6ADC8",
                width=1.5,
                style=Qt.PenStyle.DashLine,
            ),
        )

    def _plot_drawdown(
        self,
        equity_curve,
    ) -> None:
        self.drawdown_plot.clear()

        if not equity_curve:
            return

        peak_equity = equity_curve[0].equity
        timestamps = []
        drawdowns = []

        for point in equity_curve:
            peak_equity = max(peak_equity, point.equity)

            if peak_equity > 0:
                drawdown = (
                    (peak_equity - point.equity)
                    / peak_equity
                ) * 100
            else:
                drawdown = 0.0

            timestamps.append(point.timestamp.timestamp())
            drawdowns.append(drawdown)

        self.drawdown_plot.setYRange(
            0,
            max(drawdowns) * 1.1 if max(drawdowns) > 0 else 1,
            padding=0,
        )

        self.drawdown_plot.plot(
            timestamps,
            drawdowns,
            pen=pg.mkPen("#F38BA8", width=2),
            fillLevel=0,
            brush=(229, 57, 53, 35),
        )

    def _create_trade_history_tab(self) -> QWidget:

        widget = QWidget()
        widget.setObjectName("pageContent")
        layout = QVBoxLayout(widget)

        title = QLabel("Trade History")
        title.setObjectName("pageTitle")

        layout.addWidget(title)

        self.trade_table = QTableWidget()

        self.trade_table.cellDoubleClicked.connect(
            self._on_trade_double_clicked
        )

        columns = [
            "Trade #",
            "Side",
            "Entry Time",
            "Exit Time",
            "Entry Price",
            "Exit Price",
            "Quantity",
            "Net PnL",
            "Exit Reason",
            "Duration",
        ]

        self.trade_table.setColumnCount(len(columns))
        self.trade_table.setHorizontalHeaderLabels(columns)

        self.trade_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.trade_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )

        self.trade_table.setSelectionMode(
            QTableWidget.SelectionMode.SingleSelection
        )

        self.trade_table.setAlternatingRowColors(True)

        self.trade_table.setShowGrid(False)

        self.trade_table.setWordWrap(False)

        self.trade_table.verticalHeader().setDefaultSectionSize(36)

        self.trade_table.setSortingEnabled(True)

        self.trade_table.setHorizontalScrollMode(
            QTableWidget.ScrollMode.ScrollPerPixel
        )

        self.trade_table.setVerticalScrollMode(
            QTableWidget.ScrollMode.ScrollPerPixel
        )

        self.trade_table.verticalHeader().setVisible(False)

        header = self.trade_table.horizontalHeader()

        header.setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        header.setStretchLastSection(True)
        header.setHighlightSections(False)

        header.setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        header.setSectionResizeMode(
            0,
            QHeaderView.ResizeMode.Fixed
        )
        header.setSectionResizeMode(
            2,
            QHeaderView.ResizeMode.Fixed
        )
        header.setSectionResizeMode(
            3,
            QHeaderView.ResizeMode.Fixed
        )

        self.trade_table.setColumnWidth(0, 75)
        self.trade_table.setColumnWidth(2, 165)
        self.trade_table.setColumnWidth(3, 165)

        layout.addWidget(self.trade_table)

        return widget

    def _populate_trade_table(self, trades) -> None:

        self.trade_table.setSortingEnabled(False)

        self._trades_by_id = {
            str(trade.trade_id): trade
            for trade in trades
        }

        # Sort trades by entry time before assigning trade numbers
        trades = sorted(
            trades,
            key=lambda trade: trade.entry_timestamp,
        )

        self.trade_table.setRowCount(len(trades))

        for row, trade in enumerate(trades):

            values = [
                str(row + 1),
                trade.side.name,
                trade.entry_timestamp.astimezone(timezone.utc).strftime(
                    "%Y-%m-%d %H:%M UTC"
                ),
                trade.exit_timestamp.astimezone(timezone.utc).strftime(
                    "%Y-%m-%d %H:%M UTC"
                ),
                f"{trade.entry_price:,.4f}",
                f"{trade.exit_price:,.4f}",
                f"{trade.quantity:,.6f}",
                f"{trade.net_pnl:,.2f}",
                trade.exit_reason.name,
                self._format_duration(trade.duration),
            ]

            # Original values used for sorting
            sort_values = [
                row + 1,
                trade.side.name,
                trade.entry_timestamp.timestamp(),
                trade.exit_timestamp.timestamp(),
                trade.entry_price,
                trade.exit_price,
                trade.quantity,
                trade.net_pnl,
                trade.exit_reason.name,
                trade.duration.total_seconds(),
            ]

            for column, value in enumerate(values):

                item = SortableTableWidgetItem(value)

                item.setData(
                    Qt.ItemDataRole.UserRole,
                    sort_values[column],
                )

                # Store Trade UUID separately
                if column == 0:
                    item.setData(
                        Qt.ItemDataRole.UserRole + 1,
                        str(trade.trade_id),
                    )

                if column in (0, 1, 4, 5, 6, 8, 9):
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignCenter
                    )

                elif column == 7:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignCenter
                    )

                    if trade.net_pnl > 0:
                        item.setForeground(Qt.GlobalColor.darkGreen)
                    elif trade.net_pnl < 0:
                        item.setForeground(Qt.GlobalColor.red)

                self.trade_table.setItem(row, column, item)

        self.trade_table.setSortingEnabled(True)

    def _on_trade_double_clicked(
        self,
        row: int,
        column: int,
    ) -> None:
        item = self.trade_table.item(row, 0)

        if item is None:
            return

        trade_id = item.data(Qt.ItemDataRole.UserRole + 1)

        trade = self._trades_by_id.get(trade_id)

        if trade is None:
            return

        dialog = TradeDetailsDialog(
            trade=trade,
            parent=self,
        )

        dialog.exec()

    def _plot_pnl_distribution(self, trades) -> None:

        self._pnl_trades = tuple(trades)

        self.pnl_distribution_plot.clear()

        if not self._pnl_trades:
            return

        pnl_values = np.array(
            [trade.net_pnl for trade in self._pnl_trades],
            dtype=float,
        )

        pnl_values = pnl_values[np.isfinite(pnl_values)]

        if len(pnl_values) == 0:
            return

        # Separate profitable, losing and breakeven trades
        losses = pnl_values[pnl_values < 0]
        profits = pnl_values[pnl_values > 0]
        breakeven_count = int(np.sum(pnl_values == 0))

        # Determine bin configuration
        manual_mode = (
            self.histogram_mode.currentText() == "Manual"
        )

        min_pnl = float(np.min(pnl_values))
        max_pnl = float(np.max(pnl_values))

        loss_range = abs(min_pnl) if min_pnl < 0 else 0.0
        profit_range = max_pnl if max_pnl > 0 else 0.0

        if manual_mode:

            total_bins = self.histogram_bins_slider.value()

        else:

            # Freedman-Diaconis rule
            q75, q25 = np.percentile(
                pnl_values,
                [75, 25],
            )

            iqr = q75 - q25

            if iqr > 0:

                bin_width = (
                    2 * iqr / (len(pnl_values) ** (1 / 3))
                )

            else:

                # Sturges' rule as fallback
                estimated_bins = max(
                    1,
                    int(np.ceil(np.log2(len(pnl_values)) + 1)),
                )

                data_range = max_pnl - min_pnl

                bin_width = (
                    data_range / estimated_bins
                    if data_range > 0
                    else 1.0
                )

            total_bins = max(
                1,
                int(np.ceil(loss_range / bin_width))
                + int(np.ceil(profit_range / bin_width)),
            )

            if loss_range > 0 and profit_range > 0:
                total_bins = max(2, total_bins)

        # Divide bins between loss and profit
        if loss_range > 0 and profit_range > 0:

            loss_bin_count = max(
                1,
                round(
                    total_bins
                    * loss_range
                    / (loss_range + profit_range)
                ),
            )

            loss_bin_count = min(
                loss_bin_count,
                total_bins - 1,
            )

            profit_bin_count = total_bins - loss_bin_count

        elif loss_range > 0:

            loss_bin_count = total_bins
            profit_bin_count = 0

        elif profit_range > 0:

            loss_bin_count = 0
            profit_bin_count = total_bins

        else:

            loss_bin_count = 0
            profit_bin_count = 0

        # Calculate a shared bin width
        if loss_bin_count > 0 and profit_bin_count > 0:

            bin_width = max(
                loss_range / loss_bin_count,
                profit_range / profit_bin_count,
            )

        elif loss_bin_count > 0:

            bin_width = loss_range / loss_bin_count

        elif profit_bin_count > 0:

            bin_width = profit_range / profit_bin_count

        else:

            bin_width = 1.0

        if not np.isfinite(bin_width) or bin_width <= 0:
            bin_width = 1.0

        # Prepare histogram data
        histogram_parts = []

        if loss_bin_count > 0:

            loss_edges = (
                -np.arange(
                    loss_bin_count,
                    -1,
                    -1,
                    dtype=float,
                )
                * bin_width
            )

            counts, edges = np.histogram(
                losses,
                bins=loss_edges,
            )

            histogram_parts.append(
                (counts, edges, "#F38BA8")
            )

        if profit_bin_count > 0:

            profit_edges = (
                np.arange(
                    profit_bin_count + 1,
                    dtype=float,
                )
                * bin_width
            )

            counts, edges = np.histogram(
                profits,
                bins=profit_edges,
            )

            histogram_parts.append(
                (counts, edges, "#A6E3A1")
            )

        # Draw loss and profit histograms
        max_count = 0
        bar_width = bin_width

        for counts, edges, color in histogram_parts:

            centers = (edges[:-1] + edges[1:]) / 2

            for center, count in zip(centers, counts):

                if count == 0:
                    continue

                self.pnl_distribution_plot.addItem(
                    pg.BarGraphItem(
                        x=[center],
                        height=[int(count)],
                        width=[bar_width],
                        brush=color,
                        pen=pg.mkPen(color),
                    )
                )

                label = pg.TextItem(
                    text=str(int(count)),
                    color="#CDD6F4",
                    anchor=(0.5, 1.0),
                )

                label.setFont(
                    QFont("Arial", 9, QFont.Weight.Bold)
                )

                label.setPos(center, count + max(1, max_count * 0.05))
                self.pnl_distribution_plot.addItem(label)

                max_count = max(max_count, int(count))

        # Display breakeven trades separately
        if breakeven_count > 0:

            breakeven_label = pg.TextItem(
                text=f"Breakeven: {breakeven_count}",
                color="#A6ADC8",
                anchor=(0.5, 1.0),
            )

            breakeven_label.setPos(0, max_count * 1.08)
            self.pnl_distribution_plot.addItem(
                breakeven_label
            )

        # Zero PnL reference line
        self.pnl_distribution_plot.addItem(
            pg.InfiniteLine(
                pos=0,
                angle=90,
                pen=pg.mkPen(
                    "#A6ADC8",
                    width=1,
                    style=Qt.PenStyle.DashLine,
                ),
            )
        )

        # Restore chart appearance after redrawing
        self.pnl_distribution_plot.showGrid(
            x=True,
            y=True,
            alpha=0.25,
        )

        self.pnl_distribution_plot.setYRange(
            0,
            max(1, max_count) * 1.2,
            padding=0,
        )

    def _on_histogram_mode_changed(self, mode: str) -> None:
        is_manual = mode == "Manual"

        self.histogram_bins_slider.setEnabled(is_manual)

        self._plot_pnl_distribution(self._pnl_trades)

    def _on_histogram_bins_changed(self, value: int) -> None:
        self.histogram_bins_value.setText(str(value))

        if self.histogram_mode.currentText() == "Manual":
            self._plot_pnl_distribution(self._pnl_trades)

    def _apply_dark_plot_theme(self, plot: pg.PlotWidget) -> None:
        for axis_name in ("left", "bottom"):
            axis = plot.getAxis(axis_name)
            axis.setPen(pg.mkPen("#A6ADC8"))
            axis.setTextPen(pg.mkPen("#CDD6F4"))

        plot.showGrid(x=True, y=True, alpha=0.2)

    @staticmethod
    def _format_duration(duration: timedelta | None) -> str:
        if duration is None:
            return "N/A"

        total_seconds = int(duration.total_seconds())

        days, remainder = divmod(total_seconds, 86400)
        hours, remainder = divmod(remainder, 3600)
        minutes, seconds = divmod(remainder, 60)

        if days:
            return f"{days}d {hours}h {minutes}m"

        if hours:
            return f"{hours}h {minutes}m"

        if minutes:
            return f"{minutes}m {seconds}s"

        return f"{seconds}s"
