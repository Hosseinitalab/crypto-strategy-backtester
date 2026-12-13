
from backtester.data.providers.binance import BinanceDataProvider
from backtester.data.providers.csv import CSVDataProvider
from backtester.gui.workers.backtest_worker import BacktestWorker
from backtester.gui.workers.csv_info_worker import CSVInfoWorker
from backtester.persistence.history_store import BacktestHistoryStore
from backtester.portfolio.models import MarginMode
from PyQt6.QtCore import (
    QDate,
    pyqtSignal,
    QThread,
)
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QDateEdit,
    QSpinBox,
    QDoubleSpinBox,
    QScrollArea,
    QFrame,
    QProgressBar,
    QStackedWidget,
    QMessageBox,
    QSizePolicy,
)

from datetime import datetime, time, timedelta, timezone

from backtester.data.models import MarketDataRequest
from backtester.engine.config import BacktestConfig

from backtester.application.engine_factory import (
    MovingAverageCrossoverConfig,
    RSIThresholdCrossoverConfig,
    FixedPercentageStopLossConfig,
    ATRStopLossConfig,
)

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


class BacktestingPage(QWidget):

    backtest_completed = pyqtSignal(object)
    backtest_running_changed = pyqtSignal(bool)

    def __init__(
        self,
        history_store: BacktestHistoryStore,
    ) -> None:
        super().__init__()

        self.setObjectName("pageContainer")

        if not isinstance(history_store, BacktestHistoryStore):
            raise TypeError(
                "history_store must be a BacktestHistoryStore"
            )

        self._history_store = history_store

        self._thread: QThread | None = None
        self._worker: BacktestWorker | None = None
        self._info_thread: QThread | None = None
        self._info_worker: CSVInfoWorker | None = None
        self._csv_file_info: dict | None = None

        self._setup_ui()
        self._connect_signals()

    def _setup_ui(self) -> None:

        main_layout = QVBoxLayout(self)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.scroll_content = QWidget()
        self.scroll_content.setObjectName("pageContent")
        main_layout.addWidget(self.scroll_area)
        content_layout = QVBoxLayout(self.scroll_content)

        # Page Title
        title = QLabel("Backtesting")
        title.setObjectName("pageTitle")
        content_layout.addWidget(title)

        # --------------------------------------------------
        # 1. Market Data
        # --------------------------------------------------
        market_data_group = QGroupBox("Market Data")
        self.market_data_group = market_data_group
        form_layout = QFormLayout(market_data_group)
        self.market_data_form_layout = form_layout

        self.data_source_combo = QComboBox()
        self.data_source_combo.addItems([
            "Binance",
            "CSV",
        ])

        self.symbol_input = QLineEdit("BTCUSDT")
        self.exchange_input = QLineEdit("Binance")

        self.timeframe_combo = QComboBox()
        self.timeframe_combo.addItems([
            "1m",
            "3m",
            "5m",
            "15m",
            "30m",
            "1h",
            "2h",
            "4h",
            "6h",
            "8h",
            "12h",
            "1d",
            "3d",
            "1w",
        ])
        self.timeframe_combo.setCurrentText("1h")

        # Date Range
        self.start_date_edit = QDateEdit()
        self.start_date_edit.setCalendarPopup(True)
        self.start_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.start_date_edit.setDate(
            QDate.currentDate().addYears(-1)
        )

        self.end_date_edit = QDateEdit()
        self.end_date_edit.setCalendarPopup(True)
        self.end_date_edit.setDisplayFormat("yyyy-MM-dd")
        self.end_date_edit.setDate(QDate.currentDate())

        # CSV File Selection
        self.csv_path_input = QLineEdit()
        self.csv_path_input.setPlaceholderText(
            "Select a CSV file..."
        )

        self.browse_button = QPushButton("Browse")

        self.csv_file_widget = QWidget()
        csv_layout = QHBoxLayout(self.csv_file_widget)
        csv_layout.setContentsMargins(0, 0, 0, 0)

        csv_layout.addWidget(self.csv_path_input)
        csv_layout.addWidget(self.browse_button)

        form_layout.addRow(
            "Data Source:",
            self.data_source_combo,
        )
        form_layout.addRow("Symbol:", self.symbol_input)
        form_layout.addRow("Exchange:", self.exchange_input)
        form_layout.addRow("Timeframe:", self.timeframe_combo)
        form_layout.addRow("Start Date:", self.start_date_edit)
        form_layout.addRow("End Date:", self.end_date_edit)
        self.market_data_form_layout.addRow(
            "CSV File:",
            self.csv_file_widget,
        )
        self.csv_file_row = (
            self.market_data_form_layout.rowCount() - 1
        )

        self.csv_info_label = QLabel(
            "No CSV file selected."
        )
        self.csv_info_label.setObjectName("csvInfoLabel")
        self.csv_info_label.setWordWrap(True)

        self.market_data_form_layout.addRow(
            "File Information:",
            self.csv_info_label,
        )
        self.csv_info_row = (
            self.market_data_form_layout.rowCount() - 1
        )

        content_layout.addWidget(market_data_group)

        # --------------------------------------------------
        # 2. Strategy Configuration
        # --------------------------------------------------
        strategy_group = QGroupBox("Strategy Configuration")
        self.strategy_group = strategy_group
        strategy_layout = QFormLayout(strategy_group)

        self.strategy_combo = QComboBox()
        self.strategy_combo.addItems([
            "Moving Average Crossover",
            "RSI Threshold Crossover",
        ])

        self.price_source_combo = QComboBox()
        self.price_source_combo.addItems([
            "Close",
            "Open",
            "High",
            "Low",
        ])

        # Moving Average Parameters
        self.fast_period_spin = QSpinBox()
        self.fast_period_spin.setRange(1, 500)
        self.fast_period_spin.setValue(20)

        self.slow_period_spin = QSpinBox()
        self.slow_period_spin.setRange(2, 1000)
        self.slow_period_spin.setValue(50)

        # RSI Parameters
        self.rsi_period_spin = QSpinBox()
        self.rsi_period_spin.setRange(2, 100)
        self.rsi_period_spin.setValue(14)

        self.oversold_spin = QDoubleSpinBox()
        self.oversold_spin.setRange(0.0, 100.0)
        self.oversold_spin.setValue(30.0)
        self.oversold_spin.setDecimals(1)

        self.overbought_spin = QDoubleSpinBox()
        self.overbought_spin.setRange(0.0, 100.0)
        self.overbought_spin.setValue(70.0)
        self.overbought_spin.setDecimals(1)

        # Moving Average Parameters Page
        ma_page = QWidget()
        ma_layout = QFormLayout(ma_page)

        ma_layout.addRow(
            "Fast Period:",
            self.fast_period_spin,
        )
        ma_layout.addRow(
            "Slow Period:",
            self.slow_period_spin,
        )

        # RSI Parameters Page
        rsi_page = QWidget()
        rsi_layout = QFormLayout(rsi_page)

        rsi_layout.addRow(
            "RSI Period:",
            self.rsi_period_spin,
        )
        rsi_layout.addRow(
            "Oversold Level:",
            self.oversold_spin,
        )
        rsi_layout.addRow(
            "Overbought Level:",
            self.overbought_spin,
        )

        # Strategy Parameters Stack
        self.strategy_parameters_stack = DynamicStackedWidget()

        self.strategy_parameters_stack.addWidget(ma_page)
        self.strategy_parameters_stack.addWidget(rsi_page)

        strategy_layout.addRow(
            "Strategy:",
            self.strategy_combo,
        )

        strategy_layout.addRow(
            "Price Source:",
            self.price_source_combo,
        )

        strategy_layout.addRow(
            "Parameters:",
            self.strategy_parameters_stack,
        )

        content_layout.addWidget(strategy_group)

        # --------------------------------------------------
        # 3. Risk & Capital
        # --------------------------------------------------
        risk_group = QGroupBox("Risk && Capital")
        self.risk_group = risk_group
        risk_layout = QFormLayout(risk_group)
        self.risk_form_layout = risk_layout

        self.margin_mode_combo = QComboBox()
        self.margin_mode_combo.addItems([
            "Isolated",
            "Cross",
        ])

        risk_layout.addRow(
            "Margin Mode:",
            self.margin_mode_combo,
        )

        self.maintenance_margin_spin = QDoubleSpinBox()
        self.maintenance_margin_spin.setRange(0.0, 99.99)
        self.maintenance_margin_spin.setDecimals(2)
        self.maintenance_margin_spin.setSingleStep(0.1)
        self.maintenance_margin_spin.setValue(0.5)
        self.maintenance_margin_spin.setSuffix("%")

        risk_layout.addRow(
            "Maintenance Margin Rate:",
            self.maintenance_margin_spin,
        )

        self.liquidation_fee_spin = QDoubleSpinBox()
        self.liquidation_fee_spin.setRange(0.0, 99.99)
        self.liquidation_fee_spin.setDecimals(2)
        self.liquidation_fee_spin.setSingleStep(0.1)
        self.liquidation_fee_spin.setValue(0.5)
        self.liquidation_fee_spin.setSuffix("%")

        risk_layout.addRow(
            "Liquidation Fee Rate:",
            self.liquidation_fee_spin,
        )

        self.initial_balance_spin = QDoubleSpinBox()
        self.initial_balance_spin.setRange(
            1.0,
            1_000_000_000.0,
        )
        self.initial_balance_spin.setValue(10_000.0)
        self.initial_balance_spin.setDecimals(2)

        self.risk_percentage_spin = QDoubleSpinBox()
        self.risk_percentage_spin.setRange(0.01, 100.0)
        self.risk_percentage_spin.setValue(1.0)
        self.risk_percentage_spin.setDecimals(2)
        self.risk_percentage_spin.setSuffix(" %")

        self.long_leverage_spin = QDoubleSpinBox()
        self.long_leverage_spin.setRange(1.0, 125.0)
        self.long_leverage_spin.setValue(1.0)
        self.long_leverage_spin.setDecimals(1)

        self.short_leverage_spin = QDoubleSpinBox()
        self.short_leverage_spin.setRange(1.0, 125.0)
        self.short_leverage_spin.setValue(1.0)
        self.short_leverage_spin.setDecimals(1)

        self.commission_spin = QDoubleSpinBox()
        self.commission_spin.setRange(0.0, 10.0)
        self.commission_spin.setValue(0.1)
        self.commission_spin.setDecimals(3)
        self.commission_spin.setSuffix(" %")

        self.slippage_spin = QDoubleSpinBox()
        self.slippage_spin.setRange(0.0, 10.0)
        self.slippage_spin.setValue(0.1)
        self.slippage_spin.setDecimals(3)
        self.slippage_spin.setSuffix(" %")

        risk_layout.addRow(
            "Initial Balance:",
            self.initial_balance_spin,
        )
        self.initial_cross_margin_allocation_spin = QDoubleSpinBox()
        self.initial_cross_margin_allocation_spin.setRange(
            0.0,
            self.initial_balance_spin.value(),
        )
        self.initial_cross_margin_allocation_spin.setMaximum(
            self.initial_balance_spin.value()
        )
        self.initial_cross_margin_allocation_spin.setValue(0.0)
        self.initial_cross_margin_allocation_spin.setDecimals(2)

        self.withdrawal_policy_combo = QComboBox()
        self.withdrawal_policy_combo.addItem(
            "Conservative",
            "conservative",
        )
        self.withdrawal_policy_combo.addItem(
            "Maintenance Only",
            "maintenance_only",
        )
        self.withdrawal_safety_buffer_mode_combo = QComboBox()
        self.withdrawal_safety_buffer_mode_combo.addItem(
            "Fixed Amount",
            "fixed",
        )
        self.withdrawal_safety_buffer_mode_combo.addItem(
            "Percentage",
            "percentage",
        )

        self.withdrawal_safety_buffer_value_spin = QDoubleSpinBox()
        self.withdrawal_safety_buffer_value_spin.setRange(
            0.0,
            1_000_000_000.0,
        )
        self.withdrawal_safety_buffer_value_spin.setDecimals(2)
        self.withdrawal_safety_buffer_value_spin.setValue(0.0)

        self.withdrawal_safety_buffer_value_row = (
            risk_layout.rowCount()
        )
        risk_layout.addRow(
            "Withdrawal Safety Buffer Value:",
            self.withdrawal_safety_buffer_value_spin,
        )

        self.withdrawal_safety_buffer_mode_row = (
            risk_layout.rowCount()
        )
        risk_layout.addRow(
            "Withdrawal Safety Buffer Mode:",
            self.withdrawal_safety_buffer_mode_combo,
        )

        self.withdrawal_policy_row = risk_layout.rowCount()
        risk_layout.addRow(
            "Withdrawal Policy:",
            self.withdrawal_policy_combo,
        )

        self.initial_cross_margin_allocation_row = (
            risk_layout.rowCount()
        )

        risk_layout.addRow(
            "Initial Cross Margin Allocation:",
            self.initial_cross_margin_allocation_spin,
        )
        risk_layout.addRow(
            "Risk per Trade:",
            self.risk_percentage_spin,
        )
        risk_layout.addRow(
            "Long Leverage:",
            self.long_leverage_spin,
        )
        risk_layout.addRow(
            "Short Leverage:",
            self.short_leverage_spin,
        )
        risk_layout.addRow(
            "Commission:",
            self.commission_spin,
        )
        risk_layout.addRow(
            "Slippage:",
            self.slippage_spin,
        )

        content_layout.addWidget(risk_group)

        # --------------------------------------------------
        # 4. Stop Loss Configuration
        # --------------------------------------------------
        stop_loss_group = QGroupBox("Stop Loss")
        self.stop_loss_group = stop_loss_group
        stop_loss_layout = QFormLayout(stop_loss_group)

        self.stop_loss_combo = QComboBox()
        self.stop_loss_combo.addItems([
            "Fixed Percentage",
            "ATR Based",
        ])

        self.stop_loss_percentage_spin = QDoubleSpinBox()
        self.stop_loss_percentage_spin.setRange(0.01, 99.0)
        self.stop_loss_percentage_spin.setValue(2.0)
        self.stop_loss_percentage_spin.setDecimals(2)
        self.stop_loss_percentage_spin.setSuffix(" %")

        self.atr_period_spin = QSpinBox()
        self.atr_period_spin.setRange(1, 500)
        self.atr_period_spin.setValue(14)

        self.atr_multiplier_spin = QDoubleSpinBox()
        self.atr_multiplier_spin.setRange(0.1, 20.0)
        self.atr_multiplier_spin.setValue(2.0)
        self.atr_multiplier_spin.setDecimals(2)

        stop_loss_layout.addRow(
            "Stop Loss Type:",
            self.stop_loss_combo,
        )

        # Fixed Percentage Page
        fixed_page = QWidget()
        fixed_layout = QFormLayout(fixed_page)

        fixed_layout.addRow(
            "Stop Loss Percentage:",
            self.stop_loss_percentage_spin,
        )

        # ATR Based Page
        atr_page = QWidget()
        atr_layout = QFormLayout(atr_page)

        atr_layout.addRow(
            "ATR Period:",
            self.atr_period_spin,
        )
        atr_layout.addRow(
            "ATR Multiplier:",
            self.atr_multiplier_spin,
        )

        # Stop Loss Parameters Stack
        self.stop_loss_parameters_stack = DynamicStackedWidget()

        self.stop_loss_parameters_stack.addWidget(fixed_page)
        self.stop_loss_parameters_stack.addWidget(atr_page)

        stop_loss_layout.addRow(
            "Parameters:",
            self.stop_loss_parameters_stack,
        )

        content_layout.addWidget(stop_loss_group)

        # --------------------------------------------------
        # 5. Execution
        # --------------------------------------------------
        execution_group = QGroupBox("Execution")
        execution_layout = QVBoxLayout(execution_group)

        self.run_button = QPushButton("Run Backtest")
        self.run_button.setMinimumHeight(40)

        self.cancel_button = QPushButton("Cancel Backtest")
        self.cancel_button.setMinimumHeight(40)
        self.cancel_button.setEnabled(False)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.hide()

        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("statusLabel")

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.run_button)
        button_layout.addWidget(self.cancel_button)

        execution_layout.addWidget(self.status_label)
        execution_layout.addLayout(button_layout)
        execution_layout.addWidget(self.progress_bar)

        content_layout.addWidget(execution_group)

        content_layout.addStretch()

        # Initial Visibility
        self._on_data_source_changed(
            self.data_source_combo.currentText()
        )
        self._on_strategy_changed(
            self.strategy_combo.currentText()
        )
        self._on_stop_loss_changed(
            self.stop_loss_combo.currentText()
        )
        self._on_margin_mode_changed(
            self.margin_mode_combo.currentText()
        )
        self._on_withdrawal_safety_buffer_mode_changed(
            self.withdrawal_safety_buffer_mode_combo.currentText()
        )

        self.scroll_area.setWidget(self.scroll_content)

    def _connect_signals(self) -> None:
        self.data_source_combo.currentTextChanged.connect(self._on_data_source_changed)
        self.margin_mode_combo.currentTextChanged.connect(self._on_margin_mode_changed)
        self.withdrawal_safety_buffer_mode_combo.currentTextChanged.connect(self._on_withdrawal_safety_buffer_mode_changed)
        self.initial_balance_spin.valueChanged.connect(self.initial_cross_margin_allocation_spin.setMaximum)
        self.browse_button.clicked.connect(self._browse_csv_file)
        self.strategy_combo.currentTextChanged.connect(self._on_strategy_changed)
        self.stop_loss_combo.currentTextChanged.connect(self._on_stop_loss_changed)
        self.run_button.clicked.connect(self._on_run_clicked)
        self.cancel_button.clicked.connect(self._on_cancel_clicked)

    def _on_data_source_changed(self, source: str) -> None:
        is_csv = source == "CSV"

        self.market_data_form_layout.setRowVisible(
            self.csv_file_row,
            is_csv,
        )
        self.market_data_form_layout.setRowVisible(
            self.csv_info_row,
            is_csv,
        )

        self.exchange_input.setEnabled(not is_csv)

        if is_csv:
            self.exchange_input.setText("CSV")
        else:
            self.exchange_input.setText("Binance")

    def _browse_csv_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Historical Market Data",
            "",
            "CSV Files (*.csv)",
        )

        if file_path:
            self.csv_path_input.setText(file_path)
            self._load_csv_file_info(file_path)

    def _on_strategy_changed(self, strategy: str) -> None:

        if strategy == "Moving Average Crossover":
            self.strategy_parameters_stack.setCurrentIndex(0)

        elif strategy == "RSI Threshold Crossover":
            self.strategy_parameters_stack.setCurrentIndex(1)

    def _on_stop_loss_changed(
        self,
        stop_loss_type: str,
    ) -> None:

        if stop_loss_type == "Fixed Percentage":
            self.stop_loss_parameters_stack.setCurrentIndex(0)

        elif stop_loss_type == "ATR Based":
            self.stop_loss_parameters_stack.setCurrentIndex(1)

    def _on_margin_mode_changed(self, margin_mode: str) -> None:
        is_cross = margin_mode == "Cross"

        self.risk_form_layout.setRowVisible(
            self.initial_cross_margin_allocation_row,
            is_cross,
        )
        self.risk_form_layout.setRowVisible(
            self.withdrawal_policy_row,
            is_cross,
        )
        self.risk_form_layout.setRowVisible(
            self.withdrawal_safety_buffer_mode_row,
            is_cross,
        )
        self.risk_form_layout.setRowVisible(
            self.withdrawal_safety_buffer_value_row,
            is_cross,
        )

    def _on_withdrawal_safety_buffer_mode_changed(
        self,
        mode: str,
    ) -> None:
        is_percentage = mode == "Percentage"

        if is_percentage:
            self.withdrawal_safety_buffer_value_spin.setRange(
                0.0,
                99.99,
            )
            self.withdrawal_safety_buffer_value_spin.setSuffix("%")
        else:
            self.withdrawal_safety_buffer_value_spin.setRange(
                0.0,
                1_000_000_000.0,
            )
            self.withdrawal_safety_buffer_value_spin.setSuffix("")

    def _on_run_clicked(self) -> None:

        try:

            market_data_request = self._build_market_data_request()
            strategy_config = self._build_strategy_config()
            stop_loss_config = self._build_stop_loss_config()
            backtest_config = self._build_backtest_config()
            provider = self._build_data_provider()

        except (ValueError, TypeError, OSError) as error:
            self.status_label.setText(
                f"Configuration Error: {error}"
            )
            return

        self.run_button.setEnabled(False)

        self._set_configuration_enabled(False)
        self.cancel_button.setEnabled(True)

        self.backtest_running_changed.emit(True)

        self.status_label.setText("Backtest is running...")

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Downloading candles: %p%")
        self.progress_bar.show()

        self._thread = QThread(self)

        self._worker = BacktestWorker(
            provider=provider,
            market_data_request=market_data_request,
            strategy_config=strategy_config,
            stop_loss_config=stop_loss_config,
            backtest_config=backtest_config,
            history_store=self._history_store,
        )

        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)

        self._worker.completed.connect(self._on_backtest_completed)
        self._worker.failed.connect(self._on_backtest_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.finished.connect(self._thread.deleteLater)
        self._worker.progress.connect(self._on_progress_updated)
        self._worker.cancelled.connect(self._on_backtest_cancelled)
        self._worker.data_quality_failed.connect(self._on_data_quality_failed)

        self._thread.start()

    def _build_market_data_request(self) -> MarketDataRequest:
        start_date = self.start_date_edit.date().toPyDate()
        end_date = self.end_date_edit.date().toPyDate()

        if end_date < start_date:
            raise ValueError(
                "End date cannot be earlier than start date."
            )

        start_time = datetime.combine(
            start_date,
            time.min,
            tzinfo=timezone.utc,
        )

        # Make the selected end date inclusive.
        end_time = datetime.combine(
            end_date + timedelta(days=1),
            time.min,
            tzinfo=timezone.utc,
        )

        return MarketDataRequest(
            symbol=self.symbol_input.text().strip().upper(),
            exchange=self.exchange_input.text().strip(),
            timeframe=self.timeframe_combo.currentText(),
            start_time=start_time,
            end_time=end_time,
        )

    def _build_strategy_config(self):

        strategy = self.strategy_combo.currentText()
        source = self.price_source_combo.currentText().lower()

        if strategy == "Moving Average Crossover":
            fast_period = self.fast_period_spin.value()
            slow_period = self.slow_period_spin.value()

            if fast_period >= slow_period:
                raise ValueError(
                    "Fast period must be smaller than slow period."
                )

            return MovingAverageCrossoverConfig(
                fast_period=fast_period,
                slow_period=slow_period,
                source=source,
            )

        if strategy == "RSI Threshold Crossover":
            oversold = self.oversold_spin.value()
            overbought = self.overbought_spin.value()

            if oversold >= overbought:
                raise ValueError(
                    "Oversold level must be smaller than overbought level."
                )

            return RSIThresholdCrossoverConfig(
                period=self.rsi_period_spin.value(),
                oversold_level=oversold,
                overbought_level=overbought,
                source=source,
            )

        raise ValueError(f"Unsupported strategy: {strategy}")

    def _build_stop_loss_config(self):
        stop_loss_type = self.stop_loss_combo.currentText()

        if stop_loss_type == "Fixed Percentage":
            return FixedPercentageStopLossConfig(
                stop_loss_percentage=(
                    self.stop_loss_percentage_spin.value() / 100
                )
            )

        if stop_loss_type == "ATR Based":
            return ATRStopLossConfig(
                period=self.atr_period_spin.value(),
                multiplier=self.atr_multiplier_spin.value(),
            )

        raise ValueError(
            f"Unsupported stop loss type: {stop_loss_type}"
        )

    def _build_backtest_config(self) -> BacktestConfig:
        margin_mode = (
            MarginMode.ISOLATED
            if self.margin_mode_combo.currentText() == "Isolated"
            else MarginMode.CROSS
        )

        safety_buffer_mode = (
            self.withdrawal_safety_buffer_mode_combo.currentData()
        )

        safety_buffer_value = (
            self.withdrawal_safety_buffer_value_spin.value()
        )

        if safety_buffer_mode == "percentage":
            safety_buffer_value /= 100

        return BacktestConfig(
            initial_balance=self.initial_balance_spin.value(),
            initial_cross_margin_allocation=(
                self.initial_cross_margin_allocation_spin.value()
                if margin_mode == MarginMode.CROSS
                else 0.0
            ),
            long_leverage=self.long_leverage_spin.value(),
            short_leverage=self.short_leverage_spin.value(),
            risk_percentage=(
                self.risk_percentage_spin.value() / 100
            ),
            commission_rate=(
                self.commission_spin.value() / 100
            ),
            slippage_rate=(
                self.slippage_spin.value() / 100
            ),
            margin_mode=margin_mode,
            maintenance_margin_rate=(
                self.maintenance_margin_spin.value() / 100
            ),
            liquidation_fee_rate=(
                self.liquidation_fee_spin.value() / 100
            ),
            withdrawal_policy=(
                self.withdrawal_policy_combo.currentData()
            ),
            withdrawal_safety_buffer_mode=safety_buffer_mode,
            withdrawal_safety_buffer_value=safety_buffer_value,
            group_id="gui_backtest",
        )

    def _build_data_provider(self):
        data_source = self.data_source_combo.currentText()

        if data_source == "Binance":
            return BinanceDataProvider()

        if data_source == "CSV":
            csv_path = self.csv_path_input.text().strip()

            if not csv_path:
                raise ValueError(
                    "Please select a CSV file."
                )

            return CSVDataProvider(csv_path)

        raise ValueError(
            f"Unsupported data source: {data_source}"
        )

    def _on_backtest_completed(self, result) -> None:
        self.status_label.setText(
            "Backtest completed successfully."
        )
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("Backtest completed")
        self.backtest_completed.emit(result)

    def _on_backtest_failed(self, error: str) -> None:
        self.status_label.setText(
            f"Backtest failed: {error}"
        )
        self.progress_bar.hide()

    def _on_thread_finished(self) -> None:

        self._set_configuration_enabled(True)
        self.run_button.setEnabled(True)

        self.cancel_button.setEnabled(False)

        self._worker = None
        self._thread = None

        self.backtest_running_changed.emit(False)

    def _on_progress_updated(
        self,
        received: int,
        total: int | None,
    ) -> None:

        self.progress_bar.show()

        if total is None or total <= 0:
            self.progress_bar.setRange(0, 0)
            return

        percentage = min(
            100,
            int(received / total * 100),
        )

        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(percentage)

        self.progress_bar.setFormat(
            f"{percentage}% ({received:,} / {total:,} candles)"
        )

    def _on_cancel_clicked(self) -> None:
        if self._worker is None:
            return

        self.cancel_button.setEnabled(False)
        self.status_label.setText("Cancelling backtest...")

        self._worker.cancel()

    def _on_backtest_cancelled(self) -> None:
        self.status_label.setText("Backtest cancelled.")
        self.progress_bar.hide()

    def _load_csv_file_info(self, file_path: str) -> None:
        self._csv_file_info = None

        self.csv_info_label.setText(
            "Loading CSV file information..."
        )

        self.browse_button.setEnabled(False)
        self.run_button.setEnabled(False)

        self._info_thread = QThread()
        self._info_worker = CSVInfoWorker(file_path)

        self._info_worker.moveToThread(self._info_thread)

        self._info_thread.started.connect(
            self._info_worker.run
        )

        self._info_worker.completed.connect(
            self._on_csv_info_loaded
        )

        self._info_worker.failed.connect(
            self._on_csv_info_failed
        )

        self._info_worker.finished.connect(
            self._info_thread.quit
        )

        self._info_worker.finished.connect(
            self._info_worker.deleteLater
        )

        self._info_thread.finished.connect(
            self._on_csv_info_thread_finished
        )

        self._info_thread.finished.connect(
            self._info_thread.deleteLater
        )

        self._info_thread.start()

    def _on_csv_info_loaded(self, file_info: dict) -> None:
        self._csv_file_info = file_info

        available_start = file_info["available_start"]
        available_end = file_info["available_end"]

        self.csv_info_label.setText(
            f"Total Rows: {file_info['total_rows']:,}\n"
            f"Available Start: "
            f"{available_start:%Y-%m-%d %H:%M UTC}\n"
            f"Available End: "
            f"{available_end:%Y-%m-%d %H:%M UTC}"
        )

    def _on_csv_info_failed(self, error: str) -> None:
        self._csv_file_info = None

        self.csv_info_label.setText(
            f"Invalid CSV file: {error}"
        )

    def _on_csv_info_thread_finished(self) -> None:
        self.browse_button.setEnabled(True)

        if self._worker is None:
            self.run_button.setEnabled(True)

        self._info_worker = None
        self._info_thread = None

    def _on_data_quality_failed(self, report) -> None:
        self.status_label.setText(
            "Backtest rejected: Market data quality check failed."
        )
        self.progress_bar.hide()

        message = (
            "The backtest could not be started because "
            "the market data is incomplete or irregular.\n\n"

            f"Expected Candles: {report.expected_candles:,}\n"
            f"Received Candles: {report.total_bars:,}\n"
            f"Missing Data: {report.missing_percentage:.2f}%\n\n"

            f"Internal Gaps: {report.gap_count:,}\n"
            f"Missing Internal Candles: {report.missing_candles:,}\n"
            f"Missing at Start: {report.missing_start_candles:,}\n"
            f"Missing at End: {report.missing_end_candles:,}\n"
            f"Irregular Intervals: {report.irregular_intervals:,}"
        )

        QMessageBox.warning(
            self,
            "Market Data Quality Error",
            message,
        )

    def _set_configuration_enabled(self, enabled: bool) -> None:
        self.market_data_group.setEnabled(enabled)
        self.strategy_group.setEnabled(enabled)
        self.risk_group.setEnabled(enabled)
        self.stop_loss_group.setEnabled(enabled)
