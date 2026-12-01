
from backtester.comparison.comparator import StrategyComparator
from backtester.comparison.models import RankingMetric

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from backtester.persistence.history_store import BacktestHistoryStore


class ComparisonPage(QWidget):

    def __init__(
        self,
        history_store: BacktestHistoryStore,
    ) -> None:
        super().__init__()

        if not isinstance(history_store, BacktestHistoryStore):
            raise TypeError(
                "history_store must be a BacktestHistoryStore"
            )

        self._history_store = history_store
        self._comparator = StrategyComparator()

        self._setup_ui()
        self._load_ranking_metrics()
        self.load_history()

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)

        # Backtest Selection
        selection_label = QLabel("Select Backtests")
        selection_label.setObjectName("pageTitle")

        self.selection_table = QTableWidget()
        self.selection_table.setColumnCount(6)

        self.selection_table.setHorizontalHeaderLabels([
            "Strategy",
            "Symbol",
            "Timeframe",
            "Start Date",
            "End Date",
            "Total Return",
        ])

        self.selection_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )

        self.selection_table.setSelectionMode(
            QAbstractItemView.SelectionMode.MultiSelection
        )

        self.selection_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.selection_table.setAlternatingRowColors(True)

        self.selection_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        main_layout.addWidget(selection_label)
        main_layout.addWidget(self.selection_table)

        # Comparison Controls
        controls_layout = QHBoxLayout()

        metric_label = QLabel("Ranking Metric:")

        self.metric_combo = QComboBox()

        self.compare_button = QPushButton("Compare Selected")

        controls_layout.addWidget(metric_label)
        controls_layout.addWidget(self.metric_combo)
        controls_layout.addStretch()
        controls_layout.addWidget(self.compare_button)

        main_layout.addLayout(controls_layout)

        # Comparison Results
        results_label = QLabel("Comparison Results")
        results_label.setObjectName("pageTitle")

        self.results_table = QTableWidget()

        self.results_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.results_table.setAlternatingRowColors(True)

        self.results_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

        self.compare_button.clicked.connect(self._on_compare_clicked)

        main_layout.addWidget(results_label)
        main_layout.addWidget(self.results_table)

    def load_history(self) -> None:
        runs = self._history_store.get_all()

        self.selection_table.clearSelection()

        self.selection_table.setRowCount(len(runs))

        for row_index, run in enumerate(runs):
            values = [
                run["strategy_name"],
                run["symbol"],
                run["timeframe"],
                run["data_start_time"],
                run["data_end_time"],
                f'{run["total_return"] * 100:.2f}%',
            ]

            for column_index, value in enumerate(values):
                item = QTableWidgetItem(str(value))

                if column_index == 0:
                    item.setData(
                        Qt.ItemDataRole.UserRole,
                        run["run_id"],
                    )

                self.selection_table.setItem(
                    row_index,
                    column_index,
                    item,
                )

    def _load_ranking_metrics(self) -> None:
        metrics = [
            ("Net Profit", RankingMetric.NET_PROFIT),
            ("Total Return", RankingMetric.TOTAL_RETURN),
            ("Profit Factor", RankingMetric.PROFIT_FACTOR),
            ("Sharpe Ratio", RankingMetric.SHARPE_RATIO),
            ("Sortino Ratio", RankingMetric.SORTINO_RATIO),
            ("Win Rate", RankingMetric.WIN_RATE),
            ("Expectancy", RankingMetric.EXPECTANCY),
            ("Max Drawdown", RankingMetric.MAX_DRAWDOWN),
        ]

        for label, metric in metrics:
            self.metric_combo.addItem(label, metric)

    def _on_compare_clicked(self) -> None:
        selected_rows = sorted({
            index.row()
            for index in self.selection_table.selectionModel().selectedRows()
        })

        if len(selected_rows) < 2:
            from PyQt6.QtWidgets import QMessageBox

            QMessageBox.warning(
                self,
                "Comparison",
                "Please select at least two backtests.",
            )
            return

        results = []

        for row in selected_rows:
            item = self.selection_table.item(row, 0)

            if item is None:
                continue

            run_id = item.data(Qt.ItemDataRole.UserRole)

            if not run_id:
                continue

            result = self._history_store.get(run_id)

            if result is not None:
                results.append(result)

        if len(results) < 2:
            from PyQt6.QtWidgets import QMessageBox

            QMessageBox.warning(
                self,
                "Comparison",
                "Could not load at least two valid backtest results.",
            )
            return

        metric = self.metric_combo.currentData()

        try:
            comparison = self._comparator.compare(
                results=tuple(results),
                metric=metric,
            )
        except (TypeError, ValueError) as exc:
            from PyQt6.QtWidgets import QMessageBox

            QMessageBox.warning(
                self,
                "Comparison Failed",
                str(exc),
            )
            return

        self._display_comparison(comparison)

    def _display_comparison(self, comparison) -> None:
        metrics = [
            ("Net Profit", "performance", "net_profit", "currency"),
            ("Total Return", "performance", "total_return", "percentage"),
            ("Profit Factor", "performance", "profit_factor", "number"),
            ("Sharpe Ratio", "risk", "sharpe_ratio", "number"),
            ("Sortino Ratio", "risk", "sortino_ratio", "number"),
            ("Win Rate", "trades", "win_rate", "percentage"),
            ("Expectancy", "trades", "expectancy", "currency"),
            ("Max Drawdown", "risk", "max_drawdown", "percentage"),
            ("Total Trades", "trades", "total_trades", "integer"),
        ]

        ranking = comparison.ranking.ranked_entries

        self.results_table.clear()
        self.results_table.setRowCount(len(comparison.entries))
        self.results_table.setColumnCount(len(metrics) + 2)

        headers = ["Rank", "Strategy"] + [
            metric[0] for metric in metrics
        ]

        self.results_table.setHorizontalHeaderLabels(headers)

        ranking_positions = {
            entry.run_id: rank
            for rank, entry in enumerate(ranking, start=1)
        }

        for row, entry in enumerate(comparison.entries):
            analytics = entry.result.analytics

            values = [
                ranking_positions[entry.run_id],
                entry.strategy_name,
            ]

            for _, section, attribute, value_type in metrics:
                section_data = getattr(analytics, section)
                value = getattr(section_data, attribute)

                if value is None:
                    formatted_value = "N/A"
                elif value_type == "currency":
                    formatted_value = f"${value:,.2f}"
                elif value_type == "percentage":
                    formatted_value = f"{value * 100:.2f}%"
                elif value_type == "integer":
                    formatted_value = str(value)
                else:
                    formatted_value = f"{value:.3f}"

                values.append(formatted_value)

            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignCenter
                )

                self.results_table.setItem(row, column, item)

        self.results_table.resizeRowsToContents()


