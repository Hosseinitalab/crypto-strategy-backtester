from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QHBoxLayout,
    QPushButton,
    QMessageBox,
)

from backtester.persistence.history_store import BacktestHistoryStore



class HistoryPage(QWidget):

    run_selected = pyqtSignal(object)
    history_changed = pyqtSignal()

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

        self._setup_ui()
        self.load_history()

    def _setup_ui(self) -> None:

        main_layout = QVBoxLayout(self)

        self.history_table = QTableWidget()

        self.history_table.setColumnCount(8)
        self.history_table.setHorizontalHeaderLabels([
            "Strategy",
            "Symbol",
            "Exchange",
            "Timeframe",
            "Start Date",
            "End Date",
            "Total Return",
            "Run Date",
        ])

        self.history_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.history_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )

        self.history_table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )

        self.history_table.setAlternatingRowColors(True)

        # Center column headers
        self.history_table.horizontalHeader().setDefaultAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        # Adjust column widths based on their contents
        self.history_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        # Let the last column use the remaining available space
        self.history_table.horizontalHeader().setStretchLastSection(True)

        # Automatically adjust row heights
        self.history_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )

        # History Actions
        actions_layout = QHBoxLayout()

        self.delete_button = QPushButton("Delete Selected")
        self.delete_button.setObjectName("dangerButton")

        actions_layout.addStretch()
        actions_layout.addWidget(self.delete_button)

        main_layout.addLayout(actions_layout)

        main_layout.addWidget(self.history_table)
        self.history_table.cellDoubleClicked.connect(
            self._on_row_double_clicked
        )
        self.delete_button.clicked.connect(
            self._on_delete_clicked
        )

    def load_history(self) -> None:

        runs = self._history_store.get_all()

        self.history_table.setRowCount(len(runs))

        for row_index, run in enumerate(runs):
            values = [
                run["strategy_name"],
                run["symbol"],
                run["exchange"],
                run["timeframe"],
                run["data_start_time"],
                run["data_end_time"],
                f'{run["total_return"] * 100:.2f}%',
                run["created_at"],
            ]

            for column_index, value in enumerate(values):
                item = QTableWidgetItem(str(value))

                # Center all table cells
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                # Store run ID in the first column
                if column_index == 0:
                    item.setData(
                        Qt.ItemDataRole.UserRole,
                        run["run_id"],
                    )

                # Color Total Return
                if column_index == 6:
                    total_return = run["total_return"]

                    if total_return > 0:
                        item.setForeground(Qt.GlobalColor.darkGreen)
                    elif total_return < 0:
                        item.setForeground(Qt.GlobalColor.red)

                self.history_table.setItem(
                    row_index,
                    column_index,
                    item,
                )

        self.history_table.resizeRowsToContents()

    def _on_row_double_clicked(
        self,
        row: int,
        column: int,
    ) -> None:
        item = self.history_table.item(row, 0)

        if item is None:
            return

        run_id = item.data(Qt.ItemDataRole.UserRole)

        if not run_id:
            return

        result = self._history_store.get(run_id)

        if result is None:
            return

        self.run_selected.emit(result)

    def _on_delete_clicked(self) -> None:
        selected_rows = sorted({
            index.row()
            for index in self.history_table.selectionModel().selectedRows()
        })

        if not selected_rows:
            QMessageBox.information(
                self,
                "Delete Backtests",
                "Please select at least one backtest.",
            )
            return

        reply = QMessageBox.question(
            self,
            "Confirm Deletion",
            f"Are you sure you want to delete "
            f"{len(selected_rows)} selected backtest(s)?",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply != QMessageBox.StandardButton.Yes:
            return

        deleted_count = 0

        for row in selected_rows:
            item = self.history_table.item(row, 0)

            if item is None:
                continue

            run_id = item.data(Qt.ItemDataRole.UserRole)

            if run_id and self._history_store.delete(run_id):
                deleted_count += 1

        if deleted_count > 0:
            self.history_changed.emit()

        QMessageBox.information(
            self,
            "Delete Backtests",
            f"{deleted_count} backtest(s) deleted successfully.",
        )
