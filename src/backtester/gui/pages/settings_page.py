import os
import tempfile
import sqlite3

from pathlib import Path
from contextlib import closing

from backtester.persistence.database_manager import DatabaseManager
from backtester.persistence.app_settings import AppSettings

from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
    QMessageBox,
)


class SettingsPage(QWidget):

    def __init__(self, settings: AppSettings) -> None:
        super().__init__()

        if not isinstance(settings, AppSettings):
            raise TypeError("settings must be an AppSettings instance.")

        self._settings = settings
        self._backtest_running = False

        self._setup_ui()
        self._load_settings()

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)

        title = QLabel("Application Settings")
        title.setObjectName("pageTitle")
        main_layout.addWidget(title)

        # Backtest History
        history_group = QGroupBox("Backtest History Database")
        history_layout = QVBoxLayout(history_group)

        history_path_layout = QHBoxLayout()

        self.history_path_input = QLineEdit()
        self.history_path_input.setReadOnly(True)

        self.history_browse_button = QPushButton("Browse")

        self.history_open_folder_button = QPushButton("Open Folder")

        history_path_layout.addWidget(self.history_path_input)
        history_path_layout.addWidget(self.history_browse_button)
        history_path_layout.addWidget(self.history_open_folder_button)

        history_mode_layout = QHBoxLayout()

        history_mode_label = QLabel("When changing the path:")

        self.history_mode_combo = QComboBox()
        self.history_mode_combo.addItem(
            "Create New Database",
            "create",
        )
        self.history_mode_combo.addItem(
            "Copy Existing Database",
            "copy",
        )
        self.history_mode_combo.addItem(
            "Move Existing Database",
            "move",
        )

        history_mode_layout.addWidget(history_mode_label)
        history_mode_layout.addWidget(self.history_mode_combo)
        history_mode_layout.addStretch()

        history_layout.addLayout(history_path_layout)
        history_layout.addLayout(history_mode_layout)

        main_layout.addWidget(history_group)

        # History Database Status
        history_status_layout = QHBoxLayout()

        self.history_status_label = QLabel()
        self.history_status_label.setObjectName("databaseStatus")

        self.history_records_label = QLabel()
        self.history_records_label.setObjectName("databaseStatus")

        history_status_layout.addWidget(self.history_status_label)
        history_status_layout.addStretch()
        history_status_layout.addWidget(self.history_records_label)

        main_layout.addLayout(history_status_layout)

        # Market Data Cache
        cache_group = QGroupBox("Market Data Cache Database")
        cache_layout = QVBoxLayout(cache_group)

        cache_path_layout = QHBoxLayout()

        self.cache_path_input = QLineEdit()
        self.cache_path_input.setReadOnly(True)

        self.cache_browse_button = QPushButton("Browse")

        self.cache_open_folder_button = QPushButton("Open Folder")

        cache_path_layout.addWidget(self.cache_path_input)
        cache_path_layout.addWidget(self.cache_browse_button)
        cache_path_layout.addWidget(self.cache_open_folder_button)

        cache_mode_layout = QHBoxLayout()

        cache_mode_label = QLabel("When changing the path:")

        self.cache_mode_combo = QComboBox()
        self.cache_mode_combo.addItem(
            "Create New Database",
            "create",
        )
        self.cache_mode_combo.addItem(
            "Copy Existing Database",
            "copy",
        )
        self.cache_mode_combo.addItem(
            "Move Existing Database",
            "move",
        )

        cache_mode_layout.addWidget(cache_mode_label)
        cache_mode_layout.addWidget(self.cache_mode_combo)
        cache_mode_layout.addStretch()

        cache_layout.addLayout(cache_path_layout)
        cache_layout.addLayout(cache_mode_layout)

        main_layout.addWidget(cache_group)

        # Cache Database Status
        cache_status_layout = QHBoxLayout()

        self.cache_status_label = QLabel()
        self.cache_status_label.setObjectName("databaseStatus")

        self.cache_records_label = QLabel()
        self.cache_records_label.setObjectName("databaseStatus")

        cache_status_layout.addWidget(self.cache_status_label)
        cache_status_layout.addStretch()
        cache_status_layout.addWidget(self.cache_records_label)

        main_layout.addLayout(cache_status_layout)

        # Settings Actions
        self.reset_button = QPushButton("Reset to Default")
        self.reset_button.setObjectName("secondaryButton")
        self.reset_button.setFixedWidth(150)

        self.save_button = QPushButton("Save Changes")
        self.save_button.setObjectName("primaryButton")
        self.save_button.setFixedWidth(150)

        actions_layout = QHBoxLayout()
        actions_layout.addStretch()
        actions_layout.addWidget(self.reset_button)
        actions_layout.addWidget(self.save_button)

        main_layout.addLayout(actions_layout)

        self.save_button.clicked.connect(self._on_save_clicked)
        self.reset_button.clicked.connect(self._on_reset_clicked)

        main_layout.addStretch()

        self.history_browse_button.clicked.connect(
            self._browse_history_path
        )
        self.cache_browse_button.clicked.connect(
            self._browse_cache_path
        )

        self.history_open_folder_button.clicked.connect(
            self._open_history_folder
        )

        self.cache_open_folder_button.clicked.connect(
            self._open_cache_folder
        )

    def _load_settings(self) -> None:
        self.history_path_input.setText(
            str(self._settings.history_database_path)
        )
        self.cache_path_input.setText(
            str(self._settings.cache_database_path)
        )

        self._update_history_status()
        self._update_cache_status()

    def _browse_history_path(self) -> None:
        self._browse_database_path(
            self.history_path_input,
            "Select Backtest History Database",
        )

    def _browse_cache_path(self) -> None:
        self._browse_database_path(
            self.cache_path_input,
            "Select Market Data Cache Database",
        )

    def _browse_database_path(
        self,
        target_input: QLineEdit,
        dialog_title: str,
    ) -> None:
        current_path = Path(target_input.text())

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            dialog_title,
            str(current_path),
            "SQLite Database (*.sqlite3 *.db);;All Files (*)",
        )

        if file_path:
            target_input.setText(file_path)

    def _validate_destination_path(
        self,
        path: Path,
        database_name: str,
    ) -> None:
        if not path.name:
            raise ValueError(
                f"{database_name} path must include a file name."
            )

        if path.exists() and path.is_dir():
            raise ValueError(
                f"{database_name} destination must be a file, not a directory."
            )

        parent = path.parent

        if parent.exists() and not parent.is_dir():
            raise NotADirectoryError(
                f"Parent path exists but is not a directory: {parent}"
            )

        parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if not parent.is_dir():
            raise NotADirectoryError(
                f"Destination parent is not a directory: {parent}"
            )

        try:
            with tempfile.NamedTemporaryFile(
                dir=parent,
                prefix=".backtester_write_test_",
                delete=True,
            ):
                pass

        except OSError as exc:
            raise PermissionError(
                f"Cannot write to destination directory: {parent}"
            ) from exc

    def _on_save_clicked(self) -> None:

        if self._backtest_running:
            QMessageBox.warning(
                self,
                "Backtest Running",
                "Database settings cannot be changed while a backtest is running.",
            )
            return

        history_path = Path(
            self.history_path_input.text()
        ).expanduser()

        cache_path = Path(
            self.cache_path_input.text()
        ).expanduser()

        if not history_path.name or not cache_path.name:
            QMessageBox.warning(
                self,
                "Invalid Path",
                "Both database paths must include file names.",
            )
            return

        if history_path.resolve() == cache_path.resolve():
            QMessageBox.warning(
                self,
                "Invalid Paths",
                "History and Cache databases must use different paths.",
            )
            return

        try:
            self._validate_destination_path(
                history_path,
                "History database",
            )

            self._validate_destination_path(
                cache_path,
                "Cache database",
            )

        except (OSError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "Invalid Database Path",
                str(exc),
            )
            return

        history_mode = self.history_mode_combo.currentData()
        cache_mode = self.cache_mode_combo.currentData()

        if history_mode not in ("create", "copy", "move"):
            QMessageBox.warning(
                self,
                "Invalid Mode",
                "Invalid history database operation.",
            )
            return

        if cache_mode not in ("create", "copy", "move"):
            QMessageBox.warning(
                self,
                "Invalid Mode",
                "Invalid cache database operation.",
            )
            return

        if (
            history_mode == "copy"
            and history_path.resolve()
            == self._settings.history_database_path.resolve()
        ):
            QMessageBox.warning(
                self,
                "Invalid Copy Destination",
                "History database source and destination must be different.",
            )
            return

        if (
            cache_mode == "copy"
            and cache_path.resolve()
            == self._settings.cache_database_path.resolve()
        ):
            QMessageBox.warning(
                self,
                "Invalid Copy Destination",
                "Cache database source and destination must be different.",
            )
            return

        database_operations = [
            (
                self._settings.history_database_path,
                history_path,
                history_mode,
            ),
            (
                self._settings.cache_database_path,
                cache_path,
                cache_mode,
            ),
        ]

        created_destinations: list[Path] = []

        try:
            # Phase 1: Prepare database destinations.
            for source_path, destination_path, mode in database_operations:
                source = Path(source_path).expanduser().resolve()
                destination = destination_path.resolve()

                DatabaseManager.prepare_database(
                    source_path=source,
                    destination_path=destination,
                    mode=mode,
                )

                if mode in ("copy", "move") and source != destination:
                    created_destinations.append(destination)

            # Phase 2: Save settings.
            self._settings.save(
                history_database_path=history_path,
                cache_database_path=cache_path,
            )

        except Exception as exc:
            cleanup_errors = []

            for destination in created_destinations:
                try:
                    DatabaseManager.cleanup_database_files(
                        destination
                    )
                except OSError as cleanup_error:
                    cleanup_errors.append(str(cleanup_error))

            error_message = f"Could not save settings:\n{exc}"

            if cleanup_errors:
                error_message += (
                    "\n\nSome temporary files could not be removed:\n"
                    + "\n".join(cleanup_errors)
                )

            QMessageBox.critical(
                self,
                "Settings Error",
                error_message,
            )
            return

        # Phase 3: Delete source databases after settings are saved.
        move_errors = []

        for source_path, destination_path, mode in database_operations:
            source = Path(source_path).expanduser().resolve()
            destination = destination_path.resolve()

            if mode != "move" or source == destination:
                continue

            try:
                DatabaseManager.delete_database(source)

            except OSError as exc:
                move_errors.append(
                    f"{source}: {exc}"
                )

        self._update_history_status()
        self._update_cache_status()

        if move_errors:
            QMessageBox.warning(
                self,
                "Settings Saved with Warnings",
                (
                    "New database paths have been saved successfully, "
                    "but some original database files could not be removed.\n\n"
                    + "\n".join(move_errors)
                    + "\n\nThe destination databases are ready and the new settings "
                    + "have been saved. However, some source database files or "
                    + "sidecar files may still remain."
                    + "\nRestart the application to apply the changes."
                ),
            )
            return

        QMessageBox.information(
            self,
            "Settings Saved",
            (
                "Database paths have been saved successfully.\n\n"
                "Restart the application to apply the changes."
            ),
        )

    def _on_reset_clicked(self) -> None:

        if self._backtest_running:
            QMessageBox.warning(
                self,
                "Backtest Running",
                "Settings cannot be reset while a backtest is running.",
            )
            return

        answer = QMessageBox.question(
            self,
            "Reset Settings",
            (
                "Are you sure you want to reset database paths "
                "to their default locations?\n\n"
                "Existing database files will not be deleted."
            ),
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            self._settings.reset_to_default()

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Reset Error",
                f"Could not reset settings:\n{exc}",
            )
            return

        self._load_settings()

        QMessageBox.information(
            self,
            "Settings Reset",
            (
                "Database paths have been reset to their "
                "default locations.\n\n"
                "Restart the application to apply the changes."
            ),
        )

    def _open_history_folder(self) -> None:
        self._open_database_folder(
            self.history_path_input.text()
        )

    def _open_cache_folder(self) -> None:
        self._open_database_folder(
            self.cache_path_input.text()
        )

    def _open_database_folder(self, database_path: str) -> None:
        folder_path = Path(database_path).expanduser().parent

        if not folder_path.exists():
            QMessageBox.warning(
                self,
                "Folder Not Found",
                f"The database folder does not exist:\n{folder_path}",
            )
            return

        try:
            os.startfile(str(folder_path))

        except OSError as exc:
            QMessageBox.critical(
                self,
                "Could Not Open Folder",
                f"Failed to open database folder:\n{exc}",
            )

    def _get_database_record_count(
        self,
        database_path: Path,
        table_name: str,
    ) -> int | None:
        if not database_path.is_file():
            return None

        allowed_tables = {
            "backtest_history",
            "market_candles",
        }

        if table_name not in allowed_tables:
            raise ValueError("Unsupported database table.")

        database_uri = (
            database_path.resolve().as_uri()
            + "?mode=ro"
        )

        try:
            with closing(
                sqlite3.connect(database_uri, uri=True)
            ) as connection:
                result = connection.execute(
                    f"SELECT COUNT(*) FROM {table_name}"
                ).fetchone()

                return int(result[0]) if result is not None else 0

        except sqlite3.Error:
            return None

    def _update_history_status(self) -> None:
        database_path = self._settings.history_database_path

        if not database_path.is_file():
            self.history_status_label.setText(
                "Database Status: Not Created"
            )
            self.history_records_label.setText(
                "Stored Backtests: 0"
            )
            return

        record_count = self._get_database_record_count(
            database_path,
            "backtest_history",
        )

        if record_count is None:
            self.history_status_label.setText(
                "Database Status: Unavailable"
            )
            self.history_records_label.setText(
                "Stored Backtests: N/A"
            )
            return

        self.history_status_label.setText(
            "Database Status: Available"
        )
        self.history_records_label.setText(
            f"Stored Backtests: {record_count:,}"
        )

    def _update_cache_status(self) -> None:
        database_path = self._settings.cache_database_path

        if not database_path.is_file():
            self.cache_status_label.setText(
                "Database Status: Not Created"
            )
            self.cache_records_label.setText(
                "Cached Candles: 0"
            )
            return

        candle_count = self._get_database_record_count(
            database_path,
            "market_candles",
        )

        if candle_count is None:
            self.cache_status_label.setText(
                "Database Status: Unavailable"
            )
            self.cache_records_label.setText(
                "Cached Candles: N/A"
            )
            return

        self.cache_status_label.setText(
            "Database Status: Available"
        )
        self.cache_records_label.setText(
            f"Cached Candles: {candle_count:,}"
        )

    def set_backtest_running(self, is_running: bool) -> None:
        self._backtest_running = is_running
        self.setEnabled(not is_running)
