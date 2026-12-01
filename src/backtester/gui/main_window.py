from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from backtester.gui.pages.backtest_page import BacktestingPage
from backtester.gui.pages.comparison_page import ComparisonPage
from backtester.gui.pages.dashboard_page import DashboardPage
from backtester.gui.pages.history_page import HistoryPage
from backtester.gui.pages.results_page import ResultsPage

from backtester.application.models import BacktestRunResult
from backtester.persistence.history_store import BacktestHistoryStore



class MainWindow(QMainWindow):

    def __init__(self) -> None:
        super().__init__()

        self.setWindowTitle("Digital Currency Backtester")

        screen = QApplication.primaryScreen()
        available_geometry = screen.availableGeometry()

        window_width = min(
            1500,
            int(available_geometry.width() * 0.9),
        )

        window_height = min(
            950,
            int(available_geometry.height() * 0.9),
        )

        self.resize(window_width, window_height)

        self.setMinimumSize(
            min(1200, window_width),
            min(750, window_height),
        )

        # Center the window on the screen
        frame_geometry = self.frameGeometry()
        frame_geometry.moveCenter(available_geometry.center())
        self.move(frame_geometry.topLeft())

        history_path = (
            Path.home()
            / ".digital_currency"
            / "history"
            / "backtest_history.sqlite3"
        )

        self._history_store = BacktestHistoryStore(history_path)

        self._setup_ui()
        self._connect_signals()
        self._load_stylesheet()

    def _setup_ui(self) -> None:
        central_widget = QWidget()
        main_layout = QHBoxLayout(central_widget)

        self.sidebar = QListWidget()
        self.sidebar.setFixedWidth(220)

        # Main Content
        self.pages = QStackedWidget()

        self.content_title = QLabel("Dashboard")
        self.content_title.setObjectName("contentTitle")

        content_layout = QVBoxLayout()
        content_layout.addWidget(self.content_title)
        content_layout.addWidget(self.pages)

        content_widget = QWidget()
        content_widget.setLayout(content_layout)

        self._add_navigation_items()
        self._add_pages()

        main_layout.addWidget(self.sidebar, stretch=0)
        main_layout.addWidget(content_widget, stretch=1)

        self.setCentralWidget(central_widget)

    def _add_navigation_items(self) -> None:
        navigation_items = [
            "Dashboard",
            "Market Data",
            "Strategies",
            "Backtesting",
            "Results",
            "History",
            "Comparison",
        ]

        self.sidebar.addItems(navigation_items)

    def _add_pages(self) -> None:

        self.dashboard_page = DashboardPage()

        self.backtest_page = BacktestingPage(
            history_store=self._history_store
        )

        self.history_page = HistoryPage(
            history_store=self._history_store
        )

        self.results_page = ResultsPage()
        self.comparison_page = ComparisonPage(
            history_store=self._history_store
        )

        self.pages.addWidget(self.dashboard_page)
        self.pages.addWidget(QWidget())  # Market Data
        self.pages.addWidget(QWidget())  # Strategies
        self.pages.addWidget(self.backtest_page)
        self.pages.addWidget(self.results_page)
        self.pages.addWidget(self.history_page)
        self.pages.addWidget(self.comparison_page) #Comparison

        self.sidebar.setCurrentRow(0)

    def _connect_signals(self) -> None:
        self.sidebar.currentRowChanged.connect(
            self._on_navigation_changed
        )

        self.backtest_page.backtest_completed.connect(
            self._on_backtest_completed
        )

        self.history_page.run_selected.connect(
            self._on_history_run_selected
        )

        self.history_page.history_changed.connect(
            self._on_history_changed
        )

    def _load_stylesheet(self) -> None:
        stylesheet_path = (
            Path(__file__).parent / "styles" / "main.qss"
        )

        with stylesheet_path.open("r", encoding="utf-8") as file:
            self.setStyleSheet(file.read())

    def _on_navigation_changed(self, index: int) -> None:
        self.pages.setCurrentIndex(index)

        page_title = self.sidebar.item(index).text()
        self.content_title.setText(page_title)

    def _on_backtest_completed(
        self,
        result: BacktestRunResult,
    ) -> None:

        self.dashboard_page.update_from_result(result)
        self.results_page.update_from_result(result)
        self.history_page.load_history()
        self.comparison_page.load_history()

    def _on_history_run_selected(
        self,
        result: BacktestRunResult,
    ) -> None:
        self.results_page.update_from_result(result)

        results_index = self.pages.indexOf(
            self.results_page
        )

        self.sidebar.setCurrentRow(results_index)

    def _on_history_changed(self) -> None:
        self.history_page.load_history()
        self.comparison_page.load_history()

