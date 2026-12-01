from backtester.application.models import BacktestRunResult
from PyQt6.QtWidgets import (
    QGridLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class DashboardPage(QWidget):

    def __init__(self) -> None:
        super().__init__()

        self._setup_ui()

    def _setup_ui(self) -> None:
        main_layout = QVBoxLayout(self)

        title = QLabel("Overview")
        title.setObjectName("pageTitle")

        main_layout.addWidget(title)

        stats_layout = QGridLayout()

        self.initial_capital_card = self._create_stat_card(
            "Initial Capital",
            "$0.00",
        )

        self.total_return_card = self._create_stat_card(
            "Total Return",
            "0.00%",
        )

        self.win_rate_card = self._create_stat_card(
            "Win Rate",
            "0.00%",
        )

        self.max_drawdown_card = self._create_stat_card(
            "Max Drawdown",
            "0.00%",
        )

        cards = [
            self.initial_capital_card,
            self.total_return_card,
            self.win_rate_card,
            self.max_drawdown_card,
        ]

        for index, card in enumerate(cards):
            row = index // 2
            column = index % 2

            stats_layout.addWidget(card, row, column)

        main_layout.addLayout(stats_layout)
        main_layout.addStretch()

    def _create_stat_card(
        self,
        title: str,
        value: str,
    ) -> QLabel:
        card = QLabel(f"{title}\n{value}")
        card.setObjectName("statCard")
        card.setMinimumHeight(110)

        return card

    def update_statistics(
        self,
        initial_capital: float,
        total_return: float,
        win_rate: float,
        max_drawdown: float,
    ) -> None:
        self.initial_capital_card.setText(
            f"Initial Capital\n${initial_capital:,.2f}"
        )

        self.total_return_card.setText(
            f"Total Return\n{total_return:.2f}%"
        )

        self.win_rate_card.setText(
            f"Win Rate\n{win_rate:.2f}%"
        )

        self.max_drawdown_card.setText(
            f"Max Drawdown\n{max_drawdown:.2f}%"
        )

    def update_from_result(self, result: BacktestRunResult) -> None:
        analytics = result.analytics

        self.update_statistics(
            initial_capital=analytics.performance.initial_balance,
            total_return=analytics.performance.total_return * 100,
            win_rate=analytics.trades.win_rate * 100,
            max_drawdown=analytics.risk.max_drawdown * 100,
        )
