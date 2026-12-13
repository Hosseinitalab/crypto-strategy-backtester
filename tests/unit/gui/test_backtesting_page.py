from backtester.gui.pages.backtest_page import BacktestingPage
from backtester.persistence.history_store import BacktestHistoryStore
from backtester.portfolio.models import MarginMode


def create_backtesting_page(qtbot, tmp_path):
    history_store = BacktestHistoryStore(
        tmp_path / "backtest_history.db"
    )

    page = BacktestingPage(history_store)
    qtbot.addWidget(page)

    return page


def test_build_backtest_config_isolated_mode(qtbot, tmp_path):
    page = create_backtesting_page(qtbot, tmp_path)

    config = page._build_backtest_config()

    assert config.margin_mode == MarginMode.ISOLATED
    assert config.initial_cross_margin_allocation == 0.0

    assert config.maintenance_margin_rate == 0.005
    assert config.liquidation_fee_rate == 0.005

    assert config.withdrawal_policy == "conservative"
    assert config.withdrawal_safety_buffer_mode == "fixed"
    assert config.withdrawal_safety_buffer_value == 0.0


def test_build_backtest_config_cross_mode(qtbot, tmp_path):
    page = create_backtesting_page(qtbot, tmp_path)

    page.margin_mode_combo.setCurrentText("Cross")

    page.initial_cross_margin_allocation_spin.setValue(2500.0)

    page.withdrawal_policy_combo.setCurrentIndex(1)

    page.withdrawal_safety_buffer_mode_combo.setCurrentIndex(1)
    page.withdrawal_safety_buffer_value_spin.setValue(2.5)

    config = page._build_backtest_config()

    assert config.margin_mode == MarginMode.CROSS
    assert config.initial_cross_margin_allocation == 2500.0

    assert config.withdrawal_policy == "maintenance_only"
    assert config.withdrawal_safety_buffer_mode == "percentage"
    assert config.withdrawal_safety_buffer_value == 0.025


def test_initial_cross_margin_allocation_tracks_initial_balance(
    qtbot,
    tmp_path,
):
    page = create_backtesting_page(qtbot, tmp_path)

    page.initial_cross_margin_allocation_spin.setValue(8000.0)

    page.initial_balance_spin.setValue(5000.0)

    assert (
        page.initial_cross_margin_allocation_spin.maximum()
        == 5000.0
    )

    assert (
        page.initial_cross_margin_allocation_spin.value()
        == 5000.0
    )


def test_cross_margin_controls_follow_margin_mode(
    qtbot,
    tmp_path,
):
    page = create_backtesting_page(qtbot, tmp_path)

    cross_controls = [
        page.initial_cross_margin_allocation_spin,
        page.withdrawal_policy_combo,
        page.withdrawal_safety_buffer_mode_combo,
        page.withdrawal_safety_buffer_value_spin,
    ]

    # Isolated mode
    cross_rows = [
        page.initial_cross_margin_allocation_row,
        page.withdrawal_policy_row,
        page.withdrawal_safety_buffer_mode_row,
        page.withdrawal_safety_buffer_value_row,
    ]

    assert all(
        not page.risk_form_layout.isRowVisible(row)
        for row in cross_rows
    )

    # Cross mode
    page.margin_mode_combo.setCurrentText("Cross")

    assert all(
        page.risk_form_layout.isRowVisible(row)
        for row in cross_rows
    )

    # Back to Isolated mode
    page.margin_mode_combo.setCurrentText("Isolated")

    assert all(
        not page.risk_form_layout.isRowVisible(row)
        for row in cross_rows
    )


def test_withdrawal_safety_buffer_mode_updates_range_and_suffix(
    qtbot,
    tmp_path,
):
    page = create_backtesting_page(qtbot, tmp_path)

    spin = page.withdrawal_safety_buffer_value_spin

    # Fixed Amount
    assert spin.maximum() == 1_000_000_000.0
    assert spin.suffix() == ""

    # Percentage
    page.withdrawal_safety_buffer_mode_combo.setCurrentIndex(1)

    assert spin.maximum() == 99.99
    assert spin.suffix() == "%"

    # Back to Fixed Amount
    page.withdrawal_safety_buffer_mode_combo.setCurrentIndex(0)

    assert spin.maximum() == 1_000_000_000.0
    assert spin.suffix() == ""
