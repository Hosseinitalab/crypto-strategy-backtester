
import sqlite3

import pytest

from backtester.application.models import BacktestRunResult
from backtester.persistence.history_store import BacktestHistoryStore


def test_history_store_creates_database(tmp_path):
    database_path = tmp_path / "history.sqlite3"

    BacktestHistoryStore(database_path)

    assert database_path.exists()

    with sqlite3.connect(database_path) as connection:
        cursor = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            AND name = 'backtest_history'
            """
        )

        assert cursor.fetchone() is not None


def test_history_store_creates_parent_directories(tmp_path):
    database_path = (
        tmp_path
        / "nested"
        / "directory"
        / "history.sqlite3"
    )

    BacktestHistoryStore(database_path)

    assert database_path.exists()
    assert database_path.parent.exists()


def test_save_rejects_invalid_result(tmp_path):
    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    with pytest.raises(
        TypeError,
        match="result must be a BacktestRunResult",
    ):
        store.save("invalid result")


def test_save_stores_backtest_metadata(
    tmp_path,
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    result = BacktestRunResult(
        backtest=valid_backtest_result,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    store.save(result)

    with sqlite3.connect(store._database_path) as connection:
        row = connection.execute(
            """
            SELECT
                run_id,
                created_at,
                strategy_name,
                symbol,
                exchange,
                timeframe,
                data_start_time,
                data_end_time,
                total_return,
                payload
            FROM backtest_history
            """
        ).fetchone()

    assert row is not None

    metadata = result.backtest.metadata

    assert row[0] == metadata.run_id
    assert row[1] == metadata.created_at.isoformat()
    assert row[2] == metadata.strategy_name
    assert row[3] == metadata.market_data.symbol
    assert row[4] == metadata.market_data.exchange
    assert row[5] == metadata.market_data.timeframe
    assert row[6] == metadata.data_start_time.isoformat()
    assert row[7] == metadata.data_end_time.isoformat()
    assert row[8] == result.analytics.performance.total_return
    assert isinstance(row[9], str)
    assert row[9]


def test_save_rejects_duplicate_run_id(
    tmp_path,
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    result = BacktestRunResult(
        backtest=valid_backtest_result,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    store.save(result)

    with pytest.raises(sqlite3.IntegrityError):
        store.save(result)


def test_get_returns_saved_result(
    tmp_path,
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    original_result = BacktestRunResult(
        backtest=valid_backtest_result,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    store.save(original_result)

    restored_result = store.get(
        original_result.backtest.metadata.run_id
    )

    assert isinstance(restored_result, BacktestRunResult)
    assert restored_result == original_result


def test_get_returns_none_for_unknown_run_id(tmp_path):
    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    result = store.get("nonexistent-run-id")

    assert result is None


@pytest.mark.parametrize(
    ("run_id", "expected_exception", "error_message"),
    [
        (123, TypeError, "run_id must be a string"),
        ("", ValueError, "run_id cannot be empty"),
        ("   ", ValueError, "run_id cannot be empty"),
    ],
)
def test_get_rejects_invalid_run_id(
    tmp_path,
    run_id,
    expected_exception,
    error_message,
):
    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    with pytest.raises(
        expected_exception,
        match=error_message,
    ):
        store.get(run_id)


def test_get_all_returns_empty_list_when_history_is_empty(tmp_path):
    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    assert store.get_all() == []


def test_get_all_returns_saved_runs(
    tmp_path,
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    result = BacktestRunResult(
        backtest=valid_backtest_result,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    store.save(result)

    history = store.get_all()

    assert len(history) == 1

    item = history[0]
    metadata = result.backtest.metadata

    assert item["run_id"] == metadata.run_id
    assert item["strategy_name"] == metadata.strategy_name
    assert item["symbol"] == metadata.market_data.symbol
    assert item["exchange"] == metadata.market_data.exchange
    assert item["timeframe"] == metadata.market_data.timeframe
    assert item["total_return"] == result.analytics.performance.total_return


def test_get_all_returns_runs_in_descending_order(
    tmp_path,
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    from dataclasses import replace
    from datetime import timedelta

    original_metadata = valid_backtest_result.metadata

    first_backtest = replace(
        valid_backtest_result,
        metadata=replace(
            original_metadata,
            run_id="run-1",
            created_at=original_metadata.created_at,
        ),
    )

    second_backtest = replace(
        valid_backtest_result,
        metadata=replace(
            original_metadata,
            run_id="run-2",
            created_at=original_metadata.created_at + timedelta(seconds=1),
        ),
    )

    first_result = BacktestRunResult(
        backtest=first_backtest,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    second_result = BacktestRunResult(
        backtest=second_backtest,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    store.save(first_result)
    store.save(second_result)

    history = store.get_all()

    assert [item["run_id"] for item in history] == [
        "run-2",
        "run-1",
    ]


def test_delete_removes_existing_run(
    tmp_path,
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    result = BacktestRunResult(
        backtest=valid_backtest_result,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    store.save(result)

    run_id = result.backtest.metadata.run_id

    deleted = store.delete(run_id)

    assert deleted is True
    assert store.get(run_id) is None
    assert store.get_all() == []


def test_delete_returns_false_for_unknown_run_id(tmp_path):
    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    assert store.delete("unknown-run-id") is False


@pytest.mark.parametrize(
    ("run_id", "expected_exception", "error_message"),
    [
        (123, TypeError, "run_id must be a string"),
        ("", ValueError, "run_id cannot be empty"),
        ("   ", ValueError, "run_id cannot be empty"),
    ],
)
def test_delete_rejects_invalid_run_id(
    tmp_path,
    run_id,
    expected_exception,
    error_message,
):
    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    with pytest.raises(
        expected_exception,
        match=error_message,
    ):
        store.delete(run_id)


def test_count_returns_zero_for_empty_history(tmp_path):
    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    assert store.count() == 0


def test_count_returns_number_of_saved_runs(
    tmp_path,
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    from dataclasses import replace

    original_metadata = valid_backtest_result.metadata

    first_backtest = replace(
        valid_backtest_result,
        metadata=replace(
            original_metadata,
            run_id="run-1",
        ),
    )

    second_backtest = replace(
        valid_backtest_result,
        metadata=replace(
            original_metadata,
            run_id="run-2",
        ),
    )

    first_result = BacktestRunResult(
        backtest=first_backtest,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    second_result = BacktestRunResult(
        backtest=second_backtest,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    store.save(first_result)
    store.save(second_result)

    assert store.count() == 2


def test_clear_returns_zero_for_empty_history(tmp_path):
    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    assert store.clear() == 0
    assert store.count() == 0


def test_clear_removes_all_saved_runs(
    tmp_path,
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    from dataclasses import replace

    original_metadata = valid_backtest_result.metadata

    first_backtest = replace(
        valid_backtest_result,
        metadata=replace(
            original_metadata,
            run_id="run-1",
        ),
    )

    second_backtest = replace(
        valid_backtest_result,
        metadata=replace(
            original_metadata,
            run_id="run-2",
        ),
    )

    first_result = BacktestRunResult(
        backtest=first_backtest,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    second_result = BacktestRunResult(
        backtest=second_backtest,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    store = BacktestHistoryStore(
        tmp_path / "history.sqlite3"
    )

    store.save(first_result)
    store.save(second_result)

    deleted_count = store.clear()

    assert deleted_count == 2
    assert store.count() == 0
    assert store.get_all() == []
