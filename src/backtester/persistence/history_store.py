
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from typing import Generator

from backtester.application.models import BacktestRunResult
from backtester.persistence.json_codec import encode_backtest_run_result

from backtester.persistence.json_codec import (
    encode_backtest_run_result,
    decode_backtest_run_result,
)


class BacktestHistoryStore:
    """Persist and retrieve backtest results using SQLite."""

    def __init__(self, database_path: str | Path):
        self._database_path = Path(database_path)
        self._database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()

    @contextmanager
    def _get_connection(
        self,
    ) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self._database_path)

        try:
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
            connection.commit()

        except Exception:
            connection.rollback()
            raise

        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self._get_connection() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS backtest_history (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    strategy_name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    data_start_time TEXT NOT NULL,
                    data_end_time TEXT NOT NULL,
                    total_return REAL NOT NULL,
                    payload TEXT NOT NULL
                )
            """)

    def save(self, result: BacktestRunResult) -> None:
        """Save a complete backtest result."""

        if not isinstance(result, BacktestRunResult):
            raise TypeError(
                "result must be a BacktestRunResult"
            )

        backtest = result.backtest
        metadata = backtest.metadata
        market_data = metadata.market_data

        payload = encode_backtest_run_result(result)

        with self._get_connection() as connection:
            connection.execute(
                """
                INSERT INTO backtest_history (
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
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metadata.run_id,
                    metadata.created_at.isoformat(),
                    metadata.strategy_name,
                    market_data.symbol,
                    market_data.exchange,
                    market_data.timeframe,
                    metadata.data_start_time.isoformat(),
                    metadata.data_end_time.isoformat(),
                    result.analytics.performance.total_return,
                    payload,
                ),
            )

    def get(self, run_id: str) -> BacktestRunResult | None:
        """Retrieve a backtest result by its run ID."""

        if not isinstance(run_id, str):
            raise TypeError("run_id must be a string")

        if not run_id.strip():
            raise ValueError("run_id cannot be empty")

        with self._get_connection() as connection:
            cursor = connection.execute(
                """
                SELECT payload
                FROM backtest_history
                WHERE run_id = ?
                """,
                (run_id,),
            )

            row = cursor.fetchone()

        if row is None:
            return None

        return decode_backtest_run_result(row[0])

    def get_all(self) -> list[dict[str, object]]:
        """Return metadata for all saved backtest runs."""

        with self._get_connection() as connection:
            cursor = connection.execute(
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
                    total_return
                FROM backtest_history
                ORDER BY created_at DESC
                """
            )

            rows = cursor.fetchall()

        columns = (
            "run_id",
            "created_at",
            "strategy_name",
            "symbol",
            "exchange",
            "timeframe",
            "data_start_time",
            "data_end_time",
            "total_return",
        )

        return [
            dict(zip(columns, row))
            for row in rows
        ]

    def delete(self, run_id: str) -> bool:
        """Delete a backtest run by its ID."""

        if not isinstance(run_id, str):
            raise TypeError("run_id must be a string")

        if not run_id.strip():
            raise ValueError("run_id cannot be empty")

        with self._get_connection() as connection:
            cursor = connection.execute(
                """
                DELETE FROM backtest_history
                WHERE run_id = ?
                """,
                (run_id,),
            )

            return cursor.rowcount > 0

    def count(self) -> int:
        """Return the number of saved backtest runs."""

        with self._get_connection() as connection:
            cursor = connection.execute(
                """
                SELECT COUNT(*)
                FROM backtest_history
                """
            )

            return cursor.fetchone()[0]

    def clear(self) -> int:
        """Delete all saved backtest runs and return the number deleted."""

        with self._get_connection() as connection:
            cursor = connection.execute(
                """
                DELETE FROM backtest_history
                """
            )

            return cursor.rowcount
        