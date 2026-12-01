
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

from backtester.data.models import Bar

from contextlib import contextmanager
from typing import Generator


class MarketDataCache:

    def __init__(self, database_path: str | Path) -> None:
        self._database_path = Path(database_path)
        self._database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()

    @contextmanager
    def _get_connection(self) -> Generator[sqlite3.Connection, None, None]:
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

            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS market_candles (
                    exchange TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    timeframe TEXT NOT NULL,
                    timestamp INTEGER NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,

                    PRIMARY KEY (
                        exchange,
                        symbol,
                        timeframe,
                        timestamp
                    )
                )
                """
            )

    def save(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        bars: list,
    ) -> None:
        if not exchange or not symbol or not timeframe:
            raise ValueError(
                "Exchange, symbol, and timeframe must not be empty."
            )

        records = []

        for bar in bars:
            timestamp_ms = int(bar.timestamp.timestamp() * 1000)

            records.append(
                (
                    exchange,
                    symbol,
                    timeframe,
                    timestamp_ms,
                    bar.open,
                    bar.high,
                    bar.low,
                    bar.close,
                    bar.volume,
                )
            )

        if not records:
            return

        with self._get_connection() as connection:
            connection.executemany(
                """
                INSERT INTO market_candles (
                    exchange,
                    symbol,
                    timeframe,
                    timestamp,
                    open,
                    high,
                    low,
                    close,
                    volume
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

                ON CONFLICT (
                    exchange,
                    symbol,
                    timeframe,
                    timestamp
                )
                DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume
                """,
                records,
            )

    def load(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        start_time: datetime,
        end_time: datetime,
    ) -> list[Bar]:
        if not exchange or not symbol or not timeframe:
            raise ValueError(
                "Exchange, symbol, and timeframe must not be empty."
            )

        for name, value in (
            ("start_time", start_time),
            ("end_time", end_time),
        ):
            if (
                value.tzinfo is None
                or value.utcoffset() is None
            ):
                raise ValueError(
                    f"{name} must be timezone-aware."
                )

        if start_time >= end_time:
            raise ValueError(
                "start_time must be earlier than end_time."
            )

        start_timestamp = int(start_time.timestamp() * 1000)
        end_timestamp = int(end_time.timestamp() * 1000)

        with self._get_connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    timestamp,
                    open,
                    high,
                    low,
                    close,
                    volume
                FROM market_candles
                WHERE exchange = ?
                AND symbol = ?
                AND timeframe = ?
                AND timestamp >= ?
                AND timestamp < ?
                ORDER BY timestamp ASC
                """,
                (
                    exchange,
                    symbol,
                    timeframe,
                    start_timestamp,
                    end_timestamp,
                ),
            ).fetchall()

        return [
            Bar(
                timestamp=datetime.fromtimestamp(
                    row[0] / 1000,
                    tz=timezone.utc,
                ),
                open=row[1],
                high=row[2],
                low=row[3],
                close=row[4],
                volume=row[5],
            )
            for row in rows
        ]

    def delete(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        timestamps: set[int],
    ) -> None:
        if not timestamps:
            return

        with self._get_connection() as connection:
            connection.executemany(
                """
                DELETE FROM market_candles
                WHERE exchange = ?
                AND symbol = ?
                AND timeframe = ?
                AND timestamp = ?
                """,
                [
                    (exchange, symbol, timeframe, timestamp)
                    for timestamp in timestamps
                ],
            )

    def get_cached_timestamps(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        start_time: datetime,
        end_time: datetime,
    ) -> set[int]:
        if not exchange or not symbol or not timeframe:
            raise ValueError(
                "Exchange, symbol, and timeframe must not be empty."
            )

        for name, value in (
            ("start_time", start_time),
            ("end_time", end_time),
        ):
            if (
                value.tzinfo is None
                or value.utcoffset() is None
            ):
                raise ValueError(
                    f"{name} must be timezone-aware."
                )

        if start_time >= end_time:
            raise ValueError(
                "start_time must be earlier than end_time."
            )

        start_timestamp = int(start_time.timestamp() * 1000)
        end_timestamp = int(end_time.timestamp() * 1000)

        with self._get_connection() as connection:
            rows = connection.execute(
                """
                SELECT timestamp
                FROM market_candles
                WHERE exchange = ?
                AND symbol = ?
                AND timeframe = ?
                AND timestamp >= ?
                AND timestamp < ?
                """,
                (
                    exchange,
                    symbol,
                    timeframe,
                    start_timestamp,
                    end_timestamp,
                ),
            ).fetchall()

        return {row[0] for row in rows}

    def count(
        self,
        exchange: str | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
    ) -> int:
        filters = []
        parameters = []

        if exchange is not None:
            filters.append("exchange = ?")
            parameters.append(exchange)

        if symbol is not None:
            filters.append("symbol = ?")
            parameters.append(symbol)

        if timeframe is not None:
            filters.append("timeframe = ?")
            parameters.append(timeframe)

        query = "SELECT COUNT(*) FROM market_candles"

        if filters:
            query += " WHERE " + " AND ".join(filters)

        with self._get_connection() as connection:
            result = connection.execute(
                query,
                parameters,
            ).fetchone()

        return result[0]


