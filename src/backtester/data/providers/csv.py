
import csv
from datetime import datetime, timezone
from pathlib import Path

from backtester.data.models import Bar, MarketDataRequest
from backtester.data.providers.base import BaseDataProvider


class CSVDataProvider(BaseDataProvider):
    """Load historical market data from a CSV file."""

    TIMEFRAME_INTERVALS = {
        "1s": 1,
        "1m": 60,
        "3m": 180,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "2h": 7200,
        "4h": 14400,
        "6h": 21600,
        "8h": 28800,
        "12h": 43200,
        "1d": 86400,
        "3d": 259200,
        "1w": 604800,
    }

    REQUIRED_COLUMNS = {
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    }

    def __init__(self, file_path: str | Path) -> None:
        self._file_path = Path(file_path)

        if not self._file_path.exists():
            raise FileNotFoundError(
                f"CSV file not found: {self._file_path}"
            )

        if not self._file_path.is_file():
            raise ValueError(
                f"Path is not a file: {self._file_path}"
            )

        if self._file_path.suffix.lower() != ".csv":
            raise ValueError("File must have a .csv extension")

    def get_file_info(self, cancel_event=None) -> dict:
        total_rows = 0
        earliest_timestamp = None
        latest_timestamp = None

        with self._file_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError("CSV file is empty")

            missing_columns = (
                self.REQUIRED_COLUMNS - set(reader.fieldnames)
            )

            if missing_columns:
                raise ValueError(
                    f"Missing CSV columns: {sorted(missing_columns)}"
                )

            for row_number, row in enumerate(reader, start=2):

                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError(
                        "CSV information loading cancelled."
                    )

                try:
                    timestamp = datetime.fromisoformat(
                        row["timestamp"].strip().replace(
                            "Z", "+00:00"
                        )
                    )

                    if (
                        timestamp.tzinfo is None
                        or timestamp.utcoffset() is None
                    ):
                        raise ValueError(
                            "timestamp must be timezone-aware"
                        )

                    timestamp = timestamp.astimezone(timezone.utc)

                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"Invalid timestamp at CSV row {row_number}: {exc}"
                    ) from exc

                total_rows += 1

                if (
                    earliest_timestamp is None
                    or timestamp < earliest_timestamp
                ):
                    earliest_timestamp = timestamp

                if (
                    latest_timestamp is None
                    or timestamp > latest_timestamp
                ):
                    latest_timestamp = timestamp

        if total_rows == 0:
            raise ValueError("CSV file contains no data rows.")

        return {
            "total_rows": total_rows,
            "available_start": earliest_timestamp,
            "available_end": latest_timestamp,
        }

    def fetch(
        self,
        request: MarketDataRequest,
        progress_callback=None,
        cancel_event=None,
    ) -> list[Bar]:
        
        if not isinstance(request, MarketDataRequest):
            raise TypeError(
                "request must be a MarketDataRequest"
            )

        # Count CSV records without detecting the timeframe.
        with self._file_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)
            total_rows = sum(1 for _ in reader)

        processed_rows = 0

        if total_rows == 0:
            raise ValueError("CSV file contains no data rows.")
        
        if progress_callback is not None:
            progress_callback(0, total_rows)

        bars = []

        with self._file_path.open(
            "r",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError("CSV file is empty")

            missing_columns = (
                self.REQUIRED_COLUMNS - set(reader.fieldnames)
            )

            if missing_columns:
                raise ValueError(
                    f"Missing CSV columns: {sorted(missing_columns)}"
                )

            for row_number, row in enumerate(reader, start=2):

                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Backtest cancelled by user.")

                processed_rows += 1

                if (
                    progress_callback is not None
                    and (
                        processed_rows % 1000 == 0
                        or processed_rows == total_rows
                    )
                ):
                    progress_callback(
                        processed_rows,
                        total_rows,
                    )

                try:
                    timestamp = datetime.fromisoformat(
                        row["timestamp"].strip().replace(
                            "Z", "+00:00"
                        )
                    )

                    if (
                        timestamp.tzinfo is None
                        or timestamp.utcoffset() is None
                    ):
                        raise ValueError(
                            "timestamp must be timezone-aware"
                        )

                    timestamp = timestamp.astimezone(timezone.utc)

                    if not (
                        request.start_time
                        <= timestamp
                        < request.end_time
                    ):
                        continue

                    bar = Bar(
                        timestamp=timestamp,
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row["volume"]),
                    )

                    bars.append(bar)

                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"Invalid data at CSV row {row_number}: {exc}"
                    ) from exc

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Backtest cancelled by user.")

        bars.sort(key=lambda bar: bar.timestamp)

        timestamps = [bar.timestamp for bar in bars]

        if len(timestamps) != len(set(timestamps)):
            raise ValueError(
                "CSV file contains duplicate timestamps "
                "within the requested date range"
            )

        if not bars:
            raise ValueError(
                "No market data found in the requested date range"
            )

        return bars
