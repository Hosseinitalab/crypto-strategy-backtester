from binance.exceptions import (
    BinanceAPIException,
    BinanceRequestException
)
from requests.exceptions import Timeout, ConnectionError
from binance.client import Client

from settings import *
from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import time

from threading import Lock
from math import isfinite, isclose
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from numbers import Real, Integral


@dataclass
class Position:

    side: PositionSide
    entry_price: float
    size: float
    margin: float
    entry_commission: float
    leverage: float = 1.0
    maintenance_margin_rate: float = 0.005
    liquidation_fee_rate: float = 0.005
    exit_commission_rate: float = 0.001

    def __post_init__(self):

        if not isinstance(self.side, PositionSide):
            raise TypeError("side must be a PositionSide")

        numeric_fields = (
            self.entry_price,
            self.size,
            self.margin,
            self.entry_commission,
            self.leverage,
            self.maintenance_margin_rate,
            self.liquidation_fee_rate,
            self.exit_commission_rate,
        )

        if not all(
            isinstance(value, Real) and not isinstance(value, bool)
            for value in numeric_fields
        ):
            raise TypeError("All numeric fields must be real numbers")

        if not all(
            isfinite(value) and value > 0
            for value in (
                self.entry_price,
                self.size,
                self.margin,
            )
        ):
            raise ValueError(
                "entry_price, size and margin must be finite and greater than zero"
            )

        if not isfinite(self.entry_commission) or self.entry_commission < 0:
            raise ValueError(
                "entry_commission must be finite and non-negative"
            )

        if not isfinite(self.leverage) or self.leverage < 1:
            raise ValueError("leverage must be finite and >= 1")

        actual_leverage = (self.size * self.entry_price) / self.margin

        if not isclose(
            self.leverage,
            actual_leverage,
            rel_tol=1e-9,
            abs_tol=1e-9
        ):
            raise ValueError(
                "leverage does not match the position's actual leverage"
            )

        if not isfinite(self.maintenance_margin_rate) or not 0 <= self.maintenance_margin_rate < 1:
            raise ValueError("maintenance_margin_rate must be between 0 and 1")

        if not isfinite(self.liquidation_fee_rate) or not 0 <= self.liquidation_fee_rate < 1:
            raise ValueError("liquidation_fee_rate must be between 0 and 1")

        if (
            not isfinite(self.exit_commission_rate)
            or not 0 <= self.exit_commission_rate < 1
        ):
            raise ValueError(
                "exit_commission_rate must be between 0 and 1"
            )

        if (
            self.maintenance_margin_rate
            + self.liquidation_fee_rate
            + self.exit_commission_rate >= 1
        ):
            raise ValueError(
                "maintenance_margin_rate + liquidation_fee_rate "
                "+ exit_commission_rate must be less than 1"
            )

    @staticmethod
    def _validate_price(price: float):

        if (
            isinstance(price, bool)
            or not isinstance(price, Real)
        ):
            raise TypeError("price must be a real number")

        if not isfinite(price) or price <= 0:
            raise ValueError(
                "price must be finite and greater than zero"
            )
        
    def unrealized_pnl(self, price: float) -> float:
        self._validate_price(price)
        pnl = (
            self.size * (price - self.entry_price)
            if self.side == PositionSide.LONG
            else self.size * (self.entry_price - price)
        )

        if not isfinite(pnl):
            raise ArithmeticError("Calculated PnL is not finite")

        return pnl

    def gross_pnl(self, exit_price: float) -> float:
        return self.unrealized_pnl(exit_price)

    @property
    def notional_value(self) -> float:
        return self.size * self.entry_price

    @property
    def liquidation_price(self):

        entry_value = self.notional_value
        margin = self.margin
        maintenance_rate = self.maintenance_margin_rate

        if self.side == PositionSide.LONG:
            denominator = 1 - maintenance_rate
            price = (entry_value - margin) / (self.size * denominator)

        else:
            denominator = 1 + maintenance_rate
            price = (entry_value + margin) / (self.size * denominator)

        if not isfinite(price) or price < 0:
            raise ArithmeticError("Invalid liquidation price")

        return price

@dataclass
class TradeResult:

    exit_price: float
    gross_pnl: float
    entry_commission: float
    exit_commission: float
    net_pnl: float
    trade_return: float
    account_impact: float
    reason: ExitReason
    liquidation_fee: float = 0.0

    def __post_init__(self):

        if not isinstance(self.reason, ExitReason):
            raise TypeError("reason must be an ExitReason")

        numeric_fields = (
            self.exit_price,
            self.gross_pnl,
            self.entry_commission,
            self.exit_commission,
            self.net_pnl,
            self.trade_return,
            self.account_impact,
            self.liquidation_fee,
        )

        if not all(
            isinstance(value, Real) and not isinstance(value, bool)
            for value in numeric_fields
        ):
            raise TypeError("All TradeResult numeric fields must be real numbers")

        if not isfinite(self.exit_price) or self.exit_price <= 0:
            raise ValueError("exit_price must be finite and greater than zero")

        if not all(
            isfinite(value)
            for value in (
                self.gross_pnl,
                self.net_pnl,
                self.trade_return,
                self.account_impact,
            )
        ):
            raise ValueError("PnL and return values must be finite")

        if not all(
            isfinite(value) and value >= 0
            for value in (
                self.entry_commission,
                self.exit_commission,
                self.liquidation_fee,
            )
        ):
            raise ValueError("Fees must be finite and non-negative")
        
        if not isclose(
            self.net_pnl,
            (
                self.gross_pnl
                - self.entry_commission
                - self.exit_commission
                - self.liquidation_fee
            ),
            rel_tol=1e-9,
            abs_tol=1e-9
        ):
            raise ValueError("net_pnl does not match gross_pnl and fees")


class ConnectBinance:

    _TIMEFRAMES = {
        "1s": Client.KLINE_INTERVAL_1SECOND,
    
        "1min": Client.KLINE_INTERVAL_1MINUTE,
        "3min": Client.KLINE_INTERVAL_3MINUTE,
        "5min": Client.KLINE_INTERVAL_5MINUTE,
        "15min": Client.KLINE_INTERVAL_15MINUTE,
        "30min": Client.KLINE_INTERVAL_30MINUTE,
    
        "1h": Client.KLINE_INTERVAL_1HOUR,
        "2h": Client.KLINE_INTERVAL_2HOUR,
        "4h": Client.KLINE_INTERVAL_4HOUR,
        "6h": Client.KLINE_INTERVAL_6HOUR,
        "8h": Client.KLINE_INTERVAL_8HOUR,
    
        "1d": Client.KLINE_INTERVAL_1DAY,
        "3d": Client.KLINE_INTERVAL_3DAY,
    
        "1w": Client.KLINE_INTERVAL_1WEEK,
        "1m": Client.KLINE_INTERVAL_1MONTH,
    }

    _TIMEFRAME_DELTAS = {
        "1s": pd.Timedelta(seconds=1),
        "1min": pd.Timedelta(minutes=1),
        "3min": pd.Timedelta(minutes=3),
        "5min": pd.Timedelta(minutes=5),
        "15min": pd.Timedelta(minutes=15),
        "30min": pd.Timedelta(minutes=30),
        "1h": pd.Timedelta(hours=1),
        "2h": pd.Timedelta(hours=2),
        "4h": pd.Timedelta(hours=4),
        "6h": pd.Timedelta(hours=6),
        "8h": pd.Timedelta(hours=8),
        "1d": pd.Timedelta(days=1),
        "3d": pd.Timedelta(days=3),
        "1w": pd.Timedelta(weeks=1),
    }

    _SYMBOL_CACHE = {}
    _SYMBOL_LOCKS = {}
    _SYMBOL_CACHE_TTL = 3600  # 1 hour
    _SYMBOL_CACHE_LOCK = Lock()

    _KLINE_REQUEST_DELAY = 0.1
    _KLINE_REQUEST_SAFETY_MARGIN = 0.02
    _KLINE_REQUEST_LOCK = Lock()

    _LAST_KLINE_REQUEST_TIME = None

    _MAX_RETRY_DELAY = 60
    
    def __init__(self, currency: str = "BTCUSDT", start_time: str = "2024-01-01", stop_time: str = "2025-01-01", timeframe: str = "1h", warmup_candles: int = 250):

        print("🔄️ Downloading Data from Binance ...")

        self._ready = False
        self._currency = currency
        self._start_time = start_time
        self._stop_time = stop_time
        self.data = None
        self.indicator_data = None
        self._warmup_candles = warmup_candles
        self._requested_start = None
        self._requested_stop = None
        self._client_lock = Lock()

        # Step 1: Validate input parameters.
        if not self._validate_request_parameters():
            return

        # Step 2: Validate timeframe.
        if not self._check_timeframe(timeframe):
            return

        try:

            # Step 3: Validate trading symbol.
            if not self._validate_symbol():
                return

            # Step 4: Download and process data.
            if not self._get_data():
                return

            self._modify_columns()

            if not self._validate_data():
                self._ready = False
                return

            if not self._remove_incomplete_candle():
                self._ready = False
                return

            if not self._validate_data():
                self._ready = False
                return

            # Step 5: Check missing candles.
            missing_candles = self._find_missing_candles()

            if not missing_candles.empty:
                print(
                    f"⚠️ WARNING: Found {len(missing_candles)} "
                    "time gaps in the dataset."
                )
                print(missing_candles)

            self._ready = True
            print("✅ Data downloaded successfully.")

        except Exception as error:
            self._ready = False

            print(
                f"❌ ERROR: Failed to initialize, download "
                f"or process data: {error}"
            )

    def _get_data(self):

        klines = self._fetch_klines()

        if not klines:
            print("❌ ERROR: Binance returned no data")
            return False

        columns = [
            "Open Time",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "Close Time",
            "Quote Asset Volume",
            "Number of Trades",
            "Taker Buy Base Asset Volume",
            "Taker Buy Quote Asset Volume",
            "Ignore"
        ]

        self.data = pd.DataFrame(klines, columns=columns)

        return True

    def _modify_columns(self):

        self.data["Open Time"] = pd.to_numeric(self.data["Open Time"], errors="coerce")
        self.data["Close Time"] = pd.to_numeric(self.data["Close Time"], errors="coerce")
            
        self.data["Date"] = pd.to_datetime(self.data["Open Time"], unit="ms", utc=True)
        self.data.index = self.data["Date"]
        self.data.index.name = "Date"

        for column in ("Open", "High", "Low", "Close", "Volume"):
            self.data[column] = pd.to_numeric(
                self.data[column],
                errors="coerce"
            )

    def _check_timeframe(self, timeframe):
        if timeframe not in ConnectBinance._TIMEFRAMES:
            print("❌ ERROR: timeframe is not supported")
            return False

        self._timeframe_label = timeframe
        self._timeframe = ConnectBinance._TIMEFRAMES[timeframe]
        return True

    def _find_missing_candles(self):

        if self.data is None or len(self.data) < 2:
            return pd.DataFrame()

        timestamps = self.data.index
        gaps = []

        for i in range(1, len(timestamps)):

            previous_time = timestamps[i - 1]
            current_time = timestamps[i]

            if self._timeframe_label == "1m":
                expected_time = previous_time + pd.DateOffset(months=1)
            else:
                expected_time = previous_time + self.timeframe_delta

            if current_time != expected_time:

                gaps.append({
                    "Previous Candle": previous_time,
                    "Next Candle": current_time,
                    "Expected Candle": expected_time,
                    "Actual Gap": current_time - previous_time
                })

        return pd.DataFrame(gaps)

    def _validate_data(self):

        if self.data is None or self.data.empty:
            print("❌ ERROR: No data was received from Binance")
            return False

        if not isinstance(self.data.index, pd.DatetimeIndex):
            print("❌ ERROR: DataFrame index must be a DatetimeIndex")
            return False

        if self.data.index.tz is None or str(self.data.index.tz) != "UTC":
            print("❌ ERROR: DataFrame index must use UTC timezone")
            return False

        required_columns = [
            "Open Time",
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "Close Time"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in self.data.columns
        ]

        if missing_columns:
            print(f"❌ ERROR: Missing required columns: {missing_columns}")
            return False

        if not np.isfinite(self.data[required_columns].to_numpy()).all():
            print("❌ ERROR: Data contains infinite values")
            return False

        if (self.data[["Open", "High", "Low", "Close"]] <= 0).any().any():
            print("❌ ERROR: OHLC prices must be positive")
            return False

        if self.data.index.has_duplicates:
            print("❌ ERROR: Duplicate timestamps detected")
            return False

        if not self.data.index.is_monotonic_increasing:
            print("❌ ERROR: Data is not sorted by time")
            return False

        if not self._validate_timestamps():
            return False

        if not self._validate_ohlc():
            return False

        if self.indicator_data is None:
            self.indicator_data = self.data.copy()

        return True

    def _validate_ohlc(self):

        invalid_high = self.data["High"] < self.data[["Open", "Close"]].max(axis=1)

        invalid_low = self.data["Low"] > self.data[["Open", "Close"]].min(axis=1)

        invalid_range = self.data["High"] < self.data["Low"]

        invalid_volume = self.data["Volume"] < 0

        invalid_rows = (invalid_high | invalid_low | invalid_range | invalid_volume)

        if invalid_rows.any():
            print(f"❌ ERROR: Found {invalid_rows.sum()} invalid OHLCV rows")
            return False

        return True

    def _validate_timestamps(self):

        open_time = self.data["Open Time"]
        close_time = self.data["Close Time"]

        # Check missing or non-finite timestamps
        if open_time.isna().any() or close_time.isna().any():
            print("❌ ERROR: Invalid timestamp values")
            return False

        if not np.isfinite(open_time).all() or not np.isfinite(close_time).all():
            print("❌ ERROR: Non-finite timestamp values")
            return False

        # Check that timestamps are integer milliseconds
        if ((open_time % 1 != 0).any() or (close_time % 1 != 0).any()):
            print("❌ ERROR: Timestamps must be integer milliseconds")
            return False

        # Check Open Time against the DataFrame index
        expected_open_time = self.data.index.asi8 // 1_000_000

        if not np.array_equal(
            open_time.to_numpy(dtype=np.int64),
            expected_open_time
        ):
            print("❌ ERROR: Open Time does not match DataFrame index")
            return False

        # Calculate expected Close Time
        if self._timeframe_label == "1m":
            expected_close_time = (
                self.data.index + pd.DateOffset(months=1)
                - pd.Timedelta(milliseconds=1)
            )
        else:
            expected_close_time = (
                self.data.index + self.timeframe_delta
                - pd.Timedelta(milliseconds=1)
            )

        expected_close_time = expected_close_time.asi8 // 1_000_000

        if not np.array_equal(
            close_time.to_numpy(dtype=np.int64),
            expected_close_time
        ):
            print("❌ ERROR: Invalid Close Time values")
            return False

        return True

    def _validate_request_parameters(self):

        if (
            isinstance(self._warmup_candles, bool)
            or not isinstance(self._warmup_candles, Integral)
            or self._warmup_candles < 0
        ):
            print("❌ ERROR: warmup_candles must be a non-negative integer")
            return False

        if not isinstance(self._currency, str):
            print("❌ ERROR: Currency must be a string")
            return False

        self._currency = self._currency.strip().upper()

        if not self._currency.isalnum():
            print("❌ ERROR: Invalid currency symbol")
            return False

        if not isinstance(self._start_time, (str, pd.Timestamp)):
            print("❌ ERROR: start_time must be a string or Timestamp")
            return False

        if not isinstance(self._stop_time, (str, pd.Timestamp)):
            print("❌ ERROR: stop_time must be a string or Timestamp")
            return False

        try:
            start_time = pd.to_datetime(self._start_time, utc=True)
            stop_time = pd.to_datetime(self._stop_time, utc=True)

        except (ValueError, TypeError, OverflowError):
            print("❌ ERROR: Invalid start_time or stop_time")
            return False

        if pd.isna(start_time) or pd.isna(stop_time):
            print("❌ ERROR: Invalid start_time or stop_time")
            return False

        if start_time >= stop_time:
            print("❌ ERROR: start_time must be earlier than stop_time")
            return False

        self._requested_start = start_time
        self._requested_stop = stop_time

        return True

    def _validate_symbol(self):

        # Register this thread as a user of the symbol lock.
        with self._SYMBOL_CACHE_LOCK:

            lock_entry = self._SYMBOL_LOCKS.get(self._currency)

            if lock_entry is None:

                lock_entry = {
                    "lock": Lock(),
                    "users": 0
                }

                self._SYMBOL_LOCKS[self._currency] = lock_entry

            lock_entry["users"] += 1

        try:

            with lock_entry["lock"]:

                current_time = time.monotonic()

                with self._SYMBOL_CACHE_LOCK:

                    cached_data = self._SYMBOL_CACHE.get(self._currency)

                    if cached_data is not None:

                        exchange_info, cached_time = cached_data

                        if current_time - cached_time < self._SYMBOL_CACHE_TTL:

                            print(
                                f"ℹ️ Using cached information for {self._currency}"
                            )

                        else:
                            self._SYMBOL_CACHE.pop(self._currency, None)
                            cached_data = None

                if cached_data is None:

                    try:
                        exchange_info = self._get_client().get_symbol_info(
                            self._currency
                        )

                    except (
                        BinanceAPIException,
                        BinanceRequestException,
                        Timeout,
                        ConnectionError
                    ) as error:

                        print(f"❌ ERROR: Failed to validate symbol: {error}")
                        return False

                    if exchange_info is None:

                        print(
                            f"❌ ERROR: Symbol '{self._currency}' "
                            "does not exist on Binance."
                        )
                        return False

                    if (
                        not isinstance(exchange_info, dict)
                        or not isinstance(exchange_info.get("status"), str)
                        or not exchange_info["status"]
                    ):
                        print(
                            "❌ ERROR: Invalid symbol information received from Binance"
                        )
                        return False

                    with self._SYMBOL_CACHE_LOCK:

                        self._SYMBOL_CACHE[self._currency] = (
                            exchange_info,
                            time.monotonic()
                        )

                if exchange_info["status"] != "TRADING":

                    print(
                        f"❌ ERROR: Symbol '{self._currency}' "
                        f"is not available for trading "
                        f"(status: {exchange_info['status']})."
                    )

                    return False

                return True

        finally:

            # Unregister this thread.
            with self._SYMBOL_CACHE_LOCK:

                lock_entry["users"] -= 1

                if lock_entry["users"] == 0:

                    if self._SYMBOL_LOCKS.get(self._currency) is lock_entry:
                        del self._SYMBOL_LOCKS[self._currency]

    def _remove_incomplete_candle(self):

        if self.indicator_data is None or self.indicator_data.empty:
            print("❌ ERROR: No indicator data available")
            return False

        now_ms = int(pd.Timestamp.now(tz="UTC").timestamp() * 1000)

        incomplete = self.indicator_data["Close Time"] >= now_ms

        if incomplete.any():

            first_incomplete = incomplete.to_numpy().argmax()

            removed_count = len(self.indicator_data) - first_incomplete

            self.indicator_data = (
                self.indicator_data.iloc[:first_incomplete].copy()
            )

            print(f"⚠️ Removed {removed_count} incomplete candle(s).")

        if self.indicator_data.empty:
            print("❌ ERROR: No completed candles available")
            return False

        start_ms = self._requested_start.value // 1_000_000
        stop_ms = self._requested_stop.value // 1_000_000

        self.data = self.indicator_data.loc[
            (
                self.indicator_data["Open Time"] >= start_ms
            )
            & (
                self.indicator_data["Close Time"] < stop_ms
            )
        ].copy()

        if self.data.empty:
            print("❌ ERROR: No completed candles within requested range")
            return False

        return True

    def _fetch_klines(self):

        requested_start = pd.to_datetime(self._start_time, utc=True)

        if self._timeframe == "1m":
            fetch_start = (
                requested_start
                - pd.DateOffset(months=self._warmup_candles)
            )
        else:
            fetch_start = (
                requested_start
                - self._TIMEFRAME_DELTAS[self._timeframe]
                * self._warmup_candles
            )

        start_ms = fetch_start.value // 1_000_000


        stop_ms = (
            pd.to_datetime(self._stop_time, utc=True).value // 1_000_000
        )

        # Binance endTime is inclusive.
        cursor = start_ms
        end_ms = stop_ms - 1

        all_klines = []

        while cursor <= end_ms:

            klines = self._request_klines(cursor, end_ms)

            # Request failed.
            if klines is None:
                return None

            # No more candles are available.
            if not klines:
                break

            if len(klines) > 1000:
                print("❌ ERROR: Binance returned more than 1000 candles")
                return None

            # Validate the structure of each kline.
            if any(
                not isinstance(kline, (list, tuple)) or len(kline) != 12
                for kline in klines
            ):
                print("❌ ERROR: Invalid kline structure received from Binance")
                return None

            # Validate timestamps returned in the current batch.
            try:
                batch_open_times = []

                for kline in klines:
                    open_time = kline[0]

                    if isinstance(open_time, bool):
                        raise ValueError("Boolean timestamp")

                    timestamp = int(open_time)

                    if str(open_time).strip() != str(timestamp):
                        raise ValueError("Non-integer timestamp")

                    batch_open_times.append(timestamp)

            except (TypeError, ValueError, OverflowError):
                print("❌ ERROR: Invalid candle open time received from Binance")
                return None

            # Check chronological order within the batch.
            if any(
                current <= previous
                for previous, current in zip(
                    batch_open_times,
                    batch_open_times[1:]
                )
            ):
                print("❌ ERROR: Unordered or duplicate candles in batch")
                return None

            # Check the requested upper time boundary.
            if batch_open_times[-1] > end_ms:
                print("❌ ERROR: Binance returned candles beyond requested range")
                return None

            if batch_open_times[0] < cursor:
                print("❌ ERROR: Binance returned candles before requested range")
                return None

            # Check chronological order across batches.
            if all_klines and batch_open_times[0] <= int(all_klines[-1][0]):
                print("❌ ERROR: Duplicate or overlapping batches detected")
                return None

            all_klines.extend(klines)

            try:
                batch_close_times = []

                for kline in klines:
                    close_time = kline[6]

                    if isinstance(close_time, bool):
                        raise ValueError("Boolean timestamp")

                    timestamp = int(close_time)

                    if str(close_time).strip() != str(timestamp):
                        raise ValueError("Non-integer timestamp")

                    batch_close_times.append(timestamp)

            except (TypeError, ValueError, OverflowError):
                print("❌ ERROR: Invalid candle close time received from Binance")
                return None

            if any(
                close_time < open_time
                for open_time, close_time in zip(
                    batch_open_times,
                    batch_close_times
                )
            ) or any(
                current <= previous
                for previous, current in zip(
                    batch_close_times,
                    batch_close_times[1:]
                )
            ):
                print("❌ ERROR: Invalid candle time range or order")
                return None

            last_close_time = batch_close_times[-1]

            # Start after the last returned candle.
            next_cursor = last_close_time + 1

            # Prevent infinite pagination.
            if next_cursor <= cursor:
                print("❌ ERROR: Pagination cursor did not advance")
                return None

            cursor = next_cursor

        return all_klines

    def _request_klines(self, start_ms, stop_ms):

        max_retries = 3

        for attempt in range(max_retries + 1):

            server_retry_after = False

            try:

                with self._KLINE_REQUEST_LOCK:

                    self._wait_for_kline_request_slot()

                    type(self)._LAST_KLINE_REQUEST_TIME = time.monotonic()

                    return self._get_client().get_klines(
                        symbol=self._currency,
                        interval=self._timeframe,
                        startTime=start_ms,
                        endTime=stop_ms,
                        limit=1000
                    )

            except BinanceAPIException as error:

                status_code = error.status_code

                # Do not retry permanent API errors or IP bans.
                if status_code == 418:
                    print("❌ Binance IP ban detected (HTTP 418).")
                    return None

                if status_code in (408, 429) or 500 <= status_code < 600:
                    pass
                else:
                    print(
                        f"❌ Binance API Error: "
                        f"Code={error.code}, Message={error.message}"
                    )
                    return None

                retry_after = None

                if error.response is not None:
                    headers = getattr(error.response, "headers", None)

                    if headers is not None:
                        retry_after = headers.get("Retry-After")
                try:

                    try:
                        delay = float(retry_after)

                    except (TypeError, ValueError):

                        retry_time = parsedate_to_datetime(retry_after)

                        if retry_time.tzinfo is None:
                            raise ValueError("Retry-After date must be timezone-aware")

                        delay = (
                            retry_time - datetime.now(timezone.utc)
                        ).total_seconds()

                    if not isfinite(delay) or delay <= 0:
                        raise ValueError

                    server_retry_after = True

                except (TypeError, ValueError, OverflowError):
                    delay = 2 ** attempt

            except (
                BinanceRequestException,
                Timeout,
                ConnectionError
            ) as error:

                delay = 2 ** attempt

                print(
                    f"⚠️ Network error "
                    f"({attempt + 1}/{max_retries + 1}): {error}"
                )

            if attempt == max_retries:
                print("❌ ERROR: Maximum retry attempts reached")
                return None

            # Limit only locally calculated retry delays.
            if not server_retry_after:
                delay = min(delay, self._MAX_RETRY_DELAY)

            print(f"🔄 Retrying in {delay:.1f} seconds...")
            time.sleep(delay)

        return None

    def _get_client(self):

        with self._client_lock:

            if not hasattr(self, "_client"):
                self._client = Client()

            return self._client

    def _wait_for_kline_request_slot(self):

        last_request_time = type(self)._LAST_KLINE_REQUEST_TIME

        if last_request_time is not None:

            current_time = time.monotonic()
            elapsed = current_time - last_request_time

            remaining = (
                self._KLINE_REQUEST_DELAY
                + self._KLINE_REQUEST_SAFETY_MARGIN
                - elapsed
            )

            if remaining > 0:
                time.sleep(remaining)

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_client", None)
        state.pop("_client_lock", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._client_lock = Lock()
    
    @property
    def timeframe(self):
        return self._timeframe_label

    @property
    def timeframe_delta(self):
        return self._TIMEFRAME_DELTAS.get(self._timeframe_label)


class Strategy:

    _PRICE_TYPE = ("Open", "Close", "High", "Low")

    _TRADE = {
        "position-size": 0.0,
        "margin": 0.0,
        "leverage": 0.0,
        "notional-value": 0.0,
        "reason": "",
        "gross-pnl": 0.0,
        "entry-commission": 0.0,
        "exit-commission": 0.0,
        "liquidation-fee": 0.0,
        "total-commission": 0.0,
        "total-fees": 0.0,
        "net-pnl": 0.0,
        "trade-return": 0.0,
        "account-impact": 0.0,
        "entry-price": 0.0,
        "exit-price": 0.0,
        "entry-date": None,
        "exit-date": None,
    }

    def __init__(self, info:ConnectBinance):

        self._data = info.indicator_data.copy()
        self._requested_start = info._requested_start
        self._requested_stop = info._requested_stop
        self._trade_df = None
        self._ready = info._ready

        self._timeframe = info.timeframe
        self._timeframe_delta = info.timeframe_delta

        self._trades_info = []
        self._statistics = dict()
        self.position = None
        self._price = None

    def report(self):

        if (
            not self._ready
            or not self._statistics
            or self._trade_df is None
            or "Equity" not in self._trade_df.columns
        ):
            print("❌ ERROR: No backtest results available")
            return False

        self._report_details()
        self._report_graph().show()

        return True

    def _report_graph(self):

        if (
            not self._ready
            or not self._statistics
            or self._trade_df is None
            or "Equity" not in self._trade_df.columns
        ):
            print("❌ ERROR: No backtest results available")
            return False
    
        # plot capital Trend
        fig = plt.figure(figsize=(14, 7))
        plt.plot(self._trade_df.index, self._trade_df["Equity"], label="Equity Curve", color="green", linewidth=2)
        plt.axhline(y=self._statistics["initial-capital"], color="red", linestyle="--", label="Initial Capital")
    
        plt.title(f"Equity Curve of {self._STRATEGY_NAME} Strategy", fontsize="14")
        plt.xlabel("Date", fontsize=12)
        plt.ylabel("Equity ($)", fontsize=12)
        plt.legend(loc="best")
        plt.grid(True, alpha=0.5)
    
        fig.tight_layout()

        return fig

    def _report_details(self):

        if (
            not self._ready
            or not self._statistics
            or self._trade_df is None
            or "Equity" not in self._trade_df.columns
        ):
            print("❌ ERROR: Backtest results are not available")
            return False
            
        print(f"===================  Final Backtest Result of {self._STRATEGY_NAME} Strategy ===================")
        print(f"❇️ Initial Capital: {self._statistics['initial-capital']:.2f} $")
        print(f"❇️ Final Capital: {self._statistics['capital']:.2f} $")
        print(f"❇️ Profit-Loss: {self._statistics['capital'] - self._statistics['initial-capital']:.2f} $")
        print(f"❇️ Total Return: {self._statistics['total-return']:.2f} %")
        print(f"❇️ Total Trades: {self._statistics['total-trade']} (Winning: {self._statistics['winning-trade']} | Losing: {self._statistics['losing-trade']})")
        print(f"❇️ Win-Rate: {self._statistics['win-rate']:.2f} %")
        print(f"❇️ Commission Paid: {self._statistics['commission-paid']:.4f} $")
        print(f"❇️ Liquidation Fees Paid: {self._statistics['liquidation-fee-paid']:.4f} $")
        print(f"❇️ Total Fees Paid: {self._statistics['total-fees-paid']:.4f} $")


        return True

    def _run_backtest(self, margin_portion: float, tp: float, sl: float, commission_rate: float):

        if self._trade_df is None or len(self._trade_df) < 3:
            print("❌ ERROR: Not enough data for trading")
            return False

        dates = self._trade_df.index

        for i in range(2, len(self._trade_df)):

            date = dates[i]
            open_price = self._trade_df["Open"].iloc[i]
            signal_is_valid = (self._is_consecutive_candles(i - 1) and self._is_consecutive_candles(i))

            # -----------------------------------------
            # 1. Manage an existing position
            # -----------------------------------------

            if self.in_position:
                exit_reason = self._get_open_exit_signal(i, tp, sl)
                
                if exit_reason:

                    if exit_reason == ExitReason.LIQUIDATION:

                        liquidation_price = self.position.liquidation_price

                        if self.position.side == PositionSide.LONG:
                            exit_price = (
                                open_price
                                if open_price <= liquidation_price
                                else liquidation_price
                            )

                        else:
                            exit_price = (
                                open_price
                                if open_price >= liquidation_price
                                else liquidation_price
                            )

                    else:
                        exit_price = self._get_exit_price(i, exit_reason)

                    result = self._close_position(exit_price, exit_reason)
                    self._record_trade(result, date)

                else:

                    if self._is_consecutive_candles(i - 1):

                        # Check strategy-specific exit signal before the current candle opens
                        exit_reason = self._get_pre_open_exit_signal(i - 1)

                        if exit_reason:

                            result = self._close_position(open_price, exit_reason)
                            self._record_trade(result, date)

                    if self.in_position:

                        # Check TP/SL during the current candle
                        exit_reason = self._get_exit_signal(i, tp, sl)

                        if exit_reason:
                            exit_price = self._get_exit_price(i, exit_reason)
                            result = self._close_position(exit_price, exit_reason)
                            self._record_trade(result, date)

            # -----------------------------------------
            # 2. Open a new position if no position exists
            # -----------------------------------------

            else:

                if i == len(self._trade_df) - 1:
                    signal = None
                else:
                    signal = self._get_entry_signal(i - 1) if signal_is_valid else None
                
                if signal:

                    self.position = self._open_position(signal, open_price, margin_portion, commission_rate)
                    self._record_entry(open_price, date, signal)

                    # Check TP/SL during the entry candle
                    exit_reason = self._get_entry_candle_exit_signal(i, tp, sl)

                    if exit_reason:

                        exit_price = self._get_exit_price(i, exit_reason)
                        result = self._close_position(exit_price, exit_reason)
                        self._record_trade(result, date)

            # -----------------------------------------
            # 3. Force-close any remaining position
            #    on the final candle
            # -----------------------------------------

            close_price = self._trade_df["Close"].iloc[i]

            if i == len(self._trade_df) - 1 and self.in_position:

                result = self._close_position(close_price, ExitReason.FINAL_PRICE)

                self._record_trade(result, date)


            # -----------------------------------------
            # 4. Update equity at candle Close
            # -----------------------------------------

            self._update_equity(close_price)

        self._trade_df["Equity"] = self._equity_curve

        self._finalize_backtest()
        return True
    
    def _open_position(
        self,
        side: PositionSide,
        price: float,
        margin_portion: float,
        commission_rate: float
    ):
        margin = self._statistics["capital"] * margin_portion

        leverage = (
            self._statistics["long-leverage"]
            if side == PositionSide.LONG
            else self._statistics["short-leverage"]
        )

        notional_value = margin * leverage
        size = notional_value / price
        commission = notional_value * commission_rate

        if not all(
            isfinite(value) and value > 0
            for value in (notional_value, size)
        ) or not isfinite(commission) or commission < 0:
            raise ArithmeticError("Invalid position calculations")

        position = Position(
            side=side,
            entry_price=price,
            size=size,
            margin=margin,
            entry_commission=commission,
            leverage=leverage,
            exit_commission_rate=commission_rate
        )

        new_capital = self._statistics["capital"] - margin - commission

        if not isfinite(new_capital) or new_capital < 0:
            raise ArithmeticError("Invalid account capital after opening position")

        self._statistics["capital"] = new_capital
        self._statistics["commission-paid"] += commission
        self._statistics["total-fees-paid"] += commission

        return position 

    def _close_position(self, exit_price: float, exit_reason: ExitReason):

        if not self.in_position:
            raise RuntimeError("Cannot close a position when no position is open")

        if not isinstance(exit_reason, ExitReason):
            raise TypeError("exit_reason must be an ExitReason")

        position = self.position

        gross_pnl = position.gross_pnl(exit_price)
        exit_value = position.size * exit_price
        exit_commission = exit_value * position.exit_commission_rate

        liquidation_fee = (
            exit_value * position.liquidation_fee_rate
            if exit_reason == ExitReason.LIQUIDATION
            else 0.0
        )

        net_pnl = (
            gross_pnl
            - position.entry_commission
            - exit_commission
            - liquidation_fee
        )

        raw_margin = (
            position.margin
            + gross_pnl
            - exit_commission
            - liquidation_fee
        )

        new_margin = (
            max(0.0, raw_margin)
            if exit_reason == ExitReason.LIQUIDATION
            else raw_margin
        )

        trade_return = (
            (
                new_margin
                - position.margin
                - position.entry_commission
            )
            / position.margin
        ) * 100

        account_impact = (
            (
                new_margin
                - position.margin
                - position.entry_commission
            )
            / self._statistics["initial-capital"]
        ) * 100

        result = TradeResult(
            exit_price=exit_price,
            gross_pnl=gross_pnl,
            entry_commission=position.entry_commission,
            exit_commission=exit_commission,
            net_pnl=net_pnl,
            trade_return=trade_return,
            account_impact=account_impact,
            reason=exit_reason,
            liquidation_fee=liquidation_fee
        )

        new_capital = self._statistics["capital"] + new_margin

        if not isfinite(new_capital) or new_capital < 0:
            raise ArithmeticError("Invalid account capital after closing position")

        # Update account statistics
        self._statistics["commission-paid"] += exit_commission
        self._statistics["total-fees-paid"] += exit_commission

        self._statistics["liquidation-fee-paid"] += liquidation_fee
        self._statistics["total-fees-paid"] += liquidation_fee

        self._statistics["capital"] = new_capital

        if trade_return > 0:
            self._statistics["winning-trade"] += 1
        elif trade_return < 0:
            self._statistics["losing-trade"] += 1
        else:
            self._statistics["breakeven-trade"] += 1

        self.position = None

        return result

    def _record_entry(self, entry_price: float, date, side: PositionSide):
        
        self._statistics["total-trade"] += 1
        self._current_trade["entry-date"] = date
        self._current_trade["entry-price"] = entry_price
        self._current_trade["position-type"] = side.value
        self._current_trade["position-size"] = self.position.size
        self._current_trade["margin"] = self.position.margin
        self._current_trade["leverage"] = self.position.leverage
        self._current_trade["notional-value"] = self.position.notional_value

    def _record_trade(self, result: TradeResult, date):

        if not isinstance(result, TradeResult):
            raise TypeError("result must be a TradeResult")

        self._current_trade["exit-date"] = date
        self._current_trade["exit-price"] = result.exit_price
        self._current_trade["reason"] = result.reason.value

        self._current_trade["gross-pnl"] = result.gross_pnl
        self._current_trade["entry-commission"] = result.entry_commission
        self._current_trade["exit-commission"] = result.exit_commission
        self._current_trade["liquidation-fee"] = result.liquidation_fee

        self._current_trade["total-commission"] = (
            result.entry_commission + result.exit_commission
        )

        self._current_trade["total-fees"] = (
            result.entry_commission
            + result.exit_commission
            + result.liquidation_fee
        )

        self._current_trade["net-pnl"] = result.net_pnl

        self._current_trade["trade-return"] = result.trade_return
        self._current_trade["account-impact"] = result.account_impact

        self._trades_info.append(self._current_trade.copy())
        self._current_trade = self._TRADE.copy()

    def _update_equity(self, current_price: float):

        if self.in_position:
            unrealized_pnl = self.position.unrealized_pnl(current_price)
            current_equity = self._statistics["capital"] + self.position.margin + unrealized_pnl
        
        else:
            current_equity = self._statistics["capital"]

        if not isfinite(current_equity) or current_equity < 0:
            raise ArithmeticError("Invalid equity value")

        self._equity_curve.append(current_equity)
        
    def _reset_backtest(self):

        self._statistics = {
            "initial-capital": 0,
            "capital": 0,
            "tp": 0.0,
            "sl": 0.0,
            "commission-rate": 0.0,
            "commission-paid": 0.0,
            "liquidation-fee-paid": 0.0,
            "total-fees-paid": 0.0,
            "win-rate": 0.0,
            "total-trade": 0,
            "winning-trade": 0,
            "losing-trade": 0,
            "breakeven-trade": 0,
            "total-return": 0.0,
        }

        self._equity_curve = []
        self._trades_info = []
        self._current_trade = self._TRADE.copy()
        self.position = None

    def _init_backtest(
        self,
        initial_capital,
        tp,
        sl,
        commission_rate,
        long_leverage=1.0,
        short_leverage=1.0
    ):
        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        self._reset_backtest()

        self._statistics["initial-capital"] = initial_capital
        self._statistics["capital"] = initial_capital
        self._statistics["tp"] = tp
        self._statistics["sl"] = sl
        self._statistics["commission-rate"] = commission_rate
        self._statistics["long-leverage"] = long_leverage
        self._statistics["short-leverage"] = short_leverage
        

        self._equity_curve = [initial_capital] * 2

        return True
    
    def _finalize_backtest(self):

        if self.in_position:
            raise RuntimeError("Cannot finalize backtest with an open position")

        counter_keys = (
            "total-trade",
            "winning-trade",
            "losing-trade",
            "breakeven-trade"
        )

        # Validate trade counters.
        if any(
            isinstance(self._statistics[key], bool)
            or not isinstance(self._statistics[key], Integral)
            for key in counter_keys
        ):
            raise RuntimeError("Trade counters must be integers")

        if any(
            self._statistics[key] < 0
            for key in counter_keys
        ):
            raise RuntimeError("Trade counters cannot be negative")

        # Calculate total trades.
        total_trades = (
            self._statistics["winning-trade"]
            + self._statistics["losing-trade"]
            + self._statistics["breakeven-trade"]
        )

        # Validate trade statistics.
        if total_trades != self._statistics["total-trade"]:
            raise RuntimeError("Total trade count does not match trade outcomes")

        if total_trades != len(self._trades_info):
            raise RuntimeError("Trade statistics do not match recorded trades")

        # Validate initial capital.
        initial_capital = self._statistics["initial-capital"]

        if (
            isinstance(initial_capital, bool)
            or not isinstance(initial_capital, Real)
            or not isfinite(initial_capital)
            or initial_capital <= 0
        ):
            raise RuntimeError(
                "Initial capital must be a finite positive number"
            )

        # Validate final capital.
        final_capital = self._statistics["capital"]

        if (
            isinstance(final_capital, bool)
            or not isinstance(final_capital, Real)
            or not isfinite(final_capital)
            or final_capital < 0
        ):
            raise RuntimeError(
                "Final capital must be a finite non-negative number"
            )
        
        # Calculate final performance metrics.
        total_return = (
            (final_capital - initial_capital) / initial_capital
        ) * 100

        win_rate = (
            (self._statistics["winning-trade"] / total_trades) * 100
            if total_trades > 0
            else 0.0
        )

        if not isfinite(total_return) or not isfinite(win_rate):
            raise ArithmeticError("Final performance metrics must be finite")

        self._statistics["total-return"] = total_return
        self._statistics["win-rate"] = win_rate

    def _is_consecutive_candles(self, i):

        previous_time = self._trade_df.index[i - 1]
        current_time = self._trade_df.index[i]

        if self._timeframe == "1m":
            expected_time = previous_time + pd.DateOffset(months=1)
        else:
            expected_time = previous_time + self._timeframe_delta

        return current_time == expected_time

    def _get_open_exit_signal(self, i, tp, sl):

        if not self.in_position:
            return None

        liquidation_signal = self._get_liquidation_signal(i, check_open=True)

        if liquidation_signal is not None:
            return liquidation_signal

        position = self.position
        open_price = self._trade_df["Open"].iloc[i]

        if position.side == PositionSide.LONG:

            tp_price = position.entry_price * (1 + tp)
            sl_price = position.entry_price * (1 - sl)

            if open_price <= sl_price:
                return ExitReason.STOP_LOSS

            if open_price >= tp_price:
                return ExitReason.TAKE_PROFIT

        else:

            tp_price = position.entry_price * (1 - tp)
            sl_price = position.entry_price * (1 + sl)

            if open_price >= sl_price:
                return ExitReason.STOP_LOSS

            if open_price <= tp_price:
                return ExitReason.TAKE_PROFIT

        return None

    def _get_liquidation_signal(self, i, check_open=False):

        if not self.in_position:
            return None

        position = self.position
        liquidation_price = position.liquidation_price

        if check_open:
            open_price = self._trade_df["Open"].iloc[i]

            if position.side == PositionSide.LONG:
                if open_price <= liquidation_price:
                    return ExitReason.LIQUIDATION

            else:
                if open_price >= liquidation_price:
                    return ExitReason.LIQUIDATION

        else:
            high_price = self._trade_df["High"].iloc[i]
            low_price = self._trade_df["Low"].iloc[i]

            if position.side == PositionSide.LONG:
                if low_price <= liquidation_price:
                    return ExitReason.LIQUIDATION

            else:
                if high_price >= liquidation_price:
                    return ExitReason.LIQUIDATION

        return None

    def _get_tp_sl_exit_signal(self, i, tp, sl):

        if not self.in_position:
            return None

        liquidation_signal = self._get_liquidation_signal(i)

        if liquidation_signal is not None:
            return liquidation_signal

        position = self.position

        high_price = self._trade_df["High"].iloc[i]
        low_price = self._trade_df["Low"].iloc[i]

        if position.side == PositionSide.LONG:

            tp_hit = high_price >= position.entry_price * (1 + tp)
            sl_hit = low_price <= position.entry_price * (1 - sl)

        else:

            tp_hit = low_price <= position.entry_price * (1 - tp)
            sl_hit = high_price >= position.entry_price * (1 + sl)

        # Conservative assumption
        if sl_hit:
            return ExitReason.STOP_LOSS

        if tp_hit:
            return ExitReason.TAKE_PROFIT

        return None

    def _get_pre_open_exit_signal(self, i):
        return None

    def _get_entry_candle_exit_signal(self, i, tp, sl):
        return self._get_tp_sl_exit_signal(i, tp, sl)

    def _set_trade_data(self, data):

        if data is None or data.empty:
            print("❌ ERROR: No data available for backtesting")
            return False

        open_time_ns = (
            data["Open Time"].to_numpy(dtype=np.int64) * 1_000_000
        )

        close_time_ns = (
            data["Close Time"].to_numpy(dtype=np.int64) * 1_000_000
        )

        valid_rows = (
            (open_time_ns >= self._requested_start.value)
            & (close_time_ns < self._requested_stop.value)
        )

        self._trade_df = data.loc[valid_rows].copy()

        if self._trade_df.empty:
            print("❌ ERROR: No data available within the requested backtest range")
            return False

        return True

    @property
    def trades_info(self):
        trades = pd.DataFrame(self._trades_info)
        return trades

    @property
    def statistics(self):
        return self._statistics.copy()
    
    @property
    def in_position(self):
        return self.position is not None

    @staticmethod
    def check_inputs(
        initial_capital,
        margin_portion,
        tp,
        sl,
        commission_rate,
        long_leverage=1.0,
        short_leverage=1.0
    ):        
        values = {
            "initial_capital": initial_capital,
            "margin_portion": margin_portion,
            "tp": tp,
            "sl": sl,
            "commission_rate": commission_rate,
            "long_leverage": long_leverage,
            "short_leverage": short_leverage,
        }

        for name, value in values.items():

            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
            ):
                print(f"❌ ERROR: {name} must be a finite number")
                return False
        
        if long_leverage < 1:
            print("❌ ERROR: long_leverage must be greater than or equal to 1")
            return False

        if short_leverage < 1:
            print("❌ ERROR: short_leverage must be greater than or equal to 1")
            return False

        if not 0 < margin_portion <= 1:
            print("❌ ERROR: margin_portion must be between 0 and 1")
            return False

        if initial_capital <= 0:
            print("❌ ERROR: initial_capital must be greater than Zero")
            return False

        if not 0 < tp < 1:
            print("❌ ERROR: tp must be between 0 and 1")
            return False

        if not 0 < sl < 1:
            print("❌ ERROR: sl must be between 0 and 1")
            return False

        if not 0 <= commission_rate < 0.99:
            print("❌ ERROR: commission_rate must be between 0 and 1")
            return False

        max_leverage = max(long_leverage, short_leverage)
        max_margin_portion = 1 / (1 + max_leverage * commission_rate)

        if margin_portion > max_margin_portion:
            print("❌ ERROR: margin_portion is too large for the selected leverage")
            return False

        return True


class MovingAverage(Strategy):

    _STRATEGY_NAME = "Simple Moving Average"

    def __init__(self, info:ConnectBinance):
        super().__init__(info)
        self._sma = self.__init_sma()
        
    def trade(
        self,
        price: str,
        windows: tuple[int, int],
        margin_portion: float = 0.2,
        initial_capital: int = 1000,
        tp: float = 0.05,
        sl: float = 0.02,
        commission_rate: float = 0.001,
        long_leverage: float = 1.0,
        short_leverage: float = 1.0
    ):        

        if not self.check_inputs(
            initial_capital,
            margin_portion,
            tp,
            sl,
            commission_rate,
            long_leverage,
            short_leverage
        ):
            return False
        
        print("✨ Start Trading ....")
        
        if not self.__init_backtest(
            initial_capital,
            price,
            windows,
            tp,
            sl,
            commission_rate,
            long_leverage,
            short_leverage
        ):
            return False

        if not self._run_backtest(margin_portion, tp, sl, commission_rate):
            return False
        
        print("✅ Trading Finished Successfully.")

        return True

    def add_sma(self, sma_list: dict):

        if not isinstance(sma_list, dict):
            return False

        if not self._ready:
            return False

        pending_sma = {}

        # Validate inputs and identify missing SMA columns.
        for price, window_list in sma_list.items():

            if not isinstance(price, str) or price not in self._PRICE_TYPE:
                print(f"❌ ERROR: Unsupported price type: {price}")
                return False

            if not isinstance(window_list, (list, tuple)):
                print(f"❌ ERROR: Windows for {price} must be a list or tuple")
                return False

            for window in window_list:

                if isinstance(window, bool):
                    print(f"❌ ERROR: Invalid SMA window: {window}")
                    return False

                try:
                    numeric_window = float(window)
                except (TypeError, ValueError, OverflowError):
                    print(f"❌ ERROR: Invalid SMA window: {window}")
                    return False

                if not isfinite(numeric_window) or not numeric_window.is_integer():
                    print(f"❌ ERROR: Invalid SMA window: {window}")
                    return False

                w = int(numeric_window)

                if w <= 0:
                    print(f"❌ ERROR: Window must be greater than zero: {window}")
                    return False

                column = f"SMA-{price}-{w}"

                if column in self._data.columns or column in pending_sma:
                    continue

                pending_sma[column] = (price, w)

        if not pending_sma:
            return False

        # Calculate all new SMA values before modifying _data.
        calculated_sma = {
            column: self.__calculate_sma(self._data[price], window)
            for column, (price, window) in pending_sma.items()
        }

        # Add calculated columns and update SMA metadata.
        for column, values in calculated_sma.items():

            price, window = pending_sma[column]

            self._data[column] = values
            self._sma[price].append(window)
            self._sma[price].sort()

        return True

    def _get_entry_signal(self, i):

        short_window = f"SMA-{self._price}-{self._windows[0]}"
        long_window = f"SMA-{self._price}-{self._windows[1]}"

        old_sma_short = self._trade_df[short_window].iloc[i-1]
        new_sma_short = self._trade_df[short_window].iloc[i]
        old_sma_long = self._trade_df[long_window].iloc[i-1]
        new_sma_long = self._trade_df[long_window].iloc[i]

        if old_sma_short <= old_sma_long and new_sma_short > new_sma_long:
            return PositionSide.LONG

        if old_sma_short >= old_sma_long and new_sma_short < new_sma_long:
            return PositionSide.SHORT

        return None

    def _get_exit_signal(self, i, tp, sl):
        return self._get_tp_sl_exit_signal(i, tp, sl)

    def _get_exit_price(self, i, exit_reason):

        position = self.position

        if exit_reason == ExitReason.LIQUIDATION:
            return position.liquidation_price

        open_price = self._trade_df["Open"].iloc[i]

        tp = self._statistics["tp"]
        sl = self._statistics["sl"]

        if position.side == PositionSide.LONG:

            if exit_reason == ExitReason.TAKE_PROFIT:
                tp_price = position.entry_price * (1 + tp)
                return max(open_price, tp_price)

            elif exit_reason == ExitReason.STOP_LOSS:
                sl_price = position.entry_price * (1 - sl)
                return min(open_price, sl_price)

        else:

            if exit_reason == ExitReason.TAKE_PROFIT:
                tp_price = position.entry_price * (1 - tp)
                return min(open_price, tp_price)

            elif exit_reason == ExitReason.STOP_LOSS:
                sl_price = position.entry_price * (1 + sl)
                return max(open_price, sl_price)

        raise ValueError(f"Unsupported exit reason: {exit_reason}")

    def _get_pre_open_exit_signal(self, i):

        if not self.in_position:
            return None

        position = self.position

        short_window = f"SMA-{self._price}-{self._windows[0]}"
        long_window = f"SMA-{self._price}-{self._windows[1]}"

        old_sma_short = self._trade_df[short_window].iloc[i - 1]
        new_sma_short = self._trade_df[short_window].iloc[i]

        old_sma_long = self._trade_df[long_window].iloc[i - 1]
        new_sma_long = self._trade_df[long_window].iloc[i]

        if position.side == PositionSide.LONG:

            if old_sma_short >= old_sma_long and new_sma_short < new_sma_long:
                return ExitReason.MAVG_INVERSE_CROSSOVER

        else:

            if old_sma_short <= old_sma_long and new_sma_short > new_sma_long:
                return ExitReason.MAVG_CROSSOVER

        return None

    def __calculate_sma(self, price, window):

        timestamps = self._data.index
        previous_timestamps = timestamps.to_series().shift(1)

        if self._timeframe == "1m":
            expected_timestamps = previous_timestamps + pd.DateOffset(months=1)
        else:
            expected_timestamps = previous_timestamps + self._timeframe_delta

        # Identify the beginning of each continuous segment
        new_segment = timestamps.to_series().ne(expected_timestamps)

        # Assign a unique group ID to each segment
        groups = new_segment.cumsum()

        # Calculate SMA independently within each segment
        return price.groupby(groups, sort=False).transform(lambda segment: segment.rolling(window=window).mean())

    def __init_backtest(
        self,
        initial_capital,
        price,
        windows,
        tp,
        sl,
        commission_rate,
        long_leverage,
        short_leverage
    ):
        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        if not self.__test_crossover(price, windows):
            return False

        if not self._init_backtest(initial_capital, tp, sl, commission_rate, long_leverage, short_leverage):
            return False

        short_window, long_window = sorted(windows) 

        sma_short = f"SMA-{price}-{short_window}"
        sma_long = f"SMA-{price}-{long_window}"

        trade_data = self._data.dropna(
            subset=[sma_short, sma_long]
        ).copy()

        if not self._set_trade_data(trade_data):
            return False
        
        self._windows = (short_window, long_window)
        self._price = price

        self._statistics["crossover"] = f"{price} {short_window}-{long_window}"

        return True
        
    def __test_crossover(self, price: str, windows: tuple[int, int]):

        if not isinstance(price, str) or price not in self._PRICE_TYPE:
            print("❌ ERROR: Price must be one of Low, High, Open or Close")
            return False

        if not isinstance(windows, tuple):
            print("❌ ERROR: windows must be a tuple")
            return False

        if len(windows) != 2:
            print("❌ ERROR: crossover must have exactly 2 elements")
            return False

        if not all(
            isinstance(window, Real)
            and not isinstance(window, bool)
            and float(window).is_integer()
            and window > 0
            for window in windows
        ):
            print("❌ ERROR: Windows must be positive integers")
            return False

        if windows[0] == windows[1]:
            print("❌ ERROR: SMA windows must be different")
            return False

        short_window, long_window = sorted(windows)

        short_column = f"SMA-{price}-{short_window}"
        long_column = f"SMA-{price}-{long_window}"

        if short_column not in self._data.columns:
            print(f"❌ ERROR: {short_column} does not exist")
            return False

        if long_column not in self._data.columns:
            print(f"❌ ERROR: {long_column} does not exist")
            return False

        return True

    def __init_sma(self):
        return {"Low": [], "High": [], "Open": [], "Close": []}

    @property
    def sma(self):
        return {
            price: windows.copy()
            for price, windows in self._sma.items()
        }


class BollingerBand(Strategy):

    _STRATEGY_NAME = "Bollinger Band"

    def __init__(self, info:ConnectBinance):
        super().__init__(info)
            
    def trade(self, price:str="Close", margin_portion:float=0.2, window:int=20, num_std_dev:float=2, initial_capital:int=1000, tp:float=0.05, sl:float=0.02, commission_rate:float=0.001):
        
        if not self.check_inputs(initial_capital, margin_portion, tp, sl, commission_rate):
            return False
        
        print("✨ Start Trading ....")

        if not self.__init_backtest(initial_capital, price, window, num_std_dev, tp, sl, commission_rate):
            return False

        if not self._run_backtest(margin_portion, tp, sl, commission_rate):
            return False
        
        print("✅ Trading Finished Successfully.")

        return True

    def add_bands(self, price: str = "Close", window: int = 20, num_std_dev: float = 2):

        if isinstance(window, bool) or not isinstance(window, Integral) or window < 2:
            print("❌ ERROR: window must be an integer greater than or equal to 2")
            return False

        if isinstance(num_std_dev, bool) or not isinstance(num_std_dev, Real):
            print("❌ ERROR: num_std_dev must be a finite positive number")
            return False

        if not isfinite(num_std_dev) or num_std_dev <= 0:
            print("❌ ERROR: num_std_dev must be a finite positive number")
            return False

        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        if not isinstance(price, str) or price not in self._PRICE_TYPE:
            print("❌ ERROR: price must be Close, Open, High or Low")
            return False
        
        num_std_dev = float(num_std_dev)
        sma_column = f"SMA-{price}-{window}"
        uband_column = f"Uband-{price}{window}-Dev{num_std_dev}"
        lband_column = f"Lband-{price}{window}-Dev{num_std_dev}"

        existing_columns = {
            sma_column,
            uband_column,
            lband_column
        }.intersection(self._data.columns)

        if existing_columns:

            required_columns = {
                sma_column,
                uband_column,
                lband_column
            }

            if existing_columns == required_columns:
                return True

            print("❌ ERROR: Incomplete Bollinger Band columns")
            return False

        sma, upper_band, lower_band = self.__calculate_bands(
            self._data[price],
            window,
            num_std_dev
        )

        calculated_columns = {
            sma_column: sma,
            uband_column: upper_band,
            lband_column: lower_band,
        }

        for column, values in calculated_columns.items():
            self._data[column] = values

        return True

    def _get_open_exit_signal(self, i, tp, sl):

        exit_reason = super()._get_open_exit_signal(i, tp, sl)

        if exit_reason is not None:
            return exit_reason

        if not self.in_position:
            return None

        position = self.position

        sma_column = f"SMA-{self._price}-{self._window}"
        previous_sma = self._trade_df[sma_column].iloc[i - 1]
        open_price = self._trade_df["Open"].iloc[i]

        if position.side == PositionSide.LONG and open_price >= previous_sma:
            return ExitReason.BOLLINGER_UPWARD_REVERSION

        if position.side == PositionSide.SHORT and open_price <= previous_sma:
            return ExitReason.BOLLINGER_DOWNWARD_REVERSION

        return None

    def _get_entry_signal(self, i):

        current_price = self._trade_df[self._price].iloc[i]
        previous_price = self._trade_df[self._price].iloc[i - 1]

        lband_column = f"Lband-{self._price}{self._window}-Dev{self._num_std_dev}"
        uband_column = f"Uband-{self._price}{self._window}-Dev{self._num_std_dev}"

        current_lband = self._trade_df[lband_column].iloc[i]
        previous_lband = self._trade_df[lband_column].iloc[i - 1]

        current_uband = self._trade_df[uband_column].iloc[i]
        previous_uband = self._trade_df[uband_column].iloc[i - 1]

        # Price crosses below the lower band
        if previous_price >= previous_lband and current_price < current_lband:
            return PositionSide.LONG

        # Price crosses above the upper band
        if previous_price <= previous_uband and current_price > current_uband:
            return PositionSide.SHORT

        return None

    def _get_entry_candle_exit_signal(self, i, tp, sl):
        return self._get_tp_sl_exit_signal(i, tp, sl)

    def _get_exit_signal(self, i, tp, sl):

        exit_reason = self._get_tp_sl_exit_signal(i, tp, sl)

        if exit_reason:
            return exit_reason

        if not self.in_position:
            return None

        position = self.position

        sma_column = f"SMA-{self._price}-{self._window}"
        previous_sma = self._trade_df[sma_column].iloc[i - 1]

        high_price = self._trade_df["High"].iloc[i]
        low_price = self._trade_df["Low"].iloc[i]

        if position.side == PositionSide.LONG:

            if high_price >= previous_sma:
                return ExitReason.BOLLINGER_UPWARD_REVERSION

        else:

            if low_price <= previous_sma:
                return ExitReason.BOLLINGER_DOWNWARD_REVERSION

        return None

    def _get_exit_price(self, i, exit_reason):

        row = self._trade_df.iloc[i]
        position = self.position

        if exit_reason == ExitReason.LIQUIDATION:
            return position.liquidation_price

        if exit_reason in (
            ExitReason.BOLLINGER_UPWARD_REVERSION,
            ExitReason.BOLLINGER_DOWNWARD_REVERSION,
        ):
            sma_column = f"SMA-{self._price}-{self._window}"
            sma_price = self._trade_df[sma_column].iloc[i - 1]
            if position.side == PositionSide.LONG:
                return max(row["Open"], sma_price)

            return min(row["Open"], sma_price)


        if position.side == PositionSide.LONG:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 - self._statistics["sl"])
                return min(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 + self._statistics["tp"])
                return max(row["Open"], target_price)

        else:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 + self._statistics["sl"])
                return max(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 - self._statistics["tp"])
                return min(row["Open"], target_price)

        raise ValueError(f"Unsupported exit reason: {exit_reason}")

    def __check_sma_dev(self, price:str, window:int, num_std_dev:float):
        
        if isinstance(window, bool) or not isinstance(window, Integral) or window < 2:
            print("❌ ERROR: window must be an integer greater than or equal to 2")
            return False

        if isinstance(num_std_dev, bool) or not isinstance(num_std_dev, Real):
            print("❌ ERROR: num_std_dev must be a finite positive number")
            return False

        if not isfinite(num_std_dev) or num_std_dev <= 0:
            print("❌ ERROR: num_std_dev must be a finite positive number")
            return False

        if not isinstance(price, str) or price not in self._PRICE_TYPE:
            print("❌ ERROR: Unsupported price type")
            return False

        num_std_dev = float(num_std_dev)
        sma_column = f"SMA-{price}-{window}"
        uband_column = f"Uband-{price}{window}-Dev{num_std_dev}"
        lband_column = f"Lband-{price}{window}-Dev{num_std_dev}"

        if sma_column not in self._data.columns:
            print(f"❌ ERROR: there is no {sma_column}")
            return False

        if uband_column not in self._data.columns:
            print(f"❌ ERROR: there is no {uband_column}")
            return False

        if lband_column not in self._data.columns:
            print(f"❌ ERROR: there is no {lband_column}")
            return False

        return True

    def __init_backtest(self, initial_capital, price, window, num_std_dev, tp, sl, commission_rate):
        
        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        if not self.__check_sma_dev(price, window, num_std_dev):
            return False

        num_std_dev = float(num_std_dev)

        if not self._init_backtest(initial_capital, tp, sl, commission_rate):
            return False

        sma_column = f"SMA-{price}-{window}"
        uband_column = f"Uband-{price}{window}-Dev{num_std_dev}"
        lband_column = f"Lband-{price}{window}-Dev{num_std_dev}"    
            
        trade_data = self._data.dropna(
            subset=[sma_column, lband_column, uband_column]
        ).copy()

        if not self._set_trade_data(trade_data):
            return False      
          
        self._price = price
        self._window = window
        self._num_std_dev = num_std_dev

        self._statistics["num-std-dev"] = num_std_dev
        self._statistics["sma"] = sma_column

        return True

    def __calculate_bands(self, price, window, num_std_dev):

        timestamps = self._data.index
        previous_timestamps = timestamps.to_series().shift(1)

        if self._timeframe == "1m":
            expected_timestamps = previous_timestamps + pd.DateOffset(months=1)
        else:
            expected_timestamps = previous_timestamps + self._timeframe_delta

        new_segment = timestamps.to_series().ne(expected_timestamps)
        groups = new_segment.cumsum()

        sma = price.groupby(groups, sort=False).transform(
            lambda segment: segment.rolling(window=window).mean()
        )

        rolling_std = price.groupby(groups, sort=False).transform(
            lambda segment: segment.rolling(window=window).std(ddof=0)
        )

        upper_band = sma + num_std_dev * rolling_std
        lower_band = sma - num_std_dev * rolling_std

        return sma, upper_band, lower_band


class RSI(Strategy):

    _STRATEGY_NAME = "RSI"

    def __init__(self, info:ConnectBinance):
        super().__init__(info)

    def trade(self, price:str="Close", margin_portion:float=0.2, window:int=14, initial_capital:int=1000, tp:float=0.05, sl:float=0.02, commission_rate:float=0.001, oversold_level:int=30, overbought_level:int=70):
        
        if not self.check_inputs(initial_capital, margin_portion, tp, sl, commission_rate):
            return False
        
        print("✨ Start Trading ....")

        if not self.__init_backtest(initial_capital, price, window, overbought_level, oversold_level, tp, sl, commission_rate):
            return False

        if not self._run_backtest(margin_portion, tp, sl, commission_rate):
            return False

        print("✅ Trading Finished Successfully.")

        return True        

    def add_rsi(self, price: str = "Close", window: int = 14):

        if isinstance(window, bool) or not isinstance(window, Integral) or window < 1:
            print("❌ ERROR: window must be a positive integer")
            return False

        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        if not isinstance(price, str) or price not in self._PRICE_TYPE:
            print("❌ ERROR: price must be Close, Open, High or Low")
            return False

        timestamps = self._data.index
        previous_timestamps = timestamps.to_series().shift(1)

        if self._timeframe == "1m":
            expected_timestamps = previous_timestamps + pd.DateOffset(months=1)
        else:
            expected_timestamps = previous_timestamps + self._timeframe_delta

        new_segment = timestamps.to_series().ne(expected_timestamps)
        groups = new_segment.cumsum()

        def calculate_rsi(segment):

            delta = segment.diff()

            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)

            average_gain = gain.copy()
            average_loss = loss.copy()

            average_gain.iloc[:window] = float("nan")
            average_loss.iloc[:window] = float("nan")

            if len(segment) > window:

                average_gain.iloc[window] = gain.iloc[1:window + 1].mean()
                average_loss.iloc[window] = loss.iloc[1:window + 1].mean()

            average_gain = average_gain.ewm(
                alpha=1 / window,
                adjust=False
            ).mean()

            average_loss = average_loss.ewm(
                alpha=1 / window,
                adjust=False
            ).mean()

            rs = average_gain / average_loss
            rsi = 100 - (100 / (1 + rs))

            # No losses means RSI is 100
            rsi = rsi.mask(
                (average_loss == 0) & (average_gain > 0),
                100
            )

            # No gains and no losses
            rsi = rsi.mask(
                (average_gain == 0) & (average_loss == 0),
                50
            )

            return rsi

        rsi = self._data[price].groupby(
            groups,
            sort=False
        ).transform(calculate_rsi)

        self._data[f"RSI-{price}-{window}"] = rsi

        return True

    def _get_entry_signal(self, i):

        rsi_column = f"RSI-{self._price}-{self._window}"

        previous_rsi = self._trade_df.iloc[i - 1][rsi_column]
        current_rsi = self._trade_df.iloc[i][rsi_column]

        if previous_rsi <= self._oversold_level and current_rsi > self._oversold_level:
            return PositionSide.LONG

        if previous_rsi >= self._overbought_level and current_rsi < self._overbought_level:
            return PositionSide.SHORT

        return None

    def _get_exit_signal(self, i, tp, sl):

        return self._get_tp_sl_exit_signal(i, tp, sl)

    def _get_pre_open_exit_signal(self, i):

        if not self.in_position:
            return None

        position = self.position

        rsi_column = f"RSI-{self._price}-{self._window}"
        previous_rsi = self._trade_df[rsi_column].iloc[i]

        if position.side == PositionSide.LONG:

            if previous_rsi >= self._overbought_level:
                return ExitReason.RSI_OVERBOUGHT

        else:

            if previous_rsi <= self._oversold_level:
                return ExitReason.RSI_OVERSOLD

        return None

    def _get_exit_price(self, i, exit_reason):

        row = self._trade_df.iloc[i]
        position = self.position

        if exit_reason == ExitReason.LIQUIDATION:
            return position.liquidation_price

        if exit_reason in (
            ExitReason.RSI_OVERBOUGHT,
            ExitReason.RSI_OVERSOLD,
        ):
            return row["Open"]

        if position.side == PositionSide.LONG:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 - self._statistics["sl"])
                return min(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 + self._statistics["tp"])
                return max(row["Open"], target_price)

        else:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 + self._statistics["sl"])
                return max(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 - self._statistics["tp"])
                return min(row["Open"], target_price)

        raise ValueError(f"Unsupported exit reason: {exit_reason}")

    def __check_rsi(self, price: str, window: int):

        if isinstance(window, bool) or not isinstance(window, Integral) or window < 1:
            print("❌ ERROR: window must be a positive integer")
            return False

        if not isinstance(price, str) or price not in self._PRICE_TYPE:
            print("❌ ERROR: price must be Close, Open, High or Low")
            return False

        rsi_column = f"RSI-{price}-{window}"

        if rsi_column not in self._data.columns:
            print(f"❌ ERROR: there is no {rsi_column}")
            return False

        return True

    def __init_backtest(self, initial_capital, price, window, overbought_level, oversold_level, tp, sl, commission_rate):

        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        if not self.__check_rsi(price, window):
            return False

        if (
            isinstance(oversold_level, bool)
            or not isinstance(oversold_level, Real)
            or not isfinite(oversold_level)
            or not 0 <= oversold_level <= 100
        ):
            print("❌ ERROR: oversold_level must be a finite number between 0 and 100")
            return False

        if (
            isinstance(overbought_level, bool)
            or not isinstance(overbought_level, Real)
            or not isfinite(overbought_level)
            or not 0 <= overbought_level <= 100
        ):
            print("❌ ERROR: overbought_level must be a finite number between 0 and 100")
            return False

        if overbought_level <= oversold_level:
            print("❌ ERROR: The level of overbought must be greater than oversold one")
            return False

        if not self._init_backtest(initial_capital, tp, sl, commission_rate):
            return False

        rsi_column = f"RSI-{price}-{window}"

        trade_data = self._data.dropna(
            subset=[rsi_column]
        ).copy()

        if not self._set_trade_data(trade_data):
            return False
        
        self._price = price
        self._window = window
        self._oversold_level = oversold_level
        self._overbought_level = overbought_level

        self._statistics["rsi"] = rsi_column
        self._statistics["rsi-window"] = window
        self._statistics["oversold-level"] = oversold_level
        self._statistics["overbought-level"] = overbought_level

        return True


class DonchianChannel(Strategy):

    _STRATEGY_NAME = "Donchian Channel"

    def __init__(self, info:ConnectBinance):
        super().__init__(info)

    def trade(self, margin_portion:float=0.2, window:int=14, initial_capital:int=1000, tp:float=0.05, sl:float=0.02, commission_rate:float=0.001):
        
        if not self.check_inputs(initial_capital, margin_portion, tp, sl, commission_rate):
            return False
        
        print("✨ Start Trading ....")

        if not self.__init_backtest(initial_capital, window, tp, sl, commission_rate):
            return False

        if not self._run_backtest(margin_portion, tp, sl, commission_rate):
            return False        
        
        print("✅ Trading Finished Successfully.")

        return True

    def add_channels(self, window: int = 14):

        if isinstance(window, bool) or not isinstance(window, Integral) or window <= 0:
            print("❌ ERROR: window must be a positive integer")
            return False

        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        required_columns = {"High", "Low"}

        if not required_columns.issubset(self._data.columns):
            missing_columns = required_columns.difference(self._data.columns)
            print(f"❌ ERROR: Missing required columns: {sorted(missing_columns)}")
            return False

        timestamps = self._data.index
        previous_timestamps = timestamps.to_series().shift(1)

        if self._timeframe == "1m":
            expected_timestamps = previous_timestamps + pd.DateOffset(months=1)
        else:
            expected_timestamps = previous_timestamps + self._timeframe_delta

        new_segment = timestamps.to_series().ne(expected_timestamps)
        groups = new_segment.cumsum()

        upper_band = self._data["High"].groupby(
            groups,
            sort=False
        ).transform(
            lambda segment: segment.rolling(window=window).max().shift(1)
        )

        lower_band = self._data["Low"].groupby(
            groups,
            sort=False
        ).transform(
            lambda segment: segment.rolling(window=window).min().shift(1)
        )

        middle_band = (upper_band + lower_band) / 2

        self._data[f"UpperChannel-{window}"] = upper_band
        self._data[f"LowerChannel-{window}"] = lower_band
        self._data[f"MiddleChannel-{window}"] = middle_band

        return True

    def _get_entry_signal(self, i):

        uband = f"UpperChannel-{self._window}"
        lband = f"LowerChannel-{self._window}"

        previous_uband = self._trade_df.iloc[i - 1][uband]
        previous_lband = self._trade_df.iloc[i - 1][lband]
        previous_close = self._trade_df.iloc[i - 1]["Close"]

        if previous_close > previous_uband:
            return PositionSide.LONG

        if previous_close < previous_lband:
            return PositionSide.SHORT

        return None

    def _get_exit_signal(self, i, tp, sl):

        return self._get_tp_sl_exit_signal(i, tp, sl)

    def _get_pre_open_exit_signal(self, i):

        if not self.in_position:
            return None

        position = self.position
        mband = f"MiddleChannel-{self._window}"

        if not self._is_consecutive_candles(i):
            return None

        previous_close = self._trade_df["Close"].iloc[i]
        previous_mband = self._trade_df[mband].iloc[i]

        if position.side == PositionSide.LONG:

            if previous_close < previous_mband:
                return ExitReason.DONCHIAN_MIDDLE_CROSS_DOWN

        else:

            if previous_close > previous_mband:
                return ExitReason.DONCHIAN_MIDDLE_CROSS_UP

        return None

    def _get_exit_price(self, i, exit_reason):

        if not self.in_position:
            raise RuntimeError("Cannot determine exit price without an open position")

        row = self._trade_df.iloc[i]
        position = self.position

        if exit_reason == ExitReason.LIQUIDATION:
            return position.liquidation_price

        # Middle Channel exits are confirmed at candle Open.
        if exit_reason in (
            ExitReason.DONCHIAN_MIDDLE_CROSS_DOWN,
            ExitReason.DONCHIAN_MIDDLE_CROSS_UP,
        ):
            return row["Open"]

        if position.side == PositionSide.LONG:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 - self._statistics["sl"])
                return min(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 + self._statistics["tp"])
                return max(row["Open"], target_price)

        else:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 + self._statistics["sl"])
                return max(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 - self._statistics["tp"])
                return min(row["Open"], target_price)

        raise ValueError(f"Unsupported exit reason: {exit_reason}")

    def __check_channels(self, window:int):

        upper_channel = f"UpperChannel-{window}"
        lower_channel = f"LowerChannel-{window}"
        middle_channel = f"MiddleChannel-{window}"

        if upper_channel not in self._data.columns:
            print(f"❌ ERROR: there is no {upper_channel}")
            return False

        if lower_channel not in self._data.columns:
            print(f"❌ ERROR: there is no {lower_channel}")
            return False

        if middle_channel not in self._data.columns:
            print(f"❌ ERROR: there is no {middle_channel}")
            return False

        channels = self._data[
            [upper_channel, lower_channel, middle_channel]
        ]

        if np.isinf(channels.to_numpy()).any():
            print("❌ ERROR: Channel values contain infinite values")
            return False

        return True

    def __init_backtest(self, initial_capital, window, tp, sl, commission_rate):

        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        if (
            isinstance(window, bool)
            or not isinstance(window, Integral)
            or window <= 0
        ):
            print("❌ ERROR: window must be a positive integer")
            return False

        if not self.__check_channels(window):
            return False

        upper_channel = f"UpperChannel-{window}"
        lower_channel = f"LowerChannel-{window}"
        middle_channel = f"MiddleChannel-{window}"

        if not self._init_backtest(initial_capital, tp, sl, commission_rate):
            return False

        trade_data = self._data.dropna(
            subset=[upper_channel, lower_channel, middle_channel]
        ).copy()

        if not self._set_trade_data(trade_data):
            return False

        if len(self._trade_df) < 3:
            print("❌ ERROR: Not enough valid data for backtesting")
            return False
        
        self._window = window

        self._statistics["window"] = window

        return True


class MACD(Strategy):

    _STRATEGY_NAME = "MACD"

    def __init__(self, info:ConnectBinance):
        super().__init__(info)

    def trade(self, price:str="Close", slow_ema:int=26, fast_ema:int=12, signal_ema:int=9, margin_portion:float=0.2, initial_capital:int=1000, tp:float=0.05, sl:float=0.02, commission_rate:float=0.001):
        
        if not self.check_inputs(initial_capital, margin_portion, tp, sl, commission_rate):
            return False
        
        print("✨ Start Trading ....")

        if not self.__init_backtest(initial_capital, price, slow_ema, fast_ema, signal_ema, tp, sl, commission_rate):
            return False

        if not self._run_backtest(margin_portion, tp, sl, commission_rate):
            return False

        print("✅ Trading Finished Successfully.")

        return True

    def _get_entry_signal(self, i):

        new_signal = self._trade_df.iloc[i - 1]["Signal"]
        old_signal = self._trade_df.iloc[i - 2]["Signal"]
        new_macd = self._trade_df.iloc[i - 1]["MACD"]
        old_macd = self._trade_df.iloc[i - 2]["MACD"]

        if old_macd <= old_signal and new_macd > new_signal:
            return PositionSide.LONG

        if old_macd >= old_signal and new_macd < new_signal:
            return PositionSide.SHORT

        return None

    def _get_exit_signal(self, i, tp, sl):
        return self._get_tp_sl_exit_signal(i, tp, sl)

    def _get_pre_open_exit_signal(self, i):

        if not self.in_position:
            return None

        position = self.position

        new_signal = self._trade_df.iloc[i]["Signal"]
        old_signal = self._trade_df.iloc[i - 1]["Signal"]

        new_macd = self._trade_df.iloc[i]["MACD"]
        old_macd = self._trade_df.iloc[i - 1]["MACD"]

        if not self._is_consecutive_candles(i):
            return None

        if position.side == PositionSide.LONG:

            if old_macd >= old_signal and new_macd < new_signal:
                return ExitReason.MACD_CROSS_DOWN

        else:

            if old_macd <= old_signal and new_macd > new_signal:
                return ExitReason.MACD_CROSS_UP

        return None
    
    def _get_exit_price(self, i, exit_reason):

        row = self._trade_df.iloc[i]
        position = self.position

        if exit_reason == ExitReason.LIQUIDATION:
            return position.liquidation_price

        # MACD crossover exits are confirmed at the candle Open.
        if exit_reason in (
            ExitReason.MACD_CROSS_DOWN,
            ExitReason.MACD_CROSS_UP,
        ):
            return row["Open"]

        if position.side == PositionSide.LONG:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 - self._statistics["sl"])
                return min(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 + self._statistics["tp"])
                return max(row["Open"], target_price)

        else:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 + self._statistics["sl"])
                return max(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 - self._statistics["tp"])
                return min(row["Open"], target_price)

        raise ValueError(f"Unsupported exit reason: {exit_reason}")

    def __init_backtest(self, initial_capital, price, slow_ema, fast_ema, signal_ema, tp, sl, commission_rate):

        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        if not isinstance(price, str) or price not in self._PRICE_TYPE:
            print("❌ ERROR: price must be of Close, Open, High or Low")
            return False

        if not self.__validate_macd_parameters(slow_ema, fast_ema, signal_ema):
            return False

        if not self._init_backtest(initial_capital, tp, sl, commission_rate):
            return False

        if not self.__add_macd(price, slow_ema, fast_ema, signal_ema):
            return False

        trade_data = self._data.dropna(
            subset=["MACD", "Signal"]
        ).copy()

        if not self._set_trade_data(trade_data):
            return False

        self._price = price

        self._statistics["fast ema"] = fast_ema
        self._statistics["slow ema"] = slow_ema
        self._statistics["signal ema"] = signal_ema

        return True

    def __validate_macd_parameters(self, slow_ema, fast_ema, signal_ema):

        if isinstance(slow_ema, bool) or not isinstance(slow_ema, Integral) or slow_ema <= 0:
            print("❌ ERROR: slow_ema must be a positive integer")
            return False

        if isinstance(fast_ema, bool) or not isinstance(fast_ema, Integral) or fast_ema <= 0:
            print("❌ ERROR: fast_ema must be a positive integer")
            return False

        if isinstance(signal_ema, bool) or not isinstance(signal_ema, Integral) or signal_ema <= 0:
            print("❌ ERROR: signal_ema must be a positive integer")
            return False

        if fast_ema >= slow_ema:
            print("❌ ERROR: fast_ema must be smaller than slow_ema")
            return False

        return True

    def __add_macd(self, price, slow_ema, fast_ema, signal_ema):

        if not self.__validate_macd_parameters(slow_ema, fast_ema, signal_ema):
            return False

        timestamps = self._data.index
        previous_timestamps = timestamps.to_series().shift(1)

        if self._timeframe == "1m":
            expected_timestamps = previous_timestamps + pd.DateOffset(months=1)
        else:
            expected_timestamps = previous_timestamps + self._timeframe_delta

        new_segment = timestamps.to_series().ne(expected_timestamps)
        groups = new_segment.cumsum()

        fast = self._data[price].groupby(
            groups,
            sort=False
        ).transform(
            lambda segment: segment.ewm(
                span=fast_ema,
                adjust=False
            ).mean()
        )

        slow = self._data[price].groupby(
            groups,
            sort=False
        ).transform(
            lambda segment: segment.ewm(
                span=slow_ema,
                adjust=False
            ).mean()
        )

        macd = fast - slow

        signal = macd.groupby(
            groups,
            sort=False
        ).transform(
            lambda segment: segment.ewm(
                span=signal_ema,
                adjust=False
            ).mean()
        )

        warmup = 5 * max(fast_ema, slow_ema, signal_ema)

        segment_positions = groups.groupby(
            groups,
            sort=False
        ).cumcount()

        warmup_mask = segment_positions < warmup

        macd = macd.mask(warmup_mask)
        signal = signal.mask(warmup_mask)

        self._data["MACD"] = macd
        self._data["Signal"] = signal

        return True


class Hybrid(Strategy):

    _STRATEGY_NAME = "Hybrid(RSI_MACD_EMA)"

    def __init__(self, info:ConnectBinance):
        super().__init__(info)

    def trade(self, price:str="Close", rsi_threshold:int=50, rsi_window:int=14, slow_ema:int=26, fast_ema:int=12, signal_ema:int=9, ema_window:int=50, margin_portion:float=0.2, initial_capital:int=1000, tp:float=0.05, sl:float=0.02, commission_rate:float=0.001):
        
        if not self.check_inputs(initial_capital, margin_portion, tp, sl, commission_rate):
            return False
        
        print("✨ Start Trading ....")

        if not self.__init_backtest(initial_capital, price, rsi_window, rsi_threshold, ema_window, slow_ema, fast_ema, signal_ema, tp, sl, commission_rate):
            return False

        if not self._run_backtest(margin_portion, tp, sl, commission_rate):
            return False      
          
        print("✅ Trading Finished Successfully.")

        return True

    def _get_entry_signal(self, i):

        if not self._is_consecutive_candles(i - 1):
            return None
        
        new_signal = self._trade_df.iloc[i - 1]["Signal"]
        old_signal = self._trade_df.iloc[i - 2]["Signal"]

        new_macd = self._trade_df.iloc[i - 1]["MACD"]
        old_macd = self._trade_df.iloc[i - 2]["MACD"]

        previous_price = self._trade_df.iloc[i - 1][self._price]
        previous_ema = self._trade_df.iloc[i - 1][f"EMA-{self._ema_window}"]
        previous_rsi = self._trade_df.iloc[i - 1][f"RSI-{self._rsi_window}"]

        if old_macd <= old_signal and new_macd > new_signal and previous_rsi > self._rsi_threshold and previous_price > previous_ema:
            return PositionSide.LONG

        if old_macd >= old_signal and new_macd < new_signal and previous_rsi < self._rsi_threshold and previous_price < previous_ema:
            return PositionSide.SHORT

        return None

    def _get_exit_signal(self, i, tp, sl):
        return self._get_tp_sl_exit_signal(i, tp, sl)

    def _get_pre_open_exit_signal(self, i):

        if not self.in_position:
            return None

        if not self._is_consecutive_candles(i):
            return None

        new_signal = self._trade_df.iloc[i]["Signal"]
        old_signal = self._trade_df.iloc[i - 1]["Signal"]

        new_macd = self._trade_df.iloc[i]["MACD"]
        old_macd = self._trade_df.iloc[i - 1]["MACD"]

        if self.position.side == PositionSide.LONG:

            if old_macd >= old_signal and new_macd < new_signal:
                return ExitReason.MACD_CROSS_DOWN

        else:

            if old_macd <= old_signal and new_macd > new_signal:
                return ExitReason.MACD_CROSS_UP

        return None

    def _get_exit_price(self, i, exit_reason):

        if not self.in_position:
            raise RuntimeError("Cannot determine exit price without an open position")

        row = self._trade_df.iloc[i]
        position = self.position

        if exit_reason == ExitReason.LIQUIDATION:
            return position.liquidation_price

        if position.side == PositionSide.LONG:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 - self._statistics["sl"])
                return min(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 + self._statistics["tp"])
                return max(row["Open"], target_price)

        else:

            if exit_reason == ExitReason.STOP_LOSS:
                stop_price = position.entry_price * (1 + self._statistics["sl"])
                return max(row["Open"], stop_price)

            if exit_reason == ExitReason.TAKE_PROFIT:
                target_price = position.entry_price * (1 - self._statistics["tp"])
                return min(row["Open"], target_price)

        raise ValueError(f"Unsupported exit reason: {exit_reason}")

    def __init_backtest(self, initial_capital, price, rsi_window, rsi_threshold, ema_window, slow_ema, fast_ema, signal_ema, tp, sl, commission_rate):

        if not self._ready:
            print("❌ ERROR: Data is not ready")
            return False

        if not isinstance(price, str) or price not in self._PRICE_TYPE:
            print("❌ ERROR: price must be of Close, Open, High or Low")
            return False

        if isinstance(rsi_threshold, bool) or not isinstance(rsi_threshold, Integral) or not 0 <= rsi_threshold <= 100:
            print("❌ ERROR: rsi_threshold must be an integer between 0 and 100")
            return False

        if not self.__add_rsi(price, rsi_window):
            return False

        if not self.__add_macd(price, slow_ema, fast_ema, signal_ema):
            return False

        if not self.__add_ema(price, ema_window):
            return False

        trade_data = self._data.dropna(
            subset=[
                "MACD",
                "Signal",
                f"RSI-{rsi_window}",
                f"EMA-{ema_window}"
            ]
        ).copy()

        if not self._init_backtest(initial_capital, tp, sl, commission_rate):
            return False

        if not self._set_trade_data(trade_data):
            return False
        
        self._price = price
        self._ema_window = ema_window
        self._rsi_threshold = rsi_threshold
        self._rsi_window = rsi_window

        self._statistics["fast ema"] = fast_ema
        self._statistics["slow ema"] = slow_ema
        self._statistics["signal ema"] = signal_ema

        self._statistics["rsi window"] = rsi_window
        self._statistics["rsi threshold"] = rsi_threshold

        self._statistics["trend ema"] = ema_window
        
        return True

    def __add_macd(self, price, slow_ema, fast_ema, signal_ema):

        if isinstance(slow_ema, bool) or not isinstance(slow_ema, Integral) or slow_ema <= 0:
            print("❌ ERROR: slow_ema must be a positive integer")
            return False

        if isinstance(fast_ema, bool) or not isinstance(fast_ema, Integral) or fast_ema <= 0:
            print("❌ ERROR: fast_ema must be a positive integer")
            return False

        if isinstance(signal_ema, bool) or not isinstance(signal_ema, Integral) or signal_ema <= 0:
            print("❌ ERROR: signal_ema must be a positive integer")
            return False

        if fast_ema >= slow_ema:
            print("❌ ERROR: fast_ema must be smaller than slow_ema")
            return False

        timestamps = self._data.index
        previous_timestamps = timestamps.to_series().shift(1)

        if self._timeframe == "1m":
            expected_timestamps = previous_timestamps + pd.DateOffset(months=1)
        else:
            expected_timestamps = previous_timestamps + self._timeframe_delta

        new_segment = timestamps.to_series().ne(expected_timestamps)
        groups = new_segment.cumsum()

        fast = self._data[price].groupby(
            groups,
            sort=False
        ).transform(
            lambda segment: segment.ewm(
                span=fast_ema,
                adjust=False
            ).mean()
        )

        slow = self._data[price].groupby(
            groups,
            sort=False
        ).transform(
            lambda segment: segment.ewm(
                span=slow_ema,
                adjust=False
            ).mean()
        )

        macd = fast - slow

        signal = macd.groupby(
            groups,
            sort=False
        ).transform(
            lambda segment: segment.ewm(
                span=signal_ema,
                adjust=False
            ).mean()
        )

        warmup = 5 * max(fast_ema, slow_ema, signal_ema)

        segment_positions = groups.groupby(
            groups,
            sort=False
        ).cumcount()

        warmup_mask = segment_positions < warmup

        macd = macd.mask(warmup_mask)
        signal = signal.mask(warmup_mask)

        self._data["MACD"] = macd
        self._data["Signal"] = signal

        return True

    def __add_rsi(self, price, rsi_window):

        if isinstance(rsi_window, bool) or not isinstance(rsi_window, Integral) or rsi_window <= 0:
            print("❌ ERROR: rsi_window must be a positive integer")
            return False

        timestamps = self._data.index
        previous_timestamps = timestamps.to_series().shift(1)

        if self._timeframe == "1m":
            expected_timestamps = previous_timestamps + pd.DateOffset(months=1)
        else:
            expected_timestamps = previous_timestamps + self._timeframe_delta

        new_segment = timestamps.to_series().ne(expected_timestamps)
        groups = new_segment.cumsum()

        def calculate_rsi(segment):

            delta = segment.diff()

            gain = delta.clip(lower=0)
            loss = -delta.clip(upper=0)

            average_gain = gain.copy()
            average_loss = loss.copy()

            average_gain.iloc[:rsi_window] = float("nan")
            average_loss.iloc[:rsi_window] = float("nan")

            if len(segment) > rsi_window:

                average_gain.iloc[rsi_window] = gain.iloc[1:rsi_window + 1].mean()
                average_loss.iloc[rsi_window] = loss.iloc[1:rsi_window + 1].mean()

            average_gain = average_gain.ewm(
                alpha=1 / rsi_window,
                adjust=False
            ).mean()

            average_loss = average_loss.ewm(
                alpha=1 / rsi_window,
                adjust=False
            ).mean()

            rs = average_gain / average_loss
            rsi = 100 - (100 / (1 + rs))

            rsi = rsi.mask(
                (average_loss == 0) & (average_gain > 0),
                100
            )

            rsi = rsi.mask(
                (average_gain == 0) & (average_loss == 0),
                50
            )

            return rsi

        rsi = self._data[price].groupby(
            groups,
            sort=False
        ).transform(calculate_rsi)

        self._data[f"RSI-{rsi_window}"] = rsi

        return True

    def __add_ema(self, price, ema_window):

        if isinstance(ema_window, bool) or not isinstance(ema_window, Integral) or ema_window <= 0:
            print("❌ ERROR: ema_window must be a positive integer")
            return False

        timestamps = self._data.index
        previous_timestamps = timestamps.to_series().shift(1)

        if self._timeframe == "1m":
            expected_timestamps = previous_timestamps + pd.DateOffset(months=1)
        else:
            expected_timestamps = previous_timestamps + self._timeframe_delta

        new_segment = timestamps.to_series().ne(expected_timestamps)
        groups = new_segment.cumsum()

        ema = self._data[price].groupby(
            groups,
            sort=False
        ).transform(
            lambda segment: segment.ewm(
                span=ema_window,
                adjust=False
            ).mean()
        )

        warmup = 5 * ema_window

        segment_positions = groups.groupby(
            groups,
            sort=False
        ).cumcount()

        warmup_mask = segment_positions < warmup

        ema = ema.mask(warmup_mask)

        self._data[f"EMA-{ema_window}"] = ema

        return True
