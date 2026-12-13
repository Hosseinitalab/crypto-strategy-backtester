
from datetime import datetime, timezone
import time
import requests
import math

from threading import Event
from backtester.data.models import Bar, MarketDataRequest
from backtester.data.providers.base import (
    BaseDataProvider,
    DataProviderConnectionError,
)


class BinanceDataProvider(BaseDataProvider):
    """Fetch historical OHLCV data from Binance Spot API."""

    BASE_URL = "https://api.binance.com"
    KLINES_ENDPOINT = "/api/v3/klines"
    MAX_LIMIT = 1000

    SUPPORTED_INTERVALS = {
        "1s",
        "1m",
        "3m",
        "5m",
        "15m",
        "30m",
        "1h",
        "2h",
        "4h",
        "6h",
        "8h",
        "12h",
        "1d",
        "3d",
        "1w",
        "1M",
    }

    def __init__(
        self,
        timeout: float = 10.0,
        max_retries: int = 3,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")

        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")

        self._timeout = timeout
        self._max_retries = max_retries
        self._session = requests.Session()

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

        self._validate_request(request)

        raw_klines = self._fetch_all_klines(
            request,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Backtest cancelled by user.")

        bars = self._convert_klines(
            raw_klines,
            request,
        )

        return bars

    def _validate_request(
        self,
        request: MarketDataRequest,
    ) -> None:
        if request.exchange.lower() != "binance":
            raise ValueError(
                "BinanceDataProvider only supports Binance exchange"
            )

        if request.timeframe not in self.SUPPORTED_INTERVALS:
            raise ValueError(
                f"Unsupported Binance interval: {request.timeframe}"
            )

        if request.symbol != request.symbol.upper():
            raise ValueError(
                "Symbol must be uppercase, e.g. BTCUSDT"
            )

    def _request_klines(self, params: dict) -> list:
        """Send an HTTP request to Binance and return its JSON response."""

        url = f"{self.BASE_URL}{self.KLINES_ENDPOINT}"

        retryable_statuses = {418, 429, 500, 502, 503, 504}

        for attempt in range(self._max_retries + 1):
            try:
                response = self._session.get(
                    url,
                    params=params,
                    timeout=self._timeout,
                )

                response.raise_for_status()

                data = response.json()

                if not isinstance(data, list):
                    raise ValueError(
                        "Unexpected Binance API response format"
                    )

                return data

            except requests.HTTPError as exc:
                status_code = exc.response.status_code

                if status_code not in retryable_statuses:
                    raise

                if attempt == self._max_retries:
                    raise

                retry_after = exc.response.headers.get("Retry-After")

                if retry_after is not None:
                    try:
                        delay = max(
                            0.0,
                            min(float(retry_after), 60.0),
                        )
                    except ValueError:
                        delay = min(2 ** attempt, 60.0)
                else:
                    delay = min(2 ** attempt, 60.0)

                time.sleep(delay)

            except requests.RequestException as exc:
                if attempt == self._max_retries:
                    raise DataProviderConnectionError(
                        f"Binance connection failed: {exc}"
                    ) from exc

                delay = min(2 ** attempt, 60.0)
                time.sleep(delay)

        raise RuntimeError("Binance request failed")

    def _fetch_all_klines(
        self,
        request: MarketDataRequest,
        progress_callback=None,
        cancel_event: Event | None = None,
    ) -> list:
        """Fetch all klines within the requested time range."""

        start_time_ms = int(
            request.start_time.timestamp() * 1000
        )
        end_time_ms = int(
            request.end_time.timestamp() * 1000
        )

        interval_seconds = {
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

        if request.timeframe == "1M":
            total_candles = None
        else:
            duration_seconds = (
                end_time_ms - start_time_ms
            ) / 1000

            total_candles = math.ceil(
                duration_seconds / interval_seconds[request.timeframe]
            )

        params = {
            "symbol": request.symbol,
            "interval": request.timeframe,
            "startTime": start_time_ms,
            "endTime": end_time_ms - 1,
            "limit": self.MAX_LIMIT,
        }

        all_klines = []

        while True:

            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Backtest cancelled by user.")

            page = self._request_klines(params)

            if not page:
                break

            if len(page) > self.MAX_LIMIT:
                raise ValueError(
                    "Binance returned more klines than the requested limit"
                )

            try:
                open_times = [int(kline[0]) for kline in page]
            except (IndexError, TypeError, ValueError) as exc:
                raise ValueError(
                    "Invalid Binance pagination response"
                ) from exc

            if open_times != sorted(open_times):
                raise ValueError(
                    "Binance klines are not sorted by open time"
                )

            last_open_time = open_times[-1]

            if all_klines:
                previous_open_time = int(all_klines[-1][0])

                if last_open_time <= previous_open_time:
                    raise ValueError(
                        "Binance pagination did not advance"
                    )

            all_klines.extend(page)

            if progress_callback is not None:
                progress_callback(
                    len(all_klines),
                    total_candles,
                )

            if last_open_time >= end_time_ms - 1:
                break

            if len(page) < self.MAX_LIMIT:
                break

            params["startTime"] = last_open_time + 1

        return all_klines

    def _convert_klines(
        self,
        klines: list,
        request: MarketDataRequest,
    ) -> list[Bar]:
        """Convert Binance Klines into standardized Bar objects."""

        bars = []
        current_time_ms = int(
            datetime.now(timezone.utc).timestamp() * 1000
        )

        start_time_ms = int(
            request.start_time.timestamp() * 1000
        )
        end_time_ms = int(
            request.end_time.timestamp() * 1000
        )

        for row_number, kline in enumerate(klines):
            try:
                if len(kline) < 7:
                    raise ValueError(
                        "Kline must contain at least 7 fields"
                    )

                open_time_ms = int(kline[0])
                close_time_ms = int(kline[6])

                # Keep only candles within the requested range.
                if not (
                    start_time_ms
                    <= open_time_ms
                    < end_time_ms
                ):
                    continue

                # Ignore candles that have not fully closed.
                if close_time_ms >= current_time_ms:
                    continue

                timestamp = datetime.fromtimestamp(
                    open_time_ms / 1000,
                    tz=timezone.utc,
                )

                bar = Bar(
                    timestamp=timestamp,
                    open=float(kline[1]),
                    high=float(kline[2]),
                    low=float(kline[3]),
                    close=float(kline[4]),
                    volume=float(kline[5]),
                )

                bars.append(bar)

            except (IndexError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid Binance kline at index {row_number}: {exc}"
                ) from exc

        bars.sort(key=lambda bar: bar.timestamp)

        timestamps = [bar.timestamp for bar in bars]

        if len(timestamps) != len(set(timestamps)):
            raise ValueError(
                "Binance returned duplicate candle timestamps"
            )

        if not bars:
            raise ValueError("No closed market data found")

        return bars

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self._session.close()

    def __enter__(self) -> "BinanceDataProvider":
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()
