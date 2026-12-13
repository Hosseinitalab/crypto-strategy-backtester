from datetime import timedelta, timezone, datetime

from backtester.data.models import Bar, MarketDataRequest
from backtester.application.timeframe_converter import TimeframeConverter
from backtester.data.quality import DataQualityReport
from backtester.data.cache.market_data_cache import MarketDataCache
from backtester.data.providers.base import (
    BaseDataProvider,
    DataProviderConnectionError,
)



class MarketDataService:
    """Coordinate market data retrieval from different providers."""

    def __init__(
        self,
        provider: BaseDataProvider,
        cache: MarketDataCache | None = None,
    ) -> None:

        if not isinstance(provider, BaseDataProvider):
            raise TypeError(
                "provider must be a BaseDataProvider"
            )

        if cache is not None and not isinstance(
            cache,
            MarketDataCache,
        ):
            raise TypeError(
                "cache must be a MarketDataCache or None"
            )

        self._provider = provider
        self._cache = cache

    def load(
        self,
        request: MarketDataRequest,
        progress_callback=None,
        cancel_event=None,
    ) -> list[Bar]:
        """Load market data using cache when available."""

        if not isinstance(request, MarketDataRequest):
            raise TypeError(
                "request must be a MarketDataRequest"
            )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError(
                "Backtest cancelled by user."
            )

        # Preserve the original behavior when caching is unavailable.
        if (
            self._cache is None
            or request.exchange.lower() != "binance"
        ):
            bars = list(
                self._provider.fetch(
                    request,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                )
            )

            if not bars:
                raise ValueError(
                    "Provider returned no market data"
                )

            if not all(isinstance(bar, Bar) for bar in bars):
                raise TypeError(
                    "Provider must return an iterable of Bar objects"
                )

            return bars

        duration = TimeframeConverter.to_duration(
            request.timeframe
        )

        expected_timestamps = self._get_expected_timestamps(
            request
        )

        if not expected_timestamps:
            raise ValueError(
                "No closed candles found in the requested range."
            )

        exchange = request.exchange.lower()

        cached_timestamps = self._cache.get_cached_timestamps(
            exchange=exchange,
            symbol=request.symbol,
            timeframe=request.timeframe,
            start_time=expected_timestamps[0],
            end_time=expected_timestamps[-1] + duration,
        )

        # Refresh the latest two closed candles near the current time.
        now = datetime.now(timezone.utc)

        refresh_boundary = (
            self._floor_timestamp(
                now,
                duration,
                request.timeframe,
            )
            - 2 * duration
        )

        refresh_timestamps = {
            int(timestamp.timestamp() * 1000)
            for timestamp in expected_timestamps
            if timestamp >= refresh_boundary
        }

        # Keep existing cached candles while refreshing them.
        cached_timestamps_for_fetch = (
            cached_timestamps - refresh_timestamps
        )

        missing_ranges = self._get_missing_ranges(
            expected_timestamps=expected_timestamps,
            cached_timestamps=cached_timestamps_for_fetch,
            duration=duration,
        )

        try:
            self._fetch_missing_ranges(
                request=request,
                missing_ranges=missing_ranges,
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )

        except DataProviderConnectionError as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError(
                    "Backtest cancelled by user."
                ) from exc

            self._raise_if_cache_incomplete(
                exchange=exchange,
                symbol=request.symbol,
                timeframe=request.timeframe,
                expected_timestamps=expected_timestamps,
                duration=duration,
                cause=exc,
            )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError(
                "Backtest cancelled by user."
            )

        bars = self._cache.load(
            exchange=exchange,
            symbol=request.symbol,
            timeframe=request.timeframe,
            start_time=request.start_time,
            end_time=request.end_time,
        )

        if not bars:
            raise ValueError(
                "No market data found in cache after loading."
            )

        self._raise_if_cache_incomplete(
            exchange=exchange,
            symbol=request.symbol,
            timeframe=request.timeframe,
            expected_timestamps=expected_timestamps,
            duration=duration,
        )

        return bars

    def analyze_data_quality(
        self,
        bars: list[Bar],
        request: MarketDataRequest,
    ) -> DataQualityReport:
        """Analyze data continuity and requested range coverage."""

        if not isinstance(request, MarketDataRequest):
            raise TypeError("request must be a MarketDataRequest")

        if not isinstance(bars, (list, tuple)):
            raise TypeError("bars must be a list or tuple")

        if not all(isinstance(bar, Bar) for bar in bars):
            raise TypeError("bars must contain only Bar objects")

        duration = TimeframeConverter.to_duration(request.timeframe)

        start = request.start_time.astimezone(timezone.utc)
        end = request.end_time.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)

        # Only candles that should already be closed are expected.
        effective_end = min(
            end,
            self._floor_timestamp(
                now,
                duration,
                request.timeframe,
            ),
        )

        first_expected = self._first_expected_timestamp(
            start,
            duration,
            request.timeframe,
        )

        if first_expected >= effective_end:
            expected_candles = 0
        else:
            expected_candles = int(
                (
                    effective_end
                    - first_expected
                    + duration
                    - timedelta(microseconds=1)
                ) // duration
            )

        valid_indices = set()
        irregular_intervals = 0

        for bar in bars:
            timestamp = bar.timestamp.astimezone(timezone.utc)
            elapsed = timestamp - first_expected

            if (
                elapsed < timedelta(0)
                or timestamp >= effective_end
                or elapsed % duration != timedelta(0)
            ):
                irregular_intervals += 1
                continue

            index = elapsed // duration

            if index in valid_indices:
                irregular_intervals += 1
                continue

            valid_indices.add(index)

        sorted_indices = sorted(valid_indices)

        gap_count = 0
        missing_candles = 0

        for previous, current in zip(
            sorted_indices,
            sorted_indices[1:],
        ):
            missing = current - previous - 1

            if missing > 0:
                gap_count += 1
                missing_candles += missing

        if sorted_indices:
            missing_start_candles = sorted_indices[0]
            missing_end_candles = (
                expected_candles - 1 - sorted_indices[-1]
            )
        else:
            missing_start_candles = expected_candles
            missing_end_candles = 0

        return DataQualityReport(
            gap_count=gap_count,
            missing_candles=missing_candles,
            irregular_intervals=irregular_intervals,
            total_bars=len(valid_indices),
            expected_candles=expected_candles,
            missing_start_candles=missing_start_candles,
            missing_end_candles=missing_end_candles,
        )

    def _get_expected_timestamps(
        self,
        request: MarketDataRequest,
    ) -> list[datetime]:
        duration = TimeframeConverter.to_duration(
            request.timeframe
        )

        start = request.start_time.astimezone(timezone.utc)
        end = request.end_time.astimezone(timezone.utc)
        now = datetime.now(timezone.utc)

        effective_end = min(
            end,
            self._floor_timestamp(
                now,
                duration,
                request.timeframe,
            ),
        )

        first_expected = self._first_expected_timestamp(
            start,
            duration,
            request.timeframe,
        )

        if first_expected >= effective_end:
            return []

        timestamps = []
        current = first_expected

        while current < effective_end:
            timestamps.append(current)
            current += duration

        return timestamps

    def _get_missing_ranges(
        self,
        expected_timestamps: list[datetime],
        cached_timestamps: set[int],
        duration: timedelta,
    ) -> list[tuple[datetime, datetime]]:
        missing_ranges = []
        range_start = None
        previous_missing = None

        for timestamp in expected_timestamps:
            timestamp_ms = int(timestamp.timestamp() * 1000)

            if timestamp_ms not in cached_timestamps:
                if range_start is None:
                    range_start = timestamp

                previous_missing = timestamp

            elif range_start is not None:
                missing_ranges.append(
                    (
                        range_start,
                        previous_missing + duration,
                    )
                )

                range_start = None
                previous_missing = None

        if range_start is not None:
            missing_ranges.append(
                (
                    range_start,
                    previous_missing + duration,
                )
            )

        return missing_ranges

    def _fetch_missing_ranges(
        self,
        request: MarketDataRequest,
        missing_ranges: list[tuple[datetime, datetime]],
        progress_callback=None,
        cancel_event=None,
    ) -> list[Bar]:
        if self._cache is None:
            raise RuntimeError(
                "Market data cache is not configured."
            )

        downloaded_bars = []

        for start_time, end_time in missing_ranges:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError(
                    "Backtest cancelled by user."
                )

            range_request = MarketDataRequest(
                symbol=request.symbol,
                exchange=request.exchange,
                timeframe=request.timeframe,
                start_time=start_time,
                end_time=end_time,
            )

            bars = list(
                self._provider.fetch(
                    range_request,
                    progress_callback=progress_callback,
                    cancel_event=cancel_event,
                )
            )

            if not all(isinstance(bar, Bar) for bar in bars):
                raise TypeError(
                    "Provider must return an iterable of Bar objects"
                )

            self._cache.save(
                exchange=request.exchange.lower(),
                symbol=request.symbol,
                timeframe=request.timeframe,
                bars=bars,
            )

            downloaded_bars.extend(bars)

        return downloaded_bars

    def _raise_if_cache_incomplete(
        self,
        exchange: str,
        symbol: str,
        timeframe: str,
        expected_timestamps: list[datetime],
        duration: timedelta,
        cause: Exception | None = None,
    ) -> None:
        """Raise an error if the cache does not cover all expected candles."""

        cached_timestamps = self._cache.get_cached_timestamps(
            exchange=exchange,
            symbol=symbol,
            timeframe=timeframe,
            start_time=expected_timestamps[0],
            end_time=expected_timestamps[-1] + duration,
        )

        expected_timestamp_ms = {
            int(timestamp.timestamp() * 1000)
            for timestamp in expected_timestamps
        }

        missing_timestamps = (
            expected_timestamp_ms - cached_timestamps
        )

        if not missing_timestamps:
            return

        first_missing = datetime.fromtimestamp(
            min(missing_timestamps) / 1000,
            tz=timezone.utc,
        )

        error = RuntimeError(
            "Unable to obtain complete market data, "
            "and the cache is incomplete. "
            f"Missing {len(missing_timestamps)} candles. "
            f"First missing candle: {first_missing.isoformat()}."
        )

        if cause is not None:
            raise error from cause

        raise error

    @staticmethod
    def _floor_timestamp(
        timestamp: datetime,
        duration: timedelta,
        timeframe: str,
    ) -> datetime:
        """Find the latest timeframe boundary at or before timestamp."""

        anchor = datetime(1970, 1, 1, tzinfo=timezone.utc)

        if timeframe == "1w":
            anchor = datetime(1970, 1, 5, tzinfo=timezone.utc)

        elapsed = timestamp - anchor
        periods = elapsed // duration

        return anchor + periods * duration

    @staticmethod
    def _first_expected_timestamp(
        start: datetime,
        duration: timedelta,
        timeframe: str,
    ) -> datetime:
        """Find the first timeframe boundary at or after start."""

        anchor = datetime(1970, 1, 1, tzinfo=timezone.utc)

        # Binance weekly candles start on Monday at 00:00 UTC.
        if timeframe == "1w":
            anchor = datetime(1970, 1, 5, tzinfo=timezone.utc)

        elapsed = start - anchor
        remainder = elapsed % duration

        if remainder == timedelta(0):
            return start

        return start + (duration - remainder)
