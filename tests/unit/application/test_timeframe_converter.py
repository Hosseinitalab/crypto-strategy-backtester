
import pytest
from datetime import timedelta

from backtester.application.timeframe_converter import TimeframeConverter


@pytest.mark.parametrize(
    ("timeframe", "expected"),
    [
        ("1s", timedelta(seconds=1)),
        ("1m", timedelta(minutes=1)),
        ("5m", timedelta(minutes=5)),
        ("15m", timedelta(minutes=15)),
        ("1h", timedelta(hours=1)),
        ("4h", timedelta(hours=4)),
        ("1d", timedelta(days=1)),
        ("3d", timedelta(days=3)),
        ("1w", timedelta(weeks=1)),
    ],
)
def test_to_duration_returns_correct_duration(
    timeframe: str,
    expected: timedelta,
) -> None:
    assert TimeframeConverter.to_duration(timeframe) == expected


@pytest.mark.parametrize(
    "timeframe",
    [
        "1M",
        "2M",
        "10m",
        "2w",
        "1y",
        "",
    ],
)
def test_to_duration_rejects_unsupported_timeframes(
    timeframe: str,
) -> None:
    with pytest.raises(ValueError):
        TimeframeConverter.to_duration(timeframe)


@pytest.mark.parametrize(
    "timeframe",
    [
        None,
        1,
        1.5,
        True,
    ],
)
def test_to_duration_rejects_non_string_input(
    timeframe: object,
) -> None:
    with pytest.raises(TypeError):
        TimeframeConverter.to_duration(timeframe)
