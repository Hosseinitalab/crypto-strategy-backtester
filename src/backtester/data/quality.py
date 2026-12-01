
from dataclasses import dataclass


@dataclass(frozen=True)
class DataQualityReport:

    gap_count: int
    missing_candles: int
    irregular_intervals: int
    total_bars: int
    expected_candles: int
    missing_start_candles: int = 0
    missing_end_candles: int = 0

    def __post_init__(self) -> None:

        integer_fields = (
            "gap_count",
            "missing_candles",
            "irregular_intervals",
            "total_bars",
            "expected_candles",
            "missing_start_candles",
            "missing_end_candles",
        )

        for field_name in integer_fields:
            value = getattr(self, field_name)

            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{field_name} must be an integer"
                )

            if value < 0:
                raise ValueError(
                    f"{field_name} cannot be negative"
                )

        if self.total_bars > self.expected_candles:
            raise ValueError(
                "total_bars cannot exceed expected_candles"
            )

        if (
            self.missing_start_candles
            + self.missing_end_candles
            > self.expected_candles
        ):
            raise ValueError(
                "Missing boundary candles exceed expected_candles"
            )

        total_missing = (
            self.missing_start_candles
            + self.missing_candles
            + self.missing_end_candles
        )

        actual_missing = (
            self.expected_candles - self.total_bars
        )

        if total_missing != actual_missing:
            raise ValueError(
                "Missing candle counts do not match "
                "expected and received candle counts"
            )

        if self.gap_count > self.missing_candles:
            raise ValueError(
                "gap_count cannot exceed missing_candles"
            )

    @property
    def is_valid(self) -> bool:
        return (
            self.gap_count == 0
            and self.missing_candles == 0
            and self.missing_start_candles == 0
            and self.missing_end_candles == 0
            and self.irregular_intervals == 0
        )

    @property
    def missing_percentage(self) -> float:

        if self.expected_candles == 0:
            return 0.0

        missing = self.expected_candles - self.total_bars

        return missing / self.expected_candles * 100


class DataQualityError(ValueError):

    def __init__(self, report: DataQualityReport) -> None:

        if not isinstance(report, DataQualityReport):
            raise TypeError(
                "report must be a DataQualityReport"
            )

        self.report = report

        super().__init__(
            "Market data quality check failed. "
            f"Received {report.total_bars} out of "
            f"{report.expected_candles} expected candles. "
            f"Internal gaps: {report.gap_count}. "
            f"Missing candles: {report.missing_candles}. "
            f"Missing at start: {report.missing_start_candles}. "
            f"Missing at end: {report.missing_end_candles}. "
            f"Irregular intervals: {report.irregular_intervals}."
        )
