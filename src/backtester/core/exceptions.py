class BacktesterError(Exception):
    """Base exception for the backtesting system."""


class DataError(BacktesterError):
    """Base exception for market data errors."""


class InvalidBarError(DataError):
    """Invalid market bar."""


class IndicatorError(BacktesterError):
    """Base exception for indicator errors."""


class InvalidParameterError(IndicatorError):
    """Invalid indicator parameters."""


class InvalidStateError(IndicatorError):
    """Invalid indicator state."""


class IndicatorCalculationError(IndicatorError):
    """Indicator calculation failed."""


class DataSequenceError(DataError):
    """Invalid market data sequence."""