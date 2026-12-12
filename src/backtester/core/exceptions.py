
class BacktesterError(Exception):
    """Base exception for the backtesting system."""


class DataError(BacktesterError):
    """Base exception for market data errors."""


class InvalidBarError(DataError):
    """Invalid market bar."""


class DataSequenceError(DataError):
    """Invalid market data sequence."""


class InvalidParameterError(BacktesterError):
    """Invalid parameter supplied to a system component."""


class InvalidStateError(BacktesterError):
    """Operation is incompatible with the current system state."""


class IndicatorError(BacktesterError):
    """Base exception for indicator errors."""


class IndicatorCalculationError(IndicatorError):
    """Indicator calculation failed."""
