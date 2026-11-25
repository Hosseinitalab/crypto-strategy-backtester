import pandas as pd
import pytest

try:
    from strategies import Strategy
except ModuleNotFoundError:
    Strategy = None


if Strategy is not None:

    class DummyStrategy(Strategy):

        _STRATEGY_NAME = "Dummy"

        def _get_entry_signal(self, i):
            return None

    @pytest.fixture
    def dummy_strategy():

        class DummyInfo:
            indicator_data = pd.DataFrame()
            _requested_start = pd.Timestamp("2022-01-01", tz="UTC")
            _requested_stop = pd.Timestamp("2023-01-01", tz="UTC")
            _ready = True
            timeframe = "1h"
            timeframe_delta = pd.Timedelta(hours=1)

        return DummyStrategy(DummyInfo())

    class SignalStrategy(Strategy):

        _STRATEGY_NAME = "Signal"

        def __init__(self, info):
            super().__init__(info)
            self.entry_signals = {}

        def _get_entry_signal(self, i):
            return self.entry_signals.get(i)

        def _get_exit_signal(self, i, tp, sl):
            return None

        def _get_pre_open_exit_signal(self, i):
            return None

        def _get_entry_candle_exit_signal(self, i, tp, sl):
            return None

    @pytest.fixture
    def signal_strategy():

        class DummyInfo:
            indicator_data = pd.DataFrame()
            _requested_start = pd.Timestamp("2022-01-01", tz="UTC")
            _requested_stop = pd.Timestamp("2023-01-01", tz="UTC")
            _ready = True
            timeframe = "1h"
            timeframe_delta = pd.Timedelta(hours=1)

        return SignalStrategy(DummyInfo())
    