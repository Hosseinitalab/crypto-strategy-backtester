
import pickle

from backtester.indicators.engine import FrozenMapping, IndicatorEngineState
from datetime import datetime, timezone

from backtester.data.models import Bar
from backtester.indicators.engine import IndicatorEngine
from backtester.indicators.moving_average import (
    SMA,
    SMAParameters,
)
from backtester.indicators.exponential_moving_average import (
    EMA,
    EMAParameters,
)
from backtester.indicators.relative_strength_index import (
    RSI,
    RSIParameters,
)
from backtester.indicators.moving_average_convergence_divergence import (
    MACD,
    MACDParameters,
)
from backtester.indicators.bollinger_bands import (
    BollingerBands,
    BollingerParameters,
)
from backtester.indicators.donchian_channel import (
    DonchianChannel,
    DonchianParameters,
)


def test_frozen_mapping_pickle_round_trip():

    original = FrozenMapping(
        (
            ("first", 10),
            ("second", 20),
        )
    )

    restored = pickle.loads(pickle.dumps(original))

    assert restored == original
    assert restored["first"] == 10
    assert restored["second"] == 20


def test_indicator_engine_state_pickle_round_trip():

    original = IndicatorEngineState(
        indicator_states=FrozenMapping(
            (
                ("sma", {"values": (10.0, 20.0)}),
            )
        ),
        outputs=FrozenMapping(
            (
                ("sma", None),
            )
        ),
    )

    restored = pickle.loads(pickle.dumps(original))

    assert restored == original
    assert restored.indicator_states["sma"] == {
        "values": (10.0, 20.0)
    }
    assert restored.outputs["sma"] is None


def test_indicator_engine_pickle_round_trip():

    engine = IndicatorEngine()

    engine.register("sma", SMA(SMAParameters(period=3)))
    engine.register("ema", EMA(EMAParameters(period=3)))
    engine.register("rsi", RSI(RSIParameters(period=3)))
    engine.register("macd", MACD(MACDParameters(
        fast_period=2,
        slow_period=3,
        signal_period=2,
    )))
    engine.register(
        "bollinger",
        BollingerBands(BollingerParameters(period=3)),
    )
    engine.register(
        "donchian",
        DonchianChannel(DonchianParameters(period=3)),
    )

    for index in range(5):

        price = 100.0 + index

        bar = Bar(
            timestamp=datetime.fromtimestamp(
                1000 + index,
                tz=timezone.utc,
            ),
            open=price,
            high=price + 2,
            low=price - 2,
            close=price + 1,
            volume=1000.0,
        )

        engine.update(bar, group_id="BTCUSDT_1h")

    original_state = engine.get_state()

    serialized = pickle.dumps(original_state)
    restored_state = pickle.loads(serialized)

    assert restored_state == original_state

    restored_engine = IndicatorEngine()

    restored_engine.register("sma", SMA(SMAParameters(period=3)))
    restored_engine.register("ema", EMA(EMAParameters(period=3)))
    restored_engine.register("rsi", RSI(RSIParameters(period=3)))
    restored_engine.register("macd", MACD(MACDParameters(
        fast_period=2,
        slow_period=3,
        signal_period=2,
    )))
    restored_engine.register(
        "bollinger",
        BollingerBands(BollingerParameters(period=3)),
    )
    restored_engine.register(
        "donchian",
        DonchianChannel(DonchianParameters(period=3)),
    )

    restored_engine.set_state(restored_state)

    assert restored_engine.get_state() == original_state
    assert restored_engine.get_all() == engine.get_all()


def test_indicator_engine_continues_identically_after_restoration():

    original_engine = IndicatorEngine()

    original_engine.register("sma", SMA(SMAParameters(period=3)))
    original_engine.register("ema", EMA(EMAParameters(period=3)))
    original_engine.register("rsi", RSI(RSIParameters(period=3)))
    original_engine.register(
        "macd",
        MACD(MACDParameters(
            fast_period=2,
            slow_period=3,
            signal_period=2,
        )),
    )
    original_engine.register(
        "bollinger",
        BollingerBands(BollingerParameters(period=3)),
    )
    original_engine.register(
        "donchian",
        DonchianChannel(DonchianParameters(period=3)),
    )

    for index in range(5):
        price = 100.0 + index

        original_engine.update(
            Bar(
                timestamp=datetime.fromtimestamp(
                    1000 + index,
                    tz=timezone.utc,
                ),
                open=price,
                high=price + 2,
                low=price - 2,
                close=price + 1,
                volume=1000.0,
            ), 
            group_id="BTCUSDT_1h"
        )

    restored_engine = IndicatorEngine()

    restored_engine.register("sma", SMA(SMAParameters(period=3)))
    restored_engine.register("ema", EMA(EMAParameters(period=3)))
    restored_engine.register("rsi", RSI(RSIParameters(period=3)))
    restored_engine.register(
        "macd",
        MACD(MACDParameters(
            fast_period=2,
            slow_period=3,
            signal_period=2,
        )),
    )
    restored_engine.register(
        "bollinger",
        BollingerBands(BollingerParameters(period=3)),
    )
    restored_engine.register(
        "donchian",
        DonchianChannel(DonchianParameters(period=3)),
    )

    restored_state = pickle.loads(
        pickle.dumps(original_engine.get_state())
    )

    restored_engine.set_state(restored_state)

    for index in range(5, 10):
        price = 100.0 + index

        bar = Bar(
            timestamp=datetime.fromtimestamp(
                1000 + index,
                tz=timezone.utc,
            ),
            open=price,
            high=price + 2,
            low=price - 2,
            close=price + 1,
            volume=1000.0,
        )

        original_outputs = original_engine.update(bar, group_id="BTCUSDT_1h")
        restored_outputs = restored_engine.update(bar, group_id="BTCUSDT_1h")

        assert restored_outputs == original_outputs

    assert restored_engine.get_state() == original_engine.get_state()


