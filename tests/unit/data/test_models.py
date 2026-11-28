
import pytest

from backtester.data.models import MarketDataInfo


class TestMarketDataInfo:

    def test_create_valid_market_data_info(self):
        info = MarketDataInfo(
            symbol="BTCUSDT",
            exchange="Binance",
            timeframe="1h",
        )

        assert info.symbol == "BTCUSDT"
        assert info.exchange == "Binance"
        assert info.timeframe == "1h"

    @pytest.mark.parametrize(
        "field_name, value",
        [
            ("symbol", 123),
            ("exchange", 123),
            ("timeframe", 123),
        ],
    )
    def test_fields_must_be_strings(self, field_name, value):
        values = {
            "symbol": "BTCUSDT",
            "exchange": "Binance",
            "timeframe": "1h",
        }
        values[field_name] = value

        with pytest.raises(TypeError):
            MarketDataInfo(**values)

    @pytest.mark.parametrize(
        "field_name",
        ["symbol", "exchange", "timeframe"],
    )
    @pytest.mark.parametrize("value", ["", " ", "   "])
    def test_fields_cannot_be_empty(self, field_name, value):
        values = {
            "symbol": "BTCUSDT",
            "exchange": "Binance",
            "timeframe": "1h",
        }
        values[field_name] = value

        with pytest.raises(ValueError):
            MarketDataInfo(**values)

    def test_instance_is_immutable(self):
        info = MarketDataInfo(
            symbol="BTCUSDT",
            exchange="Binance",
            timeframe="1h",
        )

        with pytest.raises(AttributeError):
            info.symbol = "ETHUSDT"
