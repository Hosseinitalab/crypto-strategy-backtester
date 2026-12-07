from backtester.application.models import BacktestRunResult
from backtester.persistence.json_codec import (
    encode_backtest_run_result,
    decode_backtest_run_result,
)
from datetime import datetime, timezone
import dataclasses
import pytest
import json

from backtester.core.signals import PositionSide, Signal, SignalType
from backtester.engine.models import PendingOrder, OrderAction
from backtester.portfolio.position import Position
from backtester.persistence.json_codec import (
    _encode_value,
    _decode_value,
)
from backtester.portfolio.models import ExitReason, MarginMode



def test_backtest_run_result_round_trip(
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    original_result = BacktestRunResult(
        backtest=valid_backtest_result,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    encoded = encode_backtest_run_result(original_result)
    decoded = decode_backtest_run_result(encoded)

    assert isinstance(decoded, BacktestRunResult)
    assert decoded == original_result


def test_backtest_run_result_round_trip_preserves_nested_types(
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    original_result = BacktestRunResult(
        backtest=valid_backtest_result,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    encoded = encode_backtest_run_result(original_result)
    decoded = decode_backtest_run_result(encoded)

    assert type(decoded.backtest.metadata.config) is type(
        original_result.backtest.metadata.config
    )

    assert type(decoded.backtest.trades[0].exit_reason) is type(
        original_result.backtest.trades[0].exit_reason
    )

    assert type(decoded.backtest.trades[0].trade_id) is type(
        original_result.backtest.trades[0].trade_id
    )

    assert isinstance(decoded.backtest.equity_curve, tuple)
    assert isinstance(decoded.backtest.metadata.strategy_parameters, tuple)
    assert isinstance(decoded.backtest.metadata.indicator_configurations, tuple)


def test_round_trip_preserves_position_and_pending_order(
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)

    position = Position(
        side=PositionSide.LONG,
        quantity=1.0,
        entry_price=100.0,
        entry_timestamp=timestamp,
        entry_signal_timestamp=timestamp,
        entry_requested_price=100.0,
        entry_slippage=0.0,
        entry_commission=0.1,
        stop_loss=95.0,
        take_profit=110.0,
        leverage=1.0,
    )

    signal = Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=timestamp,
        price=100.0,
        stop_loss=95.0,
        take_profit=110.0,
    )

    pending_order = PendingOrder(
        signal=signal,
        created_at=timestamp,
        action=OrderAction.OPEN,
    )

    backtest = dataclasses.replace(
        valid_backtest_result,
        final_position=position,
        unfilled_orders=(pending_order,),
    )

    original_result = BacktestRunResult(
        backtest=backtest,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    encoded = encode_backtest_run_result(original_result)
    decoded = decode_backtest_run_result(encoded)

    assert decoded == original_result

    assert isinstance(decoded.backtest.final_position, Position)
    assert isinstance(decoded.backtest.unfilled_orders[0], PendingOrder)

    restored_order = decoded.backtest.unfilled_orders[0]

    assert isinstance(restored_order.signal, Signal)
    assert restored_order.action is OrderAction.OPEN
    assert restored_order.signal.signal_type is SignalType.ENTRY


def test_decode_rejects_unsupported_schema_version():
    payload = '{"schema_version": 2, "data": {}}'

    with pytest.raises(ValueError, match="Unsupported JSON schema version"):
        decode_backtest_run_result(payload)


def test_decode_rejects_invalid_json():
    payload = '{"schema_version": 1, "data":'

    with pytest.raises(json.JSONDecodeError):
        decode_backtest_run_result(payload)


def test_dictionary_with_reserved_key_round_trip():
    original = {
        "__type__": "datetime",
        "value": "this is ordinary dictionary data",
        "nested": {
            "__type__": "tuple",
            "items": [1, 2, 3],
        },
    }

    encoded = _encode_value(original)
    decoded = _decode_value(encoded)

    assert decoded == original
    assert type(decoded) is dict
    assert type(decoded["nested"]) is dict


def test_round_trip_preserves_trade_liquidation_fee(
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    original_trade = valid_backtest_result.trades[0]

    updated_trade = dataclasses.replace(
        original_trade,
        exit_reason=ExitReason.LIQUIDATION,
        exit_signal_timestamp=None,
        exit_price=90.0,
        exit_requested_price=90.0,
        exit_slippage=0.0,
        liquidation_fee=0.25,
        insurance_fund_loss=0.0,
    )

    updated_backtest = dataclasses.replace(
        valid_backtest_result,
        trades=(updated_trade, *valid_backtest_result.trades[1:]),
    )

    original_result = BacktestRunResult(
        backtest=updated_backtest,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    encoded = encode_backtest_run_result(original_result)
    decoded = decode_backtest_run_result(encoded)

    assert decoded == original_result

    decoded_trade = decoded.backtest.trades[0]

    assert decoded_trade.exit_reason is ExitReason.LIQUIDATION
    assert decoded_trade.liquidation_fee == pytest.approx(0.25)
    assert decoded_trade.insurance_fund_loss == 0.0


def test_decode_old_trade_without_liquidation_fields(
    valid_backtest_result,
    valid_analytics_result,
    valid_backtest_configuration,
):
    original_result = BacktestRunResult(
        backtest=valid_backtest_result,
        analytics=valid_analytics_result,
        configuration=valid_backtest_configuration,
    )

    payload = json.loads(
        encode_backtest_run_result(original_result)
    )

    def remove_liquidation_fields(value):
        if isinstance(value, dict):
            if (
                value.get("__type__") == "dataclass"
                and value.get("class", "").endswith(".Trade")
            ):
                value["fields"].pop("liquidation_fee", None)
                value["fields"].pop("insurance_fund_loss", None)

            for item in value.values():
                remove_liquidation_fields(item)

        elif isinstance(value, list):
            for item in value:
                remove_liquidation_fields(item)

    remove_liquidation_fields(payload["data"])

    decoded = decode_backtest_run_result(json.dumps(payload))

    assert isinstance(decoded, BacktestRunResult)

    for trade in decoded.backtest.trades:
        assert trade.liquidation_fee == 0.0
        assert trade.insurance_fund_loss == 0.0


@pytest.mark.parametrize(
    "mode",
    [
        MarginMode.ISOLATED,
        MarginMode.CROSS,
    ],
)
def test_margin_mode_round_trip(mode):
    encoded = _encode_value(mode)
    decoded = _decode_value(encoded)

    assert decoded is mode
