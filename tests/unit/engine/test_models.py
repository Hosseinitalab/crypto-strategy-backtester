from datetime import datetime, timezone
from dataclasses import FrozenInstanceError, replace
import pytest

from backtester.core.signals import Signal, SignalType, PositionSide
from backtester.data.models import MarketDataInfo
from backtester.engine.config import BacktestConfig
from backtester.engine.models import (
    BacktestMetadata,
    BacktestResult,
    OrderAction,
    PendingOrder,
)
from backtester.portfolio.models import EquityPoint, Trade
from backtester.portfolio.position import Position


@pytest.fixture
def valid_signal():
    return Signal(
        signal_type=SignalType.ENTRY,
        side=PositionSide.LONG,
        timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
        price=100.0,
        stop_loss=95.0,
    )

@pytest.fixture
def valid_position():
    return Position(
        side=PositionSide.LONG,
        quantity=1.0,
        entry_price=100.0,
        entry_timestamp=datetime(
            2026, 1, 1, tzinfo=timezone.utc
        ),
        entry_commission=0.1,
        stop_loss=95.0,
        take_profit=110.0,
        leverage=1.0,
        entry_signal_timestamp=datetime(
            2026, 1, 1, tzinfo=timezone.utc
        ),
        entry_requested_price=100.0,
        entry_slippage=0.0,
    )

@pytest.fixture
def valid_pending_order(valid_signal):
    return PendingOrder(
        signal=valid_signal,
        created_at=datetime(2026, 1, 1, 0, 1, tzinfo=timezone.utc),
        action=OrderAction.OPEN,
    )


class TestOrderAction:

    def test_order_action_values(self):
        assert OrderAction.OPEN.value == "open"
        assert OrderAction.CLOSE.value == "close"


class TestPendingOrder:

    def test_valid_pending_order(self, valid_pending_order, valid_signal):
        assert valid_pending_order.signal == valid_signal
        assert valid_pending_order.action == OrderAction.OPEN
        assert valid_pending_order.created_at == datetime(
            2026, 1, 1, 0, 1, tzinfo=timezone.utc
        )

    def test_pending_order_is_immutable(self, valid_pending_order):
        with pytest.raises(FrozenInstanceError):
            valid_pending_order.action = OrderAction.CLOSE

    def test_invalid_signal_type(self):
        with pytest.raises(TypeError, match="signal must be a Signal"):
            PendingOrder(
                signal="invalid",
                created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                action=OrderAction.OPEN,
            )

    def test_invalid_created_at_type(self, valid_signal):
        with pytest.raises(TypeError, match="created_at must be a datetime"):
            PendingOrder(
                signal=valid_signal,
                created_at="2026-01-01",
                action=OrderAction.OPEN,
            )

    @pytest.mark.parametrize(
        "timestamp",
        [
            datetime(2026, 1, 1),
            datetime(2026, 1, 1, tzinfo=None),
        ],
    )
    def test_naive_created_at(self, valid_signal, timestamp):
        with pytest.raises(ValueError, match="timezone-aware"):
            PendingOrder(
                signal=valid_signal,
                created_at=timestamp,
                action=OrderAction.OPEN,
            )

    def test_invalid_action_type(self, valid_signal):
        with pytest.raises(TypeError, match="action must be an OrderAction"):
            PendingOrder(
                signal=valid_signal,
                created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                action="open",
            )


class TestBacktestResult:

    def test_valid_result(self, valid_backtest_result, valid_trade):
        result = valid_backtest_result

        assert result.initial_balance == 10_000.0
        assert result.final_balance == 10_009.79
        assert result.final_equity == 10_009.79
        assert result.trades == (valid_trade,)
        assert len(result.equity_curve) == 1
        assert result.unfilled_orders == ()

    def test_empty_result_collections(self, valid_backtest_metadata):
        result = BacktestResult(
            initial_balance=10_000.0,
            final_balance=10_000.0,
            final_equity=10_000.0,
            trades=(),
            equity_curve=(),
            unfilled_orders=(),
            metadata=valid_backtest_metadata,
            final_position=None,
            final_price=100.0,
        )

        assert result.trades == ()
        assert result.equity_curve == ()
        assert result.unfilled_orders == ()

    @pytest.mark.parametrize(
        "field,value",
        [
            ("initial_balance", 0),
            ("initial_balance", -100),
        ],
    )
    def test_invalid_balance_values(self, valid_backtest_metadata, field, value):
        kwargs = {
            "initial_balance": 10_000.0,
            "final_balance": 10_000.0,
            "final_equity": 10_000.0,
            "trades": (),
            "equity_curve": (),
            "unfilled_orders": (),
            "metadata": valid_backtest_metadata,
            "final_position": None,
            "final_price": 100.0,

        }

        kwargs[field] = value

        with pytest.raises(ValueError):
            BacktestResult(**kwargs)
    
    @pytest.mark.parametrize(
        "field,value",
        [
            ("initial_balance", True),
            ("final_balance", "1000"),
            ("final_equity", None),
        ],
    )
    def test_non_numeric_balance_values(self, valid_backtest_metadata, field, value):
        with pytest.raises(TypeError):
            BacktestResult(
                initial_balance=10_000.0,
                final_balance=10_000.0,
                final_equity=10_000.0,
                trades=(),
                equity_curve=(),
                unfilled_orders=(),
                metadata=valid_backtest_metadata,
                final_position=None,
                final_price=100.0,
                **{field: value},
            )

    @pytest.mark.parametrize(
        "field",
        ["initial_balance", "final_balance", "final_equity"],
    )
    @pytest.mark.parametrize(
        "value",
        [
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
    )
    def test_non_finite_balance_values(self, valid_backtest_metadata, field, value):
        kwargs = {
            "initial_balance": 10_000.0,
            "final_balance": 10_000.0,
            "final_equity": 10_000.0,
            "trades": (),
            "equity_curve": (),
            "unfilled_orders": (),
            "metadata": valid_backtest_metadata,
            "final_position": None,
            "final_price": 100.0,
        }

        kwargs[field] = value

        with pytest.raises(ValueError, match="must be finite"):
            BacktestResult(**kwargs)

    @pytest.mark.parametrize(
        "field",
        ["trades", "equity_curve", "unfilled_orders", "rejected_orders"]
    )
    def test_collections_must_be_tuples(self, valid_backtest_metadata, field):
        kwargs = {
            "initial_balance": 10_000.0,
            "final_balance": 10_000.0,
            "final_equity": 10_000.0,
            "trades": (),
            "equity_curve": (),
            "unfilled_orders": (),
            "metadata": valid_backtest_metadata,
            "final_position": None,
            "final_price": 100.0,
        }

        kwargs[field] = []

        with pytest.raises(TypeError, match="must be a tuple"):
            BacktestResult(**kwargs)

    @pytest.mark.parametrize(
        "field",
        ["trades", "equity_curve", "unfilled_orders", "rejected_orders"]
    )
    def test_invalid_collection_items(self, valid_backtest_metadata, field):
        kwargs = {
            "initial_balance": 10_000.0,
            "final_balance": 10_000.0,
            "final_equity": 10_000.0,
            "trades": (),
            "equity_curve": (),
            "unfilled_orders": (),
            "metadata": valid_backtest_metadata,
            "final_position": None,
            "final_price": 100.0,
        }

        kwargs[field] = ("invalid",)

        with pytest.raises(TypeError, match="All items"):
            BacktestResult(**kwargs)

    def test_result_is_immutable(self, valid_backtest_result):
        with pytest.raises(FrozenInstanceError):
            valid_backtest_result.final_balance = 500.0

    def test_negative_final_balance_is_allowed(self, valid_backtest_metadata):
        result = BacktestResult(
            initial_balance=1_000.0,
            final_balance=-200.0,
            final_equity=-200.0,
            trades=(),
            equity_curve=(),
            unfilled_orders=(),
            metadata=valid_backtest_metadata,
            final_position=None,
            final_price=100.0,
        )

        assert result.final_balance == -200.0

    def test_negative_final_equity_is_allowed(self, valid_backtest_metadata):
        result = BacktestResult(
            initial_balance=1_000.0,
            final_balance=500.0,
            final_equity=-100.0,
            trades=(),
            equity_curve=(),
            unfilled_orders=(),
            metadata=valid_backtest_metadata,
            final_position=None,
            final_price=100.0,
        )

        assert result.final_equity == -100.0

    @pytest.mark.parametrize(
        "field",
        ["initial_balance", "final_balance", "final_equity"],
    )
    def test_extremely_large_integer_values(self, valid_backtest_metadata, field):
        kwargs = {
            "initial_balance": 10_000.0,
            "final_balance": 10_000.0,
            "final_equity": 10_000.0,
            "trades": (),
            "equity_curve": (),
            "unfilled_orders": (),
            "metadata": valid_backtest_metadata,
            "final_position": None,
            "final_price": 100.0,
        }

        kwargs[field] = 10**1000

        with pytest.raises(ValueError, match="must be finite"):
            BacktestResult(**kwargs)

    @pytest.mark.parametrize(
        "value,exception,error",
        [
            (
                True,
                TypeError,
                "final_price must be numeric",
            ),
            (
                "100",
                TypeError,
                "final_price must be numeric",
            ),
            (
                float("inf"),
                ValueError,
                "final_price must be finite",
            ),
            (
                float("-inf"),
                ValueError,
                "final_price must be finite",
            ),
            (
                float("nan"),
                ValueError,
                "final_price must be finite",
            ),
            (
                0,
                ValueError,
                "final_price must be positive",
            ),
            (
                -100,
                ValueError,
                "final_price must be positive",
            ),
        ],
    )
    def test_final_price_validation(
        self,
        valid_backtest_metadata,
        value,
        exception,
        error,
    ):
        with pytest.raises(exception, match=error):
            BacktestResult(
                initial_balance=10_000.0,
                final_balance=10_000.0,
                final_equity=10_000.0,
                trades=(),
                equity_curve=(),
                unfilled_orders=(),
                metadata=valid_backtest_metadata,
                final_position=None,
                final_price=value,
            )

    def test_invalid_final_position_type(
        self,
        valid_backtest_metadata,
    ):
        with pytest.raises(
            TypeError,
            match="final_position must be a Position or None",
        ):
            BacktestResult(
                initial_balance=10_000.0,
                final_balance=10_000.0,
                final_equity=10_000.0,
                trades=(),
                equity_curve=(),
                unfilled_orders=(),
                metadata=valid_backtest_metadata,
                final_position="invalid",
                final_price=100.0,
            )

    def test_metadata_is_preserved(
        self,
        valid_backtest_result,
        valid_backtest_metadata,
    ):
        assert valid_backtest_result.metadata is valid_backtest_metadata

    def test_invalid_metadata_type(self, valid_backtest_metadata):
        with pytest.raises(
            TypeError,
            match="metadata must be a BacktestMetadata",
        ):
            BacktestResult(
                initial_balance=10_000.0,
                final_balance=10_000.0,
                final_equity=10_000.0,
                trades=(),
                equity_curve=(),
                unfilled_orders=(),
                metadata="invalid",
                final_position=None,
                final_price=100.0,
            )

    def test_valid_final_position(self, valid_backtest_metadata, valid_position):
        result = BacktestResult(
            initial_balance=10_000.0,
            final_balance=10_000.0,
            final_equity=10_000.0,
            final_position=valid_position,
            final_price=110.0,
            trades=(),
            equity_curve=(),
            unfilled_orders=(),
            metadata=valid_backtest_metadata,
        )

        assert result.final_position is valid_position
        assert result.final_price == 110.0

    def test_final_position_can_be_none(self, valid_backtest_result):
        assert valid_backtest_result.final_position is None

    @pytest.mark.parametrize(
        "value",
        [0, -1, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_final_price(self, valid_backtest_metadata, value):
        with pytest.raises(ValueError):
            BacktestResult(
                initial_balance=10_000.0,
                final_balance=10_000.0,
                final_equity=10_000.0,
                final_position=None,
                final_price=value,
                trades=(),
                equity_curve=(),
                unfilled_orders=(),
                metadata=valid_backtest_metadata,
            )

    @pytest.mark.parametrize(
        "value",
        [True, "100", None],
    )
    def test_non_numeric_final_price(self, valid_backtest_metadata, value):
        with pytest.raises(TypeError):
            BacktestResult(
                initial_balance=10_000.0,
                final_balance=10_000.0,
                final_equity=10_000.0,
                final_position=None,
                final_price=value,
                trades=(),
                equity_curve=(),
                unfilled_orders=(),
                metadata=valid_backtest_metadata,
            )

    def test_invalid_final_position_type(self, valid_backtest_metadata):
        with pytest.raises(TypeError, match="final_position"):
            BacktestResult(
                initial_balance=10_000.0,
                final_balance=10_000.0,
                final_equity=10_000.0,
                final_position="invalid",
                final_price=100.0,
                trades=(),
                equity_curve=(),
                unfilled_orders=(),
                metadata=valid_backtest_metadata,
            )

    def test_invalid_metadata_type(self):
        with pytest.raises(
            TypeError,
            match="metadata must be a BacktestMetadata instance",
        ):
            BacktestResult(
                initial_balance=10_000.0,
                final_balance=10_000.0,
                final_equity=10_000.0,
                trades=(),
                equity_curve=(),
                unfilled_orders=(),
                metadata=object(),
                final_position=None,
                final_price=100.0,
            )


class TestBacktestMetadata:

    def test_create_valid_metadata(self, valid_backtest_metadata):
        metadata = valid_backtest_metadata

        assert metadata.run_id
        assert metadata.strategy_name == "RSIThresholdCrossoverStrategy"

        assert metadata.strategy_parameters == (
            ("oversold_level", 30.0),
            ("overbought_level", 70.0),
        )

        assert metadata.indicator_configurations == (
            ("rsi", (("period", 14),)),
        )

        assert metadata.market_data.symbol == "BTCUSDT"
        assert metadata.market_data.exchange == "Binance"
        assert metadata.market_data.timeframe == "1h"

        assert metadata.group_id == "BTCUSDT_1h"
        assert metadata.config.group_id == metadata.group_id

    def test_run_ids_are_unique(
        self,
        valid_market_data,
        valid_backtest_config,
    ):
        kwargs = {
            "strategy_name": "RSIThresholdCrossoverStrategy",
            "strategy_parameters": (),
            "indicator_configurations": (),
            "market_data": valid_market_data,
            "config": valid_backtest_config,
            "data_start_time": datetime(
                2026, 1, 1, tzinfo=timezone.utc
            ),
            "data_end_time": datetime(
                2026, 1, 2, tzinfo=timezone.utc
            ),
        }

        first = BacktestMetadata.create(**kwargs)
        second = BacktestMetadata.create(**kwargs)

        assert first.run_id != second.run_id

    def test_created_at_is_timezone_aware(self, valid_backtest_metadata):
        assert valid_backtest_metadata.created_at.tzinfo is not None
        assert valid_backtest_metadata.created_at.utcoffset() is not None

    def test_metadata_is_immutable(self, valid_backtest_metadata):
        with pytest.raises(FrozenInstanceError):
            valid_backtest_metadata.strategy_name = "OtherStrategy"

    @pytest.mark.parametrize(
        "run_id,exception,error",
        [
            (123, TypeError, "run_id must be a string"),
            ("   ", ValueError, "run_id cannot be empty"),
        ],
    )
    def test_run_id_validation(
        self,
        valid_backtest_metadata,
        run_id,
        exception,
        error,
    ):
        with pytest.raises(exception, match=error):
            replace(valid_backtest_metadata, run_id=run_id)

    @pytest.mark.parametrize(
        "created_at,exception,error",
        [
            (
                "2026-01-01",
                TypeError,
                "created_at must be a datetime",
            ),
            (
                datetime(2026, 1, 1),
                ValueError,
                "created_at must be timezone-aware",
            ),
        ],
    )
    def test_created_at_validation(
        self,
        valid_backtest_metadata,
        created_at,
        exception,
        error,
    ):
        with pytest.raises(exception, match=error):
            replace(
                valid_backtest_metadata,
                created_at=created_at,
            )

    @pytest.mark.parametrize(
        "strategy_name,exception,error",
        [
            (
                123,
                TypeError,
                "strategy_name must be a string",
            ),
            (
                "   ",
                ValueError,
                "strategy_name cannot be empty",
            ),
        ],
    )
    def test_strategy_name_validation(
        self,
        valid_backtest_metadata,
        strategy_name,
        exception,
        error,
    ):
        with pytest.raises(exception, match=error):
            replace(
                valid_backtest_metadata,
                strategy_name=strategy_name,
            )

    @pytest.mark.parametrize(
        "field,value,error",
        [
            (
                "market_data",
                object(),
                "market_data must be a MarketDataInfo instance",
            ),
            (
                "config",
                object(),
                "config must be a BacktestConfig instance",
            ),
        ],
    )
    def test_dependency_types_are_validated(
        self,
        valid_backtest_metadata,
        field,
        value,
        error,
    ):
        with pytest.raises(TypeError, match=error):
            replace(
                valid_backtest_metadata,
                **{field: value},
            )

    def test_group_id_must_be_a_string(
        self,
        valid_backtest_metadata,
    ):
        with pytest.raises(
            TypeError,
            match="group_id must be a string",
        ):
            replace(
                valid_backtest_metadata,
                group_id=123,
            )

    def test_group_id_must_match_config(
        self,
        valid_backtest_metadata,
    ):
        with pytest.raises(
            ValueError,
            match="group_id must match config.group_id",
        ):
            replace(
                valid_backtest_metadata,
                group_id="different_group",
            )

    @pytest.mark.parametrize(
        "start_time,end_time",
        [
            (
                datetime(2026, 1, 1, tzinfo=timezone.utc),
                datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
            (
                datetime(2026, 1, 2, tzinfo=timezone.utc),
                datetime(2026, 1, 1, tzinfo=timezone.utc),
            ),
        ],
    )
    def test_data_start_time_must_be_earlier_than_end_time(
        self,
        valid_backtest_metadata,
        start_time,
        end_time,
    ):
        with pytest.raises(
            ValueError,
            match="data_start_time must be earlier than data_end_time",
        ):
            replace(
                valid_backtest_metadata,
                data_start_time=start_time,
                data_end_time=end_time,
            )

    @pytest.mark.parametrize(
        "field",
        ["data_start_time", "data_end_time"],
    )
    def test_data_times_must_be_datetime(
        self,
        valid_backtest_metadata,
        field,
    ):
        with pytest.raises(
            TypeError,
            match=f"{field} must be a datetime",
        ):
            replace(
                valid_backtest_metadata,
                **{field: "2026-01-01"},
            )

    @pytest.mark.parametrize(
        "field",
        ["data_start_time", "data_end_time"],
    )
    def test_data_times_must_be_timezone_aware(
        self,
        valid_backtest_metadata,
        field,
    ):
        with pytest.raises(
            ValueError,
            match=f"{field} must be timezone-aware",
        ):
            replace(
                valid_backtest_metadata,
                **{field: datetime(2026, 1, 1)},
            )

    @pytest.mark.parametrize(
        "field,value",
        [
            ("strategy_parameters", []),
            ("indicator_configurations", []),
        ],
    )
    def test_parameter_collections_must_be_tuples(
        self,
        valid_backtest_metadata,
        field,
        value,
    ):

        with pytest.raises(TypeError, match="must be a tuple"):
            replace(valid_backtest_metadata, **{field: value})

    @pytest.mark.parametrize(
        "field,value",
        [
            ("strategy_parameters", (("period", 14, 20),)),
            ("indicator_configurations", (("rsi",),)),
            ("strategy_parameters", (["period", 14],)),
        ],
    )
    def test_invalid_parameter_item_structure(
        self,
        valid_backtest_metadata,
        field,
        value,
    ):

        with pytest.raises(TypeError, match="key-value tuple"):
            replace(valid_backtest_metadata, **{field: value})

    @pytest.mark.parametrize(
        "field,value",
        [
            ("strategy_parameters", ((14, "value"),)),
            ("indicator_configurations", ((None, "value"),)),
        ],
    )
    def test_parameter_keys_must_be_strings(
        self,
        valid_backtest_metadata,
        field,
        value,
    ):

        with pytest.raises(TypeError, match="must be strings"):
            replace(valid_backtest_metadata, **{field: value})

    @pytest.mark.parametrize(
        "field,value",
        [
            ("strategy_parameters", (("", 14),)),
            ("indicator_configurations", (("   ", 14),)),
        ],
    )
    def test_parameter_keys_cannot_be_empty(
        self,
        valid_backtest_metadata,
        field,
        value,
    ):

        with pytest.raises(ValueError, match="cannot be empty"):
            replace(valid_backtest_metadata, **{field: value})

    @pytest.mark.parametrize(
        "field,value",
        [
            (
                "strategy_parameters",
                (("period", 14), ("period", 20)),
            ),
            (
                "indicator_configurations",
                (("rsi", 14), ("rsi", 21)),
            ),
        ],
    )
    def test_duplicate_parameter_keys_are_rejected(
        self,
        valid_backtest_metadata,
        field,
        value,
    ):

        with pytest.raises(ValueError, match="Duplicate key"):
            replace(valid_backtest_metadata, **{field: value})

