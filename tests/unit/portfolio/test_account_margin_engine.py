
import pytest
from datetime import datetime, timezone
from dataclasses import replace
from math import isfinite

from backtester.core.exceptions import InvalidParameterError
from backtester.portfolio.account_margin_engine import AccountMarginEngine
from backtester.core.signals import PositionSide
from backtester.portfolio.position import Position



class TestAccountMarginEngineInitialization:

    def test_create_engine(self):
        engine = AccountMarginEngine(
            maintenance_margin_rate=0.005,
            liquidation_fee_rate=0.005,
        )

        assert engine.maintenance_margin_rate == 0.005
        assert engine.liquidation_fee_rate == 0.005

    def test_zero_rates_are_valid(self):
        engine = AccountMarginEngine(
            maintenance_margin_rate=0.0,
            liquidation_fee_rate=0.0,
        )

        assert engine.maintenance_margin_rate == 0.0
        assert engine.liquidation_fee_rate == 0.0

    @pytest.mark.parametrize(
        "maintenance, fee",
        [
            (0.5, 0.5),
            (0.8, 0.3),
            (1.0, 0.0),
        ],
    )
    def test_sum_of_rates_must_be_less_than_one(
        self, maintenance, fee
    ):
        with pytest.raises(InvalidParameterError):
            AccountMarginEngine(maintenance, fee)

    @pytest.mark.parametrize(
        "value",
        [-0.01, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_maintenance_rate(self, value):
        with pytest.raises(InvalidParameterError):
            AccountMarginEngine(value, 0.005)

    @pytest.mark.parametrize(
        "value",
        [-0.01, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_liquidation_fee_rate(self, value):
        with pytest.raises(InvalidParameterError):
            AccountMarginEngine(0.005, value)

    @pytest.mark.parametrize(
        "value",
        [True, False, "0.005", None],
    )
    def test_non_numeric_maintenance_rate(self, value):
        with pytest.raises(TypeError):
            AccountMarginEngine(value, 0.005)

    @pytest.mark.parametrize(
        "value",
        [True, False, "0.005", None],
    )
    def test_non_numeric_liquidation_fee_rate(self, value):
        with pytest.raises(TypeError):
            AccountMarginEngine(0.005, value)


class TestAccountMarginEngineCalculations:

    @staticmethod
    def create_position(side=PositionSide.LONG):
        timestamp = datetime(2025, 1, 1, tzinfo=timezone.utc)

        return Position(
            side=side,
            quantity=0.1,
            entry_price=50000.0,
            entry_timestamp=timestamp,
            entry_signal_timestamp=timestamp,
            entry_requested_price=50000.0,
            entry_slippage=0.0,
            entry_commission=0.0,
            stop_loss=45000.0 if side == PositionSide.LONG else 55000.0,
            take_profit=None,
            leverage=10.0,
        )

    @staticmethod
    def create_engine():
        return AccountMarginEngine(0.005, 0.005)

    def test_unrealized_pnl_long_profit(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.LONG)

        result = engine.calculate_unrealized_pnl(position, 52000.0)

        assert result == pytest.approx(200.0)

    def test_unrealized_pnl_long_loss(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.LONG)

        result = engine.calculate_unrealized_pnl(position, 48000.0)

        assert result == pytest.approx(-200.0)

    def test_unrealized_pnl_short_profit(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.SHORT)

        result = engine.calculate_unrealized_pnl(position, 48000.0)

        assert result == pytest.approx(200.0)

    def test_unrealized_pnl_short_loss(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.SHORT)

        result = engine.calculate_unrealized_pnl(position, 52000.0)

        assert result == pytest.approx(-200.0)

    def test_unrealized_pnl_without_position(self):
        engine = self.create_engine()

        assert engine.calculate_unrealized_pnl(None, 50000.0) == 0.0

    def test_equity_with_profit(self):
        engine = self.create_engine()

        assert engine.calculate_equity(3000.0, 200.0) == 3200.0

    def test_equity_with_loss(self):
        engine = self.create_engine()

        assert engine.calculate_equity(3000.0, -200.0) == 2800.0

    def test_equity_can_be_negative(self):
        engine = self.create_engine()

        assert engine.calculate_equity(100.0, -200.0) == -100.0

    def test_used_margin_with_position(self):
        engine = self.create_engine()
        position = self.create_position()

        assert engine.calculate_used_margin(position) == 500.0

    def test_used_margin_without_position(self):
        engine = self.create_engine()

        assert engine.calculate_used_margin(None) == 0.0

    def test_free_margin_positive(self):
        engine = self.create_engine()

        assert engine.calculate_free_margin(3000.0, 500.0) == 2500.0

    def test_free_margin_negative(self):
        engine = self.create_engine()

        assert engine.calculate_free_margin(400.0, 500.0) == -100.0

    @pytest.mark.parametrize(
        "price",
        [0, -1, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_market_price(self, price):
        engine = self.create_engine()
        position = self.create_position()

        with pytest.raises(InvalidParameterError):
            engine.calculate_unrealized_pnl(position, price)

    def test_maintenance_margin(self):
        engine = self.create_engine()
        position = self.create_position()

        # 0.1 * 50,000 * 0.005
        assert engine.calculate_maintenance_margin(
            position, 50000.0
        ) == pytest.approx(25.0)

    def test_maintenance_margin_uses_current_price(self):
        engine = self.create_engine()
        position = self.create_position()

        assert engine.calculate_maintenance_margin(
            position, 60000.0
        ) == pytest.approx(30.0)

    def test_maintenance_margin_without_position(self):
        engine = self.create_engine()

        assert engine.calculate_maintenance_margin(
            None, 50000.0
        ) == 0.0

    def test_liquidation_fee_reserve(self):
        engine = self.create_engine()
        position = self.create_position()

        assert engine.calculate_liquidation_fee_reserve(
            position, 50000.0
        ) == pytest.approx(25.0)

    def test_liquidation_fee_reserve_without_position(self):
        engine = self.create_engine()

        assert engine.calculate_liquidation_fee_reserve(
            None, 50000.0
        ) == 0.0

    def test_long_liquidation_price(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.LONG)

        result = engine.calculate_liquidation_price(
            pool_balance=500.0,
            position=position,
        )

        expected = (0.1 * 50000.0 - 500.0) / (0.1 * 0.99)

        assert result == pytest.approx(expected)

    def test_short_liquidation_price(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.SHORT)

        result = engine.calculate_liquidation_price(
            pool_balance=500.0,
            position=position,
        )

        expected = (500.0 + 0.1 * 50000.0) / (0.1 * 1.01)

        assert result == pytest.approx(expected)

    def test_liquidation_price_without_position(self):
        engine = self.create_engine()

        assert engine.calculate_liquidation_price(
            pool_balance=3000.0,
            position=None,
        ) is None

    def test_long_liquidation_price_can_be_none(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.LONG)

        result = engine.calculate_liquidation_price(
            pool_balance=6000.0,
            position=position,
        )

        assert result is None

    @pytest.mark.parametrize(
        "balance",
        [-1.0, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_pool_balance_for_liquidation_price(self, balance):
        engine = self.create_engine()
        position = self.create_position()

        with pytest.raises(InvalidParameterError):
            engine.calculate_liquidation_price(balance, position)


    # Liquidation condition tests

    def test_liquidation_required_when_equity_equals_requirement(self):
        engine = self.create_engine()

        assert engine.is_liquidation_required(
            equity=275.0,
            maintenance_margin=250.0,
            liquidation_fee_reserve=25.0,
        ) is True

    def test_liquidation_required_when_equity_is_below_requirement(self):
        engine = self.create_engine()

        assert engine.is_liquidation_required(
            equity=200.0,
            maintenance_margin=250.0,
            liquidation_fee_reserve=25.0,
        ) is True

    def test_liquidation_not_required_when_equity_is_above_requirement(self):
        engine = self.create_engine()

        assert engine.is_liquidation_required(
            equity=300.0,
            maintenance_margin=250.0,
            liquidation_fee_reserve=25.0,
        ) is False

    # Margin snapshot tests

    def test_snapshot_without_position(self):
        engine = self.create_engine()

        snapshot = engine.calculate_snapshot(
            pool_balance=3000.0,
            position=None,
            market_price=None,
        )

        assert snapshot.balance == 3000.0
        assert snapshot.market_price is None
        assert snapshot.unrealized_pnl == 0.0
        assert snapshot.equity == 3000.0
        assert snapshot.used_margin == 0.0
        assert snapshot.free_margin == 3000.0
        assert snapshot.maintenance_margin == 0.0
        assert snapshot.liquidation_fee_reserve == 0.0
        assert snapshot.margin_ratio == 0.0
        assert snapshot.liquidation_price is None

    def test_snapshot_with_long_position(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.LONG)

        snapshot = engine.calculate_snapshot(
            pool_balance=3000.0,
            position=position,
            market_price=52000.0,
        )

        assert snapshot.balance == 3000.0
        assert snapshot.market_price == 52000.0
        assert snapshot.unrealized_pnl == pytest.approx(200.0)
        assert snapshot.equity == pytest.approx(3200.0)
        assert snapshot.used_margin == pytest.approx(500.0)
        assert snapshot.free_margin == pytest.approx(2700.0)
        assert snapshot.maintenance_margin == pytest.approx(26.0)
        assert snapshot.liquidation_fee_reserve == pytest.approx(26.0)
        assert snapshot.margin_ratio == pytest.approx(26.0 / 3200.0)
        assert snapshot.liquidation_price is not None

    def test_snapshot_with_short_position(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.SHORT)

        snapshot = engine.calculate_snapshot(
            pool_balance=3000.0,
            position=position,
            market_price=48000.0,
        )

        assert snapshot.unrealized_pnl == pytest.approx(200.0)
        assert snapshot.equity == pytest.approx(3200.0)
        assert snapshot.maintenance_margin == pytest.approx(24.0)
        assert snapshot.liquidation_fee_reserve == pytest.approx(24.0)

    def test_snapshot_requires_market_price_with_position(self):
        engine = self.create_engine()
        position = self.create_position()

        with pytest.raises(InvalidParameterError):
            engine.calculate_snapshot(
                pool_balance=3000.0,
                position=position,
                market_price=None,
            )

    def test_equity_rejects_overflowing_unrealized_pnl(self):
        engine = self.create_engine()

        with pytest.raises(
            InvalidParameterError,
            match="unrealized_pnl must be finite",
        ):
            engine.calculate_equity(
                pool_balance=1000.0,
                unrealized_pnl=10**1000,
            )

    def test_free_margin_rejects_overflowing_equity(self):
        engine = self.create_engine()

        with pytest.raises(
            InvalidParameterError,
            match="equity must be finite",
        ):
            engine.calculate_free_margin(
                equity=10**1000,
                used_margin=100.0,
            )

    def test_maintenance_margin_rejects_overflowing_notional(self):
        engine = self.create_engine()
        position = replace(self.create_position(), quantity=2.0)

        with pytest.raises(
            InvalidParameterError,
            match="maintenance margin calculation produced a non-finite result",
        ):
            engine.calculate_maintenance_margin(
                position=position,
                market_price=1.7976931348623157e308,
            )

    def test_liquidation_fee_reserve_rejects_overflowing_notional(self):
        engine = self.create_engine()
        position = replace(self.create_position(), quantity=2.0)

        with pytest.raises(
            InvalidParameterError,
            match="liquidation fee reserve calculation produced a non-finite result",
        ):
            engine.calculate_liquidation_fee_reserve(
                position=position,
                market_price=1.7976931348623157e308,
            )

    def test_liquidation_required_rejects_overflowing_required_equity(self):
        engine = self.create_engine()

        with pytest.raises(
            InvalidParameterError,
            match="Required equity must be finite",
        ):
            engine.is_liquidation_required(
                equity=1000.0,
                maintenance_margin=1.0e308,
                liquidation_fee_reserve=1.0e308,
            )

    def test_liquidation_required_rejects_overflowing_integer_requirement(self):
        engine = self.create_engine()

        with pytest.raises(
            InvalidParameterError,
            match="maintenance_margin must be finite and non-negative",
        ):
            engine.is_liquidation_required(
                equity=1000.0,
                maintenance_margin=10**1000,
                liquidation_fee_reserve=0.0,
            )

    def test_snapshot_handles_very_large_margin_ratio(self):
        engine = self.create_engine()
        position = self.create_position()

        snapshot = engine.calculate_snapshot(
            pool_balance=1e-300,
            position=position,
            market_price=50000.0,
        )

        assert snapshot.margin_ratio > 1e300
        assert isfinite(snapshot.margin_ratio)

    def test_liquidation_price_rejects_overflowing_numerator(self):
        engine = self.create_engine()

        position = replace(
            self.create_position(PositionSide.LONG),
            quantity=1e200,
            entry_price=1e200,
            entry_requested_price=1e200,
        )

        with pytest.raises(
            InvalidParameterError,
            match="non-finite intermediate result",
        ):
            engine.calculate_liquidation_price(
                pool_balance=500.0,
                position=position,
            )

    def test_liquidation_price_rejects_overflowing_short_numerator(self):
        engine = self.create_engine()

        position = replace(
            self.create_position(PositionSide.SHORT),
            quantity=1e200,
            entry_price=1e200,
            entry_requested_price=1e200,
            stop_loss=2e200,
        )

        with pytest.raises(
            InvalidParameterError,
            match="non-finite intermediate result",
        ):
            engine.calculate_liquidation_price(
                pool_balance=500.0,
                position=position,
            )

    def test_liquidation_price_rejects_overflowing_result(self):
        engine = AccountMarginEngine(
            maintenance_margin_rate=0.9999999999999998,
            liquidation_fee_rate=0.0,
        )

        position = replace(
            self.create_position(PositionSide.LONG),
            quantity=1e-300,
            entry_price=1e308,
            entry_requested_price=1e308,
            stop_loss=5e307,
        )

        with pytest.raises(
            InvalidParameterError,
            match="non-finite result",
        ):
            engine.calculate_liquidation_price(
                pool_balance=0.0,
                position=position,
            )

    def test_equity_rejects_overflowing_result(self):
        engine = self.create_engine()

        with pytest.raises(
            InvalidParameterError,
            match="equity calculation produced a non-finite result",
        ):
            engine.calculate_equity(
                pool_balance=1.7e308,
                unrealized_pnl=1.7e308,
            )

    def test_snapshot_without_position_rejects_invalid_market_price(self):
        engine = self.create_engine()

        with pytest.raises(
            InvalidParameterError,
            match="market_price must be finite and greater than zero",
        ):
            engine.calculate_snapshot(
                pool_balance=1000.0,
                position=None,
                market_price=0.0,
            )

    def test_snapshot_without_position_and_zero_balance(self):
        engine = self.create_engine()

        snapshot = engine.calculate_snapshot(
            pool_balance=0.0,
            position=None,
            market_price=None,
        )

        assert snapshot.balance == 0.0
        assert snapshot.equity == 0.0
        assert snapshot.free_margin == 0.0
        assert snapshot.margin_ratio == float("inf")
        assert snapshot.liquidation_price is None

    def test_snapshot_with_zero_equity(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.LONG)

        snapshot = engine.calculate_snapshot(
            pool_balance=3000.0,
            position=position,
            market_price=20000.0,
        )

        assert snapshot.unrealized_pnl == pytest.approx(-3000.0)
        assert snapshot.equity == pytest.approx(0.0)
        assert snapshot.margin_ratio == float("inf")
        assert snapshot.liquidation_price is not None

    def test_snapshot_with_negative_equity(self):
        engine = self.create_engine()
        position = self.create_position(PositionSide.LONG)

        snapshot = engine.calculate_snapshot(
            pool_balance=3000.0,
            position=position,
            market_price=10000.0,
        )

        assert snapshot.unrealized_pnl == pytest.approx(-4000.0)
        assert snapshot.equity == pytest.approx(-1000.0)
        assert snapshot.margin_ratio == float("inf")
        assert snapshot.liquidation_price is not None

    def test_calculate_equity_rejects_non_numeric_unrealized_pnl(self):
        engine = self.create_engine()

        with pytest.raises(
            TypeError,
            match="unrealized_pnl must be a real number",
        ):
            engine.calculate_equity(
                pool_balance=1000.0,
                unrealized_pnl="100",
            )

    def test_calculate_snapshot_rejects_non_numeric_market_price(self):
        engine = self.create_engine()

        with pytest.raises(
            TypeError,
            match="market_price must be a real number",
        ):
            engine.calculate_snapshot(
                pool_balance=1000.0,
                position=None,
                market_price="50000",
            )

    def test_calculate_free_margin_rejects_non_numeric_used_margin(self):
        engine = self.create_engine()

        with pytest.raises(
            TypeError,
            match="used_margin must be a real number",
        ):
            engine.calculate_free_margin(
                equity=1000.0,
                used_margin="500",
            )

    def test_liquidation_required_rejects_non_numeric_equity(self):
        engine = self.create_engine()

        with pytest.raises(
            TypeError,
            match="equity must be a real number",
        ):
            engine.is_liquidation_required(
                equity="1000",
                maintenance_margin=100.0,
                liquidation_fee_reserve=10.0,
            )

    def test_liquidation_required_rejects_overflowing_equity(self):
        engine = self.create_engine()

        with pytest.raises(
            InvalidParameterError,
            match="equity must be finite",
        ):
            engine.is_liquidation_required(
                equity=10**1000,
                maintenance_margin=100.0,
                liquidation_fee_reserve=10.0,
            )

    def test_init_rejects_overflowing_maintenance_margin_rate(self):
        with pytest.raises(
            InvalidParameterError,
            match="maintenance_margin_rate must be finite and non-negative",
        ):
            AccountMarginEngine(
                maintenance_margin_rate=10**1000,
                liquidation_fee_rate=0.001,
            )

    def test_snapshot_rejects_overflowing_market_price(self):
        engine = self.create_engine()

        with pytest.raises(
            InvalidParameterError,
            match="market_price must be finite and greater than zero",
        ):
            engine.calculate_snapshot(
                pool_balance=1000.0,
                position=None,
                market_price=10**1000,
            )

    def test_calculate_free_margin_rejects_non_numeric_equity(self):
        engine = self.create_engine()

        with pytest.raises(
            TypeError,
            match="equity must be a real number",
        ):
            engine.calculate_free_margin(
                equity="1000",
                used_margin=100.0,
            )

    def test_calculate_free_margin_with_overflow(self):
        engine = self.create_engine()

        with pytest.raises(
            InvalidParameterError,
            match="free margin calculation produced a non-finite result",
        ):
            engine.calculate_free_margin(
                equity=-1.7e308,
                used_margin=1.7e308,
            )
