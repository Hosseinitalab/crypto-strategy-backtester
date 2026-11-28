
import pytest

from backtester.execution.models import (
    Order,
    OrderSide,
    OrderType,
    OrderStatus,
)
from backtester.execution.simulator import ExecutionSimulator


@pytest.fixture
def simulator():
    return ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.001,
    )


@pytest.fixture
def buy_order():
    return Order(
        side=OrderSide.BUY,
        order_type=OrderType.MARKET,
        quantity=2.0,
    )


@pytest.fixture
def sell_order():
    return Order(
        side=OrderSide.SELL,
        order_type=OrderType.MARKET,
        quantity=2.0,
    )


class TestExecution:

    def test_buy_order_execution(self, simulator, buy_order):
        result = simulator.execute(buy_order, 100.0)

        assert result.status == OrderStatus.FILLED
        assert result.requested_price == 100.0
        assert result.executed_price == pytest.approx(100.1)
        assert result.slippage == pytest.approx(0.2)
        assert result.commission == pytest.approx(0.2002)

    def test_sell_order_execution(self, simulator, sell_order):
        result = simulator.execute(sell_order, 100.0)

        assert result.status == OrderStatus.FILLED
        assert result.requested_price == 100.0
        assert result.executed_price == pytest.approx(99.9)
        assert result.slippage == pytest.approx(0.2)
        assert result.commission == pytest.approx(0.1998)

    @pytest.mark.parametrize(
        ("side", "expected_price"),
        [
            (OrderSide.BUY, 100.1),
            (OrderSide.SELL, 99.9),
        ],
    )
    def test_estimate_price(self, simulator, side, expected_price):
        estimated_price = simulator.estimate_price(
            side=side,
            market_price=100.0,
        )

        assert estimated_price == pytest.approx(expected_price)

    def test_estimated_price_matches_executed_price(
        self, simulator, buy_order, sell_order
    ):
        buy_estimated = simulator.estimate_price(
            OrderSide.BUY, 100.0
        )
        sell_estimated = simulator.estimate_price(
            OrderSide.SELL, 100.0
        )

        buy_result = simulator.execute(buy_order, 100.0)
        sell_result = simulator.execute(sell_order, 100.0)

        assert buy_estimated == buy_result.executed_price
        assert sell_estimated == sell_result.executed_price

    def test_zero_slippage(self):
        simulator = ExecutionSimulator(slippage_rate=0.0)

        order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0,
        )

        result = simulator.execute(order, 100.0)

        assert result.executed_price == 100.0
        assert result.slippage == 0.0

    def test_zero_commission(self):
        simulator = ExecutionSimulator(commission_rate=0.0)

        result = simulator.execute(
            Order(
                side=OrderSide.BUY,
                order_type=OrderType.MARKET,
                quantity=1.0,
            ),
            100.0,
        )

        assert result.commission == 0.0

    def test_custom_execution_rates(self):
        simulator = ExecutionSimulator(
            commission_rate=0.002,
            slippage_rate=0.005,
        )

        order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0,
        )

        result = simulator.execute(order, 100.0)

        assert result.executed_price == pytest.approx(100.5)
        assert result.slippage == pytest.approx(0.5)
        assert result.commission == pytest.approx(0.201)


class TestInputValidation:

    def test_invalid_order(self, simulator):
        with pytest.raises(TypeError):
            simulator.execute("order", 100.0)

    @pytest.mark.parametrize(
        "market_price",
        [0, -1, float("inf"), float("-inf"), float("nan"), 10**1000],
    )
    def test_invalid_market_price(self, simulator, buy_order, market_price):
        with pytest.raises(ValueError):
            simulator.execute(buy_order, market_price)

    @pytest.mark.parametrize(
        "market_price",
        [True, "100", None],
    )
    def test_non_numeric_market_price(
        self, simulator, buy_order, market_price
    ):
        with pytest.raises(TypeError):
            simulator.execute(buy_order, market_price)

    @pytest.mark.parametrize(
        "side",
        ["BUY", "SELL", None, 1],
    )
    def test_invalid_side(self, simulator, side):
        with pytest.raises(TypeError):
            simulator.estimate_price(side, 100.0)

    @pytest.mark.parametrize(
        "market_price",
        [0, -1, float("inf"), float("-inf"), float("nan")],
    )
    def test_estimate_price_with_invalid_market_price(
        self, simulator, market_price
    ):
        with pytest.raises(ValueError):
            simulator.estimate_price(OrderSide.BUY, market_price)

    @pytest.mark.parametrize(
        "market_price",
        [True, "100", None],
    )
    def test_estimate_price_with_non_numeric_market_price(
        self, simulator, market_price
    ):
        with pytest.raises(TypeError):
            simulator.estimate_price(OrderSide.BUY, market_price)


class TestRateValidation:

    @pytest.mark.parametrize(
        "rate",
        [-0.1, 1.0, 2.0, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_commission_rate(self, rate):
        with pytest.raises(ValueError):
            ExecutionSimulator(commission_rate=rate)

    @pytest.mark.parametrize(
        "rate",
        [-0.1, 1.0, 2.0, float("inf"), float("-inf"), float("nan")],
    )
    def test_invalid_slippage_rate(self, rate):
        with pytest.raises(ValueError):
            ExecutionSimulator(slippage_rate=rate)

    @pytest.mark.parametrize(
        "rate",
        [True, "0.001", None],
    )
    def test_non_numeric_commission_rate(self, rate):
        with pytest.raises(TypeError):
            ExecutionSimulator(commission_rate=rate)

    @pytest.mark.parametrize(
        "rate",
        [True, "0.001", None],
    )
    def test_non_numeric_slippage_rate(self, rate):
        with pytest.raises(TypeError):
            ExecutionSimulator(slippage_rate=rate)

    def test_zero_rates_are_valid(self):
        simulator = ExecutionSimulator(
            commission_rate=0.0,
            slippage_rate=0.0,
        )

        assert simulator.commission_rate == 0.0
        assert simulator.slippage_rate == 0.0

    def test_rates_are_read_only(self, simulator):
        with pytest.raises(AttributeError):
            simulator.commission_rate = 0.5

        with pytest.raises(AttributeError):
            simulator.slippage_rate = 0.5


class TestNumericSafety:

    def test_executed_price_overflow_raises_value_error(self):
        simulator = ExecutionSimulator(
            commission_rate=0.0,
            slippage_rate=0.5,
        )

        order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1.0,
        )

        with pytest.raises(ValueError):
            simulator.execute(order, 15e308)

    def test_slippage_overflow_raises_value_error(self):
        simulator = ExecutionSimulator(
            commission_rate=0.0,
            slippage_rate=0.5,
        )

        large_order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1e308,
        )

        with pytest.raises(ValueError):
            simulator.execute(large_order, 1e308)

    def test_commission_overflow_raises_value_error(self):
        simulator = ExecutionSimulator(
            commission_rate=0.5,
            slippage_rate=0.0,
        )

        large_order = Order(
            side=OrderSide.BUY,
            order_type=OrderType.MARKET,
            quantity=1e308,
        )

        with pytest.raises(ValueError):
            simulator.execute(large_order, 1e308)

    def test_estimate_price_overflow_raises_value_error(self):
        simulator = ExecutionSimulator(slippage_rate=0.5)

        with pytest.raises(ValueError):
            simulator.estimate_price(
                OrderSide.BUY,
                1.5e308,
            )

    def test_rates_are_stored_as_float(self):
        simulator = ExecutionSimulator(
            commission_rate=0,
            slippage_rate=0,
        )

        assert isinstance(simulator.commission_rate, float)
        assert isinstance(simulator.slippage_rate, float)
