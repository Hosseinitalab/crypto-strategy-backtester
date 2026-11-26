import pytest

from backtester.core.signals import PositionSide
from backtester.execution.models import (
    Order,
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
def long_order():
    return Order(
        side=PositionSide.LONG,
        order_type=OrderType.MARKET,
        quantity=2.0,
    )


@pytest.fixture
def short_order():
    return Order(
        side=PositionSide.SHORT,
        order_type=OrderType.MARKET,
        quantity=2.0,
    )


def test_long_order_execution(simulator, long_order):
    result = simulator.execute(long_order, 100.0)

    assert result.status == OrderStatus.FILLED
    assert result.requested_price == 100.0
    assert result.executed_price == pytest.approx(100.1)
    assert result.slippage == pytest.approx(0.2)
    assert result.commission == pytest.approx(0.2002)


def test_short_order_execution(simulator, short_order):
    result = simulator.execute(short_order, 100.0)

    assert result.status == OrderStatus.FILLED
    assert result.requested_price == 100.0
    assert result.executed_price == pytest.approx(99.9)
    assert result.slippage == pytest.approx(0.2)
    assert result.commission == pytest.approx(0.1998)


def test_zero_slippage():
    simulator = ExecutionSimulator(
        commission_rate=0.001,
        slippage_rate=0.0,
    )

    order = Order(
        side=PositionSide.LONG,
        order_type=OrderType.MARKET,
        quantity=1.0,
    )

    result = simulator.execute(order, 100.0)

    assert result.executed_price == 100.0
    assert result.slippage == 0.0


def test_zero_commission():
    simulator = ExecutionSimulator(
        commission_rate=0.0,
        slippage_rate=0.001,
    )

    order = Order(
        side=PositionSide.LONG,
        order_type=OrderType.MARKET,
        quantity=1.0,
    )

    result = simulator.execute(order, 100.0)

    assert result.commission == 0.0


def test_custom_execution_rates():
    simulator = ExecutionSimulator(
        commission_rate=0.002,
        slippage_rate=0.005,
    )

    order = Order(
        side=PositionSide.LONG,
        order_type=OrderType.MARKET,
        quantity=1.0,
    )

    result = simulator.execute(order, 100.0)

    assert result.executed_price == pytest.approx(100.5)
    assert result.slippage == pytest.approx(0.5)
    assert result.commission == pytest.approx(0.201)


def test_invalid_order_type():
    simulator = ExecutionSimulator()

    with pytest.raises(TypeError):
        simulator.execute("order", 100.0)


@pytest.mark.parametrize(
    "market_price",
    [0, -1, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_market_price(simulator, long_order, market_price):
    with pytest.raises(ValueError):
        simulator.execute(long_order, market_price)


@pytest.mark.parametrize(
    "market_price",
    [True, "100", None],
)
def test_non_numeric_market_price(simulator, long_order, market_price):
    with pytest.raises(TypeError):
        simulator.execute(long_order, market_price)


@pytest.mark.parametrize(
    "rate",
    [-0.1, 1.0, 2.0, float("inf"), float("nan")],
)
def test_invalid_commission_rate(rate):
    with pytest.raises(ValueError):
        ExecutionSimulator(commission_rate=rate)


@pytest.mark.parametrize(
    "rate",
    [-0.1, 1.0, 2.0, float("inf"), float("nan")],
)
def test_invalid_slippage_rate(rate):
    with pytest.raises(ValueError):
        ExecutionSimulator(slippage_rate=rate)


@pytest.mark.parametrize("rate", [True, "0.001", None])
def test_non_numeric_commission_rate(rate):
    with pytest.raises(TypeError):
        ExecutionSimulator(commission_rate=rate)


@pytest.mark.parametrize("rate", [True, "0.001", None])
def test_non_numeric_slippage_rate(rate):
    with pytest.raises(TypeError):
        ExecutionSimulator(slippage_rate=rate)


def test_executed_price_overflow_raises_value_error(long_order):
    simulator = ExecutionSimulator(
        commission_rate=0.0,
        slippage_rate=0.5,
    )

    with pytest.raises(ValueError):
        simulator.execute(long_order, 1e308)


def test_slippage_overflow_raises_value_error(long_order):
    simulator = ExecutionSimulator(
        commission_rate=0.0,
        slippage_rate=0.5,
    )

    large_order = Order(
        side=PositionSide.LONG,
        order_type=OrderType.MARKET,
        quantity=1e308,
    )

    with pytest.raises(ValueError):
        simulator.execute(large_order, 1e308)


def test_commission_overflow_raises_value_error(long_order):
    simulator = ExecutionSimulator(
        commission_rate=0.5,
        slippage_rate=0.0,
    )

    large_order = Order(
        side=PositionSide.LONG,
        order_type=OrderType.MARKET,
        quantity=1e308,
    )

    with pytest.raises(ValueError):
        simulator.execute(large_order, 1e308)


