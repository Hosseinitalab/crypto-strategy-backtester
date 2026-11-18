
import pytest

from strategies import Position
from settings import PositionSide


def create_position(side=PositionSide.LONG):
    return Position(
        side=side,
        entry_price=100,
        size=2,
        margin=100,
        entry_commission=0.2,
        leverage=2,
    )


def test_long_unrealized_pnl():
    position = create_position(PositionSide.LONG)

    assert position.unrealized_pnl(110) == pytest.approx(20)
    assert position.unrealized_pnl(90) == pytest.approx(-20)


def test_short_unrealized_pnl():
    position = create_position(PositionSide.SHORT)

    assert position.unrealized_pnl(90) == pytest.approx(20)
    assert position.unrealized_pnl(110) == pytest.approx(-20)


def test_gross_pnl():
    position = create_position()

    assert position.gross_pnl(110) == pytest.approx(20)


def test_notional_value():
    position = create_position()

    assert position.notional_value == pytest.approx(200)


def test_long_liquidation_price():
    position = create_position(PositionSide.LONG)

    expected = 100 / (2 * (1 - 0.005))

    assert position.liquidation_price == pytest.approx(expected)


def test_short_liquidation_price():
    position = create_position(PositionSide.SHORT)

    expected = 300 / (2 * (1 + 0.005))

    assert position.liquidation_price == pytest.approx(expected)


@pytest.mark.parametrize("price", [0, -1, float("inf"), float("nan")])
def test_unrealized_pnl_rejects_invalid_price(price):
    position = create_position()

    with pytest.raises(ValueError):
        position.unrealized_pnl(price)


def test_position_rejects_invalid_side():
    with pytest.raises(TypeError):
        Position(
            side="long",
            entry_price=100,
            size=2,
            margin=100,
            entry_commission=0.2,
            leverage=2,
        )
