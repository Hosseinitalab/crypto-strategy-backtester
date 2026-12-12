
import pytest

from dataclasses import FrozenInstanceError

from backtester.portfolio.margin_models import MarginSnapshot


class TestMarginSnapshot:

    @staticmethod
    def create_snapshot():
        return MarginSnapshot(
            balance=3000.0,
            market_price=50000.0,
            unrealized_pnl=100.0,
            equity=3100.0,
            used_margin=500.0,
            free_margin=2600.0,
            maintenance_margin=250.0,
            liquidation_fee_reserve=25.0,
            margin_ratio=250 / 3100,
            liquidation_price=45000.0,
        )

    def test_create_margin_snapshot(self):
        snapshot = self.create_snapshot()

        assert snapshot.balance == 3000.0
        assert snapshot.market_price == 50000.0
        assert snapshot.unrealized_pnl == 100.0
        assert snapshot.equity == 3100.0
        assert snapshot.used_margin == 500.0
        assert snapshot.free_margin == 2600.0
        assert snapshot.maintenance_margin == 250.0
        assert snapshot.liquidation_fee_reserve == 25.0
        assert snapshot.margin_ratio == pytest.approx(250 / 3100)
        assert snapshot.liquidation_price == 45000.0

    def test_snapshot_is_immutable(self):
        snapshot = self.create_snapshot()

        with pytest.raises(FrozenInstanceError):
            snapshot.balance = 4000.0

    def test_liquidation_price_can_be_none(self):
        snapshot = MarginSnapshot(
            balance=3000.0,
            market_price=50000.0,
            unrealized_pnl=0.0,
            equity=3000.0,
            used_margin=500.0,
            free_margin=2500.0,
            maintenance_margin=250.0,
            liquidation_fee_reserve=25.0,
            margin_ratio=250 / 3000,
            liquidation_price=None,
        )

        assert snapshot.liquidation_price is None

    def test_snapshot_is_hashable(self):
        snapshot = self.create_snapshot()

        assert isinstance(hash(snapshot), int)

    def test_market_price_can_be_none(self):
        snapshot = MarginSnapshot(
            balance=3000.0,
            market_price=None,
            unrealized_pnl=0.0,
            equity=3000.0,
            used_margin=0.0,
            free_margin=3000.0,
            maintenance_margin=0.0,
            liquidation_fee_reserve=0.0,
            margin_ratio=0.0,
            liquidation_price=None,
        )

        assert snapshot.market_price is None
