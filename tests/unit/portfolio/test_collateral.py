
import pytest

from backtester.portfolio.collateral import CollateralPool


@pytest.fixture
def pool():
    return CollateralPool(
        initial_balance=3000.0,
        asset="USDT",
        pool_id="cross-001",
    )


# Initialization

def test_initialization_with_default_values():
    pool = CollateralPool()

    assert pool.balance == 0.0
    assert pool.asset == "USDT"
    assert pool.pool_id == "default"


def test_initialization_with_custom_values():
    pool = CollateralPool(3000.0, "USDT", "cross-001")

    assert pool.balance == 3000.0
    assert pool.asset == "USDT"
    assert pool.pool_id == "cross-001"


@pytest.mark.parametrize(
    "balance",
    [-1, float("nan"), float("inf"), float("-inf")],
)
def test_initialization_rejects_invalid_balance(balance):
    with pytest.raises(ValueError):
        CollateralPool(initial_balance=balance)


def test_initialization_rejects_boolean_balance():
    with pytest.raises(TypeError):
        CollateralPool(initial_balance=True)


@pytest.mark.parametrize("asset", [None, 123, True])
def test_initialization_rejects_invalid_asset_type(asset):
    with pytest.raises(TypeError):
        CollateralPool(asset=asset)


@pytest.mark.parametrize("asset", ["", "   "])
def test_initialization_rejects_empty_asset(asset):
    with pytest.raises(ValueError):
        CollateralPool(asset=asset)


@pytest.mark.parametrize("pool_id", [None, 123, True])
def test_initialization_rejects_invalid_pool_id_type(pool_id):
    with pytest.raises(TypeError):
        CollateralPool(pool_id=pool_id)


@pytest.mark.parametrize("pool_id", ["", "   "])
def test_initialization_rejects_empty_pool_id(pool_id):
    with pytest.raises(ValueError):
        CollateralPool(pool_id=pool_id)


# Read-only properties

def test_balance_property_is_read_only(pool):
    with pytest.raises(AttributeError):
        pool.balance = 5000.0


def test_asset_property_is_read_only(pool):
    with pytest.raises(AttributeError):
        pool.asset = "BTC"


def test_pool_id_property_is_read_only(pool):
    with pytest.raises(AttributeError):
        pool.pool_id = "another-pool"


# Deposit

@pytest.mark.parametrize("amount", [100, 500.5, 1000])
def test_deposit_increases_balance(pool, amount):
    initial_balance = pool.balance

    pool._deposit(amount)

    assert pool.balance == pytest.approx(initial_balance + amount)


@pytest.mark.parametrize(
    "amount",
    [0, -1, -100],
)
def test_deposit_rejects_non_positive_amount(pool, amount):
    with pytest.raises(ValueError):
        pool._deposit(amount)


@pytest.mark.parametrize(
    "amount",
    [True, "100", None],
)
def test_deposit_rejects_invalid_amount_type(pool, amount):
    with pytest.raises(TypeError):
        pool._deposit(amount)


@pytest.mark.parametrize(
    "amount",
    [float("nan"), float("inf"), float("-inf")],
)
def test_deposit_rejects_non_finite_amount(pool, amount):
    with pytest.raises(ValueError):
        pool._deposit(amount)


def test_deposit_rejects_balance_overflow():
    pool = CollateralPool(initial_balance=1e308)

    with pytest.raises(ValueError):
        pool._deposit(1e308)

    assert pool.balance == 1e308


# Withdrawal

@pytest.mark.parametrize("amount", [100, 500.5, 1000])
def test_withdraw_decreases_balance(pool, amount):
    initial_balance = pool.balance

    pool._withdraw(amount)

    assert pool.balance == pytest.approx(initial_balance - amount)


def test_withdraw_entire_balance(pool):
    pool._withdraw(pool.balance)

    assert pool.balance == 0.0


@pytest.mark.parametrize(
    "amount",
    [0, -1, -100],
)
def test_withdraw_rejects_non_positive_amount(pool, amount):
    with pytest.raises(ValueError):
        pool._withdraw(amount)


@pytest.mark.parametrize(
    "amount",
    [True, "100", None],
)
def test_withdraw_rejects_invalid_amount_type(pool, amount):
    with pytest.raises(TypeError):
        pool._withdraw(amount)


@pytest.mark.parametrize(
    "amount",
    [float("nan"), float("inf"), float("-inf")],
)
def test_withdraw_rejects_non_finite_amount(pool, amount):
    with pytest.raises(ValueError):
        pool._withdraw(amount)


def test_withdraw_rejects_insufficient_balance(pool):
    initial_balance = pool.balance

    with pytest.raises(ValueError):
        pool._withdraw(initial_balance + 1)

    assert pool.balance == initial_balance


def test_validate_amount_rejects_integer_overflow():
    with pytest.raises(ValueError, match="amount must be finite"):
        CollateralPool._validate_amount(10**1000)
