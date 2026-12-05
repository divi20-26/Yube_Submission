from datetime import date
from yubi_val.bonds.pricing import price_from_spread, yield_from_price, spread_from_price


def bond_args():
    issue = date(2024, 1, 1)
    maturity = date(2029, 1, 1)
    return issue, maturity, 5.0, 2, issue


def test_price_decreases_with_spread():
    issue, maturity, coupon, frequency, valuation = bond_args()
    low = price_from_spread(issue, maturity, coupon, frequency, valuation, 0.04, 0.001)
    high = price_from_spread(issue, maturity, coupon, frequency, valuation, 0.04, 0.02)
    assert low > high


def test_spread_round_trip():
    issue, maturity, coupon, frequency, valuation = bond_args()
    spread = 0.0123
    price = price_from_spread(issue, maturity, coupon, frequency, valuation, 0.04, spread)
    recovered = spread_from_price(issue, maturity, coupon, frequency, valuation, 0.04, price)
    assert abs(recovered - spread) < 1e-9


def test_yield_round_trip():
    issue, maturity, coupon, frequency, valuation = bond_args()
    yield_value = 0.047
    price = price_from_spread(issue, maturity, coupon, frequency, valuation, yield_value, 0.0)
    recovered = yield_from_price(issue, maturity, coupon, frequency, valuation, price)
    assert abs(recovered - yield_value) < 1e-9
