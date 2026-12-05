from datetime import date
import pandas as pd
from yubi_val.bonds.pricing import price_from_spread, yield_from_price, spread_from_price
from yubi_val.pipeline import _cashflow_prices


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


def test_price_respects_day_count_convention():
    issue = date(2024, 1, 31)
    maturity = date(2029, 1, 31)
    act_365_price = price_from_spread(issue, maturity, 5.0, 2, issue, 0.04, 0.01, "ACT/365")
    thirty_360_price = price_from_spread(issue, maturity, 5.0, 2, issue, 0.04, 0.01, "30/360")
    assert act_365_price != thirty_360_price


def test_pipeline_cashflow_prices_decrease_with_spread():
    frame = pd.DataFrame({
        "timestamp": ["2024-01-31", "2024-01-31"],
        "maturity_years": [5.0, 5.0],
        "coupon": [5.0, 5.0],
        "frequency": [2, 2],
        "benchmark_yield": [0.04, 0.04],
        "day_count": ["ACT/365", "ACT/365"],
    })

    low_spread_price, high_spread_price = _cashflow_prices(frame, [100.0, 200.0])

    assert low_spread_price > high_spread_price
