import math
from datetime import date
from typing import Iterable

from .cashflows import cash_flow_schedule
from .daycount import year_fraction


def price_from_curve(cashflows: list[tuple[date, float, float]], curve_yields: list[float], spread: float) -> float:
    if len(cashflows) == 0:
        return 0.0
    if len(curve_yields) not in (1, len(cashflows)):
        raise ValueError("curve_yields must contain one yield or one yield per cash flow")
    price = 0.0
    for index, (_, amount, tau) in enumerate(cashflows):
        yield_value = curve_yields[0] if len(curve_yields) == 1 else curve_yields[index]
        price += amount * math.exp(-(yield_value + spread) * tau)
    return price


def price_from_spread(issue_date: date, maturity_date: date, coupon: float, frequency: int,
                      valuation_date: date, benchmark_yield: float, spread: float,
                      day_count: str = "ACT/365") -> float:
    schedule = cash_flow_schedule(issue_date, maturity_date, coupon, frequency, valuation_date)
    if not schedule:
        return 0.0
    cashflows = _discount_cashflows(schedule, valuation_date, day_count)
    return price_from_curve(cashflows, [benchmark_yield], spread)


def _discount_cashflows(
    schedule: Iterable[tuple[date, float, float]],
    valuation_date: date,
    day_count: str,
) -> list[tuple[date, float, float]]:
    return [
        (payment_date, amount, year_fraction(valuation_date, payment_date, day_count))
        for payment_date, amount, _ in schedule
    ]


def yield_from_price(issue_date: date, maturity_date: date, coupon: float, frequency: int,
                     valuation_date: date, price: float, day_count: str = "ACT/365") -> float:
    if price <= 0:
        raise ValueError("price must be positive")
    schedule = cash_flow_schedule(issue_date, maturity_date, coupon, frequency, valuation_date)
    if not schedule:
        return 0.0

    low, high = -1.0, 5.0
    cashflows = _discount_cashflows(schedule, valuation_date, day_count)
    for _ in range(100):
        mid = (low + high) / 2.0
        candidate = price_from_curve(cashflows, [mid], 0.0)
        if candidate > price:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def spread_from_price(issue_date: date, maturity_date: date, coupon: float, frequency: int,
                      valuation_date: date, benchmark_yield: float, price: float,
                      day_count: str = "ACT/365") -> float:
    if price <= 0:
        raise ValueError("price must be positive")
    schedule = cash_flow_schedule(issue_date, maturity_date, coupon, frequency, valuation_date)
    if not schedule:
        return 0.0

    low, high = -1.0, 5.0
    for _ in range(100):
        mid = (low + high) / 2.0
        candidate = price_from_spread(issue_date, maturity_date, coupon, frequency,
                                      valuation_date, benchmark_yield, mid, day_count)
        if candidate > price:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0
