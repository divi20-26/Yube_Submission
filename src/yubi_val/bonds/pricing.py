import math
from datetime import date

from .cashflows import cash_flow_schedule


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
    del day_count
    schedule = cash_flow_schedule(issue_date, maturity_date, coupon, frequency, valuation_date)
    if not schedule:
        return 0.0
    cashflows = []
    previous = valuation_date
    for payment_date, amount, _ in schedule:
        tau = (payment_date - valuation_date).days / 365.0
        cashflows.append((payment_date, amount, tau))
    return price_from_curve(cashflows, [benchmark_yield], spread)


def yield_from_price(issue_date: date, maturity_date: date, coupon: float, frequency: int,
                     valuation_date: date, price: float, day_count: str = "ACT/365") -> float:
    if price <= 0:
        raise ValueError("price must be positive")
    schedule = cash_flow_schedule(issue_date, maturity_date, coupon, frequency, valuation_date)
    if not schedule:
        return 0.0

    low, high = -1.0, 5.0
    for _ in range(100):
        mid = (low + high) / 2.0
        cashflows = [(d, amount, (d - valuation_date).days / 365.0) for d, amount, _ in schedule]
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
