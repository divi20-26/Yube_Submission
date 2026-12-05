from datetime import date
from dateutil.relativedelta import relativedelta


def cash_flow_schedule(issue_date: date, maturity_date: date, coupon: float, frequency: int,
                       valuation_date: date | None = None) -> list[tuple[date, float, float]]:
    if frequency not in (1, 2, 4, 12):
        raise ValueError("frequency must be 1, 2, 4, or 12")
    if maturity_date <= issue_date:
        raise ValueError("maturity must follow issue date")
    if coupon < 0 or coupon > 500:
        raise ValueError("coupon must be between 0 and 500 percent")

    valuation_date = valuation_date or issue_date
    months = 12 // frequency
    dates: list[date] = []
    current = maturity_date
    while current > valuation_date:
        dates.append(current)
        current = current - relativedelta(months=months)
    dates = sorted(set(dates))

    coupon_per_period = 100.0 * coupon / 100.0 / frequency
    cashflows: list[tuple[date, float, float]] = []
    previous = valuation_date
    for payment_date in dates:
        fraction = max(0.0, (payment_date - previous).days / 365.0)
        amount = coupon_per_period + (100.0 if payment_date == maturity_date else 0.0)
        cashflows.append((payment_date, amount, fraction))
        previous = payment_date
    return cashflows
