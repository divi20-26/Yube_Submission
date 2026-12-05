from datetime import date
from yubi_val.bonds.daycount import year_fraction


def test_act365_full_year():
    assert abs(year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/365") - 366 / 365) < 1e-12


def test_thirty360_full_year():
    assert abs(year_fraction(date(2024, 1, 1), date(2025, 1, 1), "30/360") - 1.0) < 1e-12


def test_actact_leap_split():
    fraction = year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT")
    assert 1.0 <= fraction <= 1.001
