import pytest
from yubi_val.bonds.daycount import year_fraction


def test_negative_daycount_is_rejected():
    from datetime import date
    with pytest.raises(ValueError):
        year_fraction(date(2025, 1, 1), date(2024, 1, 1), "ACT/365")


def test_unknown_daycount_is_rejected():
    from datetime import date
    with pytest.raises(ValueError):
        year_fraction(date(2024, 1, 1), date(2025, 1, 1), "UNSUPPORTED")
