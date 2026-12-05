from datetime import date


def year_fraction(start: date, end: date, convention: str) -> float:
    if end < start:
        raise ValueError("end date cannot precede start date")
    if start == end:
        return 0.0
    convention = convention.upper().replace(" ", "")
    if convention in {"ACT/365", "ACT365", "ACT/365FIXED"}:
        return (end - start).days / 365.0

    if convention in {"30/360", "30E/360", "30/360US"}:
        d1, d2 = min(start.day, 30), min(end.day, 30)
        return ((360 * (end.year - start.year)) + (30 * (end.month - start.month)) + (d2 - d1)) / 360.0

    if convention in {"ACT/ACT", "ACTACT", "ACT/ACTISDA"}:
        if start.year == end.year:
            days = (end - start).days
            denom = 366.0 if (start.year % 4 == 0 and (start.year % 100 != 0 or start.year % 400 == 0)) else 365.0
            return days / denom

        fraction = 0.0
        for year in range(start.year, end.year + 1):
            segment_start = max(start, date(year, 1, 1))
            segment_end = min(end, date(year + 1, 1, 1))
            if segment_start >= segment_end:
                continue
            leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
            fraction += (segment_end - segment_start).days / (366.0 if leap else 365.0)
        return fraction

    raise ValueError(f"unsupported day-count convention: {convention}")
