"""Day-count conventions.

Every interval counts the start date and excludes the end date.
"""

import calendar
from datetime import date
from enum import Enum

from bondengine.dates import is_last_day_of_february, require_date

_ICMA_FREQUENCIES = (1, 2, 3, 4, 6, 12)


class DayCount(Enum):
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


def day_count(start: date, end: date, convention: DayCount, *, eom: bool = False) -> int:
    """Number of days from `start` to `end` as counted by `convention`.

    `eom` marks a bond that follows the end-of-month rule. It only affects
    30/360 US.
    """
    _check_interval(start, end)
    if not isinstance(convention, DayCount):
        raise TypeError(f"convention must be a DayCount, got {convention!r}")
    if convention is DayCount.THIRTY_360_US:
        return _thirty_360_us(start, end, eom)
    if convention is DayCount.THIRTY_E_360:
        return _thirty_360(start, end, min(start.day, 30), min(end.day, 30))
    return (end - start).days


def year_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    eom: bool = False,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Fraction of a year from `start` to `end`.

    ACT/ACT ICMA also needs the coupon (or quasi-coupon) period that contains
    the interval, `ref_start` to `ref_end`, and the coupons per year,
    `frequency`. A long stub spans several quasi-coupon periods: split it and
    add the fractions.
    """
    _check_interval(start, end)
    match convention:
        case DayCount.THIRTY_360_US | DayCount.THIRTY_E_360:
            return day_count(start, end, convention, eom=eom) / 360
        case DayCount.ACT_360:
            return (end - start).days / 360
        case DayCount.ACT_365F:
            return (end - start).days / 365
        case DayCount.ACT_ACT_ISDA:
            return _act_act_isda(start, end)
        case DayCount.ACT_ACT_ICMA:
            return _act_act_icma(start, end, ref_start, ref_end, frequency)
    raise ValueError(f"unknown day-count convention: {convention!r}")


def _check_interval(start: date, end: date) -> None:
    require_date(start, "start")
    require_date(end, "end")
    if start > end:
        raise ValueError(f"start {start} is after end {end}")


def _thirty_360(start: date, end: date, d1: int, d2: int) -> int:
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _thirty_360_us(start: date, end: date, eom: bool) -> int:
    """SIFMA 30/360. The order of these four adjustments matters."""
    d1, d2 = start.day, end.day
    if eom and is_last_day_of_february(start):
        if is_last_day_of_february(end):
            d2 = 30
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return _thirty_360(start, end, d1, d2)


def _act_act_isda(start: date, end: date) -> float:
    """Days in each calendar year divided by that year's length."""
    if start.year == end.year:
        return (end - start).days / _year_length(start.year)
    first = (date(start.year + 1, 1, 1) - start).days / _year_length(start.year)
    last = (end - date(end.year, 1, 1)).days / _year_length(end.year)
    return first + (end.year - start.year - 1) + last


def _year_length(year: int) -> int:
    return 366 if calendar.isleap(year) else 365


def _act_act_icma(
    start: date,
    end: date,
    ref_start: date | None,
    ref_end: date | None,
    frequency: int | None,
) -> float:
    if ref_start is None or ref_end is None or frequency is None:
        raise ValueError("ACT/ACT ICMA needs ref_start, ref_end and frequency")
    require_date(ref_start, "ref_start")
    require_date(ref_end, "ref_end")
    if frequency not in _ICMA_FREQUENCIES:
        raise ValueError(f"frequency must be one of {_ICMA_FREQUENCIES}, got {frequency}")
    if not (ref_start < ref_end and ref_start <= start and end <= ref_end):
        raise ValueError(
            f"interval {start}..{end} must lie inside reference period {ref_start}..{ref_end}"
        )
    return (end - start).days / (frequency * (ref_end - ref_start).days)
