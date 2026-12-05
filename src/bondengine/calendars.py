"""Business calendars and business-day adjustment.

TARGET and US government bond holidays are computed from rules. Calendars that
cannot be computed (for example India, where many holidays follow lunar dates)
are loaded from data. A calendar raises for any year it does not cover, so a
missing holiday list is never mistaken for "no holidays".
"""

import csv
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from enum import Enum
from functools import lru_cache
from pathlib import Path

from bondengine.dates import require_date

_ONE_DAY = timedelta(days=1)
_MONDAY, _THURSDAY, _FRIDAY, _SATURDAY, _SUNDAY = 0, 3, 4, 5, 6


class BusinessDayConvention(Enum):
    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified following"
    PRECEDING = "preceding"
    MODIFIED_PRECEDING = "modified preceding"


class Calendar:
    """Saturdays and Sundays off, plus the holidays given by `holiday_rule`."""

    def __init__(
        self,
        name: str,
        holiday_rule: Callable[[int], Iterable[date]],
        first_year: int = date.min.year,
        last_year: int = date.max.year,
    ) -> None:
        self.name = name
        self.first_year = first_year
        self.last_year = last_year
        self._holidays = lru_cache(maxsize=None)(lambda year: frozenset(holiday_rule(year)))

    def __repr__(self) -> str:
        return f"Calendar({self.name!r})"

    def is_business_day(self, d: date) -> bool:
        require_date(d, "d")
        if not self.first_year <= d.year <= self.last_year:
            raise ValueError(
                f"{self.name} calendar covers {self.first_year}-{self.last_year}, not {d.year}"
            )
        return d.weekday() < _SATURDAY and d not in self._holidays(d.year)

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Move `d` to a business day according to `convention`."""
        require_date(d, "d")
        match convention:
            case BusinessDayConvention.UNADJUSTED:
                return d
            case BusinessDayConvention.FOLLOWING:
                return self._roll(d, _ONE_DAY)
            case BusinessDayConvention.PRECEDING:
                return self._roll(d, -_ONE_DAY)
            case BusinessDayConvention.MODIFIED_FOLLOWING:
                rolled = self._roll(d, _ONE_DAY)
                return rolled if rolled.month == d.month else self._roll(d, -_ONE_DAY)
            case BusinessDayConvention.MODIFIED_PRECEDING:
                rolled = self._roll(d, -_ONE_DAY)
                return rolled if rolled.month == d.month else self._roll(d, _ONE_DAY)
        raise ValueError(f"unknown business-day convention: {convention!r}")

    def add_business_days(self, d: date, count: int) -> date:
        """The `count`-th business day after `d` (before it if negative).

        Used for settlement lags such as T+1. A count of zero returns `d`
        unchanged, even if it is not a business day.
        """
        require_date(d, "d")
        step = _ONE_DAY if count >= 0 else -_ONE_DAY
        for _ in range(abs(count)):
            d = self._roll(d + step, step)
        return d

    def _roll(self, d: date, step: timedelta) -> date:
        while not self.is_business_day(d):
            d += step
        return d

    @classmethod
    def from_holidays(
        cls,
        name: str,
        holidays: Iterable[date],
        first_year: int | None = None,
        last_year: int | None = None,
    ) -> "Calendar":
        """Calendar from an explicit holiday list.

        Coverage defaults to the years from the earliest to the latest holiday,
        and every year in that range must have at least one holiday unless the
        range is given explicitly.
        """
        by_year: dict[int, set[date]] = {}
        for holiday in holidays:
            require_date(holiday, "holiday")
            by_year.setdefault(holiday.year, set()).add(holiday)

        if first_year is None or last_year is None:
            if not by_year:
                raise ValueError("an empty holiday list needs first_year and last_year")
            first = min(by_year) if first_year is None else first_year
            last = max(by_year) if last_year is None else last_year
            missing = [year for year in range(first, last + 1) if year not in by_year]
            if missing:
                raise ValueError(f"{name} holiday list has no entries for {missing}")
        else:
            first, last = first_year, last_year
        if first > last:
            raise ValueError(f"first_year {first} is after last_year {last}")
        return cls(name, lambda year: by_year.get(year, ()), first, last)

    @classmethod
    def from_csv(cls, name: str, path: str | Path) -> "Calendar":
        """Calendar from a CSV file with a `date` column in YYYY-MM-DD form."""
        with open(path, newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if "date" not in (reader.fieldnames or ()):
                raise ValueError(f"{path}: missing 'date' column")
            holidays = [date.fromisoformat(row["date"].strip()) for row in reader]
        return cls.from_holidays(name, holidays)


def easter_sunday(year: int) -> date:
    """Gregorian Easter (anonymous Meeus/Jones/Butcher algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 19 * ell) // 433
    month = (h + ell - 7 * m + 90) // 25
    day = (h + ell - 7 * m + 33 * month + 19) % 32
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Last such weekday of a month. Not valid for December."""
    last = date(year, month + 1, 1) - _ONE_DAY
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _sunday_to_monday(d: date) -> date:
    return d + _ONE_DAY if d.weekday() == _SUNDAY else d


def _nearest_weekday(d: date) -> date:
    if d.weekday() == _SATURDAY:
        return d - _ONE_DAY
    return _sunday_to_monday(d)


def _target_holidays(year: int) -> list[date]:
    easter = easter_sunday(year)
    return [
        date(year, 1, 1),
        easter - 2 * _ONE_DAY,  # Good Friday
        easter + _ONE_DAY,  # Easter Monday
        date(year, 5, 1),
        date(year, 12, 25),
        date(year, 12, 26),
    ]


def _us_government_bond_holidays(year: int) -> list[date]:
    good_friday = easter_sunday(year) - 2 * _ONE_DAY
    holidays = [
        _sunday_to_monday(date(year, 1, 1)),
        _nth_weekday(year, 1, _MONDAY, 3),  # Martin Luther King Jr. Day
        _nth_weekday(year, 2, _MONDAY, 3),  # Presidents' Day
        _last_weekday(year, 5, _MONDAY),  # Memorial Day
        _nearest_weekday(date(year, 7, 4)),
        _nth_weekday(year, 9, _MONDAY, 1),  # Labor Day
        _nth_weekday(year, 10, _MONDAY, 2),  # Columbus Day
        _sunday_to_monday(date(year, 11, 11)),  # Veterans Day
        _nth_weekday(year, 11, _THURSDAY, 4),  # Thanksgiving
        _nearest_weekday(date(year, 12, 25)),
    ]
    # When Good Friday is also the first Friday of the month (US jobs report),
    # the market has opened for a short session instead of closing.
    if good_friday != _nth_weekday(year, good_friday.month, _FRIDAY, 1):
        holidays.append(good_friday)
    if year >= 2022:
        holidays.append(_nearest_weekday(date(year, 6, 19)))  # Juneteenth
    return holidays


WEEKENDS_ONLY = Calendar("weekends only", lambda year: ())
TARGET = Calendar("TARGET", _target_holidays, first_year=2002)
US_GOVERNMENT_BOND = Calendar("US government bond", _us_government_bond_holidays, first_year=2004)
