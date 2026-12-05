"""Small date helpers shared by day counts and calendars."""

import calendar
from datetime import date, datetime


def require_date(value: object, name: str) -> date:
    """Return `value` if it is a plain date.

    `datetime` is a subclass of `date` but carries a time of day, which has no
    meaning here and would break equality with holiday dates.
    """
    if not isinstance(value, date) or isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime.date, got {type(value).__name__}")
    return value


def is_last_day_of_february(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]
