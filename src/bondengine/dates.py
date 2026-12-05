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


def is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(anchor: date, months: int, *, eom: bool = False) -> date:
    """`anchor` shifted by a number of months.

    The day is capped at the length of the target month. With `eom`, a
    month-end anchor stays at month end. Always shift from the original anchor:
    chaining shifts would turn a 31st into a 28th permanently.
    """
    years, month_index = divmod(anchor.month - 1 + months, 12)
    year, month = anchor.year + years, month_index + 1
    length = calendar.monthrange(year, month)[1]
    if eom and is_month_end(anchor):
        return date(year, month, length)
    return date(year, month, min(anchor.day, length))
