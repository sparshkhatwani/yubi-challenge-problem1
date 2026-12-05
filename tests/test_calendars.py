from datetime import date, timedelta

import pytest
import QuantLib as ql
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendars import (
    TARGET,
    US_GOVERNMENT_BOND,
    WEEKENDS_ONLY,
    BusinessDayConvention,
    Calendar,
    easter_sunday,
)

Rule = BusinessDayConvention

QUANTLIB_RULES = {
    Rule.UNADJUSTED: ql.Unadjusted,
    Rule.FOLLOWING: ql.Following,
    Rule.MODIFIED_FOLLOWING: ql.ModifiedFollowing,
    Rule.PRECEDING: ql.Preceding,
    Rule.MODIFIED_PRECEDING: ql.ModifiedPreceding,
}

# Closures announced for a single occasion. No rule can produce them.
US_ONE_OFF_CLOSURES = {
    date(2004, 6, 11),  # President Reagan's funeral
    date(2012, 10, 30),  # Hurricane Sandy
    date(2018, 12, 5),  # President G.H.W. Bush's funeral
}


def to_ql(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def every_day(first: date, last: date):
    for offset in range((last - first).days + 1):
        yield first + timedelta(days=offset)


@pytest.mark.parametrize(
    "ours, theirs, first_year, exceptions",
    [
        (TARGET, ql.TARGET(), 2002, set()),
        (
            US_GOVERNMENT_BOND,
            ql.UnitedStates(ql.UnitedStates.GovernmentBond),
            2004,
            US_ONE_OFF_CLOSURES,
        ),
    ],
    ids=["TARGET", "US government bond"],
)
def test_every_day_matches_quantlib(ours, theirs, first_year, exceptions):
    mismatches = [
        d
        for d in every_day(date(first_year, 1, 1), date(2035, 12, 31))
        if ours.is_business_day(d) != theirs.isBusinessDay(to_ql(d)) and d not in exceptions
    ]
    assert mismatches == []


def test_easter_matches_published_dates():
    assert easter_sunday(2024) == date(2024, 3, 31)
    assert easter_sunday(2025) == date(2025, 4, 20)
    assert easter_sunday(2026) == date(2026, 4, 5)
    assert easter_sunday(2038) == date(2038, 4, 25)


@pytest.mark.parametrize(
    "day, rule, expected",
    [
        # Saturday 31 May 2025: following would cross into June
        (date(2025, 5, 31), Rule.FOLLOWING, date(2025, 6, 2)),
        (date(2025, 5, 31), Rule.MODIFIED_FOLLOWING, date(2025, 5, 30)),
        # Saturday 1 Mar 2025: preceding would cross into February
        (date(2025, 3, 1), Rule.PRECEDING, date(2025, 2, 28)),
        (date(2025, 3, 1), Rule.MODIFIED_PRECEDING, date(2025, 3, 3)),
        (date(2025, 3, 1), Rule.UNADJUSTED, date(2025, 3, 1)),
    ],
)
def test_adjustment_at_month_boundaries(day, rule, expected):
    assert WEEKENDS_ONLY.adjust(day, rule) == expected


@given(
    st.dates(date(2005, 1, 1), date(2035, 12, 1)),
    st.sampled_from(list(Rule)),
)
def test_adjustment_matches_quantlib(day, rule):
    expected = ql.TARGET().adjust(to_ql(day), QUANTLIB_RULES[rule])
    assert to_ql(TARGET.adjust(day, rule)) == expected


@given(
    st.dates(date(2005, 1, 1), date(2035, 1, 1)),
    st.sampled_from([r for r in Rule if r is not Rule.UNADJUSTED]),
    st.sampled_from([WEEKENDS_ONLY, TARGET, US_GOVERNMENT_BOND]),
)
def test_adjusted_dates_are_business_days_and_stable(day, rule, cal):
    adjusted = cal.adjust(day, rule)
    assert cal.is_business_day(adjusted)
    assert cal.adjust(adjusted, rule) == adjusted


@given(st.dates(date(2005, 1, 1), date(2035, 1, 1)), st.integers(-30, 30))
def test_add_business_days_counts_only_business_days(day, count):
    result = TARGET.add_business_days(day, count)
    low, high = sorted([day, result])
    passed = [
        d for d in every_day(low, high) if d != day and TARGET.is_business_day(d)
    ]
    assert len(passed) == abs(count)
    if count:
        assert TARGET.is_business_day(result)


def test_year_outside_coverage_raises():
    with pytest.raises(ValueError):
        TARGET.is_business_day(date(2001, 6, 1))


def test_custom_calendar_from_csv(tmp_path):
    path = tmp_path / "holidays.csv"
    path.write_text("date,description\n2025-03-14,Example holiday\n", encoding="utf-8")
    cal = Calendar.from_csv("custom", path)

    assert not cal.is_business_day(date(2025, 3, 14))
    assert cal.adjust(date(2025, 3, 14), Rule.FOLLOWING) == date(2025, 3, 17)
    with pytest.raises(ValueError):
        cal.is_business_day(date(2026, 3, 13))  # no data for 2026


def test_custom_calendar_rejects_gaps_and_empty_input():
    with pytest.raises(ValueError):
        Calendar.from_holidays("gap", [date(2024, 1, 1), date(2026, 1, 1)])
    with pytest.raises(ValueError):
        Calendar.from_holidays("empty", [])


def test_custom_calendar_csv_needs_date_column(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("day\n2025-03-14\n", encoding="utf-8")
    with pytest.raises(ValueError):
        Calendar.from_csv("bad", path)
