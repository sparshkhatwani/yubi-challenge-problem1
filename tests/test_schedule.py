from datetime import date, timedelta
from itertools import pairwise

import pytest
import QuantLib as ql
from hypothesis import given
from hypothesis import strategies as st

from bondengine.dates import add_months, is_month_end
from bondengine.schedule import FREQUENCIES, StubType, build_schedule

issues = st.dates(date(1995, 1, 1), date(2060, 12, 31))
tenors = st.integers(1, 40 * 365)
frequencies = st.sampled_from(FREQUENCIES)
stubs = st.sampled_from(list(StubType))


def boundaries(periods):
    return [periods[0].start, *(p.end for p in periods)]


def to_ql(d):
    return ql.Date(d.day, d.month, d.year)


def from_ql(d):
    return date(d.year(), d.month(), d.dayOfMonth())


@given(issues, tenors, frequencies, stubs, st.booleans())
def test_periods_cover_the_life_without_gaps_or_overlaps(issue, tenor, frequency, stub, eom):
    maturity = issue + timedelta(days=tenor)
    periods = build_schedule(issue, maturity, frequency, stub=stub, eom=eom)

    assert periods[0].start == issue
    assert periods[-1].end == maturity
    for period in periods:
        assert period.start < period.end
        # The reference periods are contiguous and cover the whole period.
        refs = period.reference_periods
        assert refs[0][0] <= period.start and refs[-1][1] >= period.end
        assert all(a[1] == b[0] for a, b in pairwise(refs))
    assert all(a.end == b.start for a, b in pairwise(periods))
    # Only the stub end may be irregular.
    front = stub in (StubType.SHORT_FRONT, StubType.LONG_FRONT)
    assert all(p.is_regular for p in (periods[1:] if front else periods[:-1]))


@given(issues, st.integers(1, 40), frequencies, st.booleans(), st.booleans())
def test_unadjusted_dates_match_quantlib(anchor, years, frequency, backward, eom):
    """Whole number of periods, where both libraries have one obvious answer."""
    months = 12 // frequency
    count = years * frequency  # at most 40 years, inside QuantLib's date range
    if eom:
        anchor = add_months(anchor.replace(day=1), 1) - timedelta(days=1)
    other = add_months(anchor, -count * months if backward else count * months, eom=eom)
    issue, maturity = (other, anchor) if backward else (anchor, other)
    stub = StubType.SHORT_FRONT if backward else StubType.SHORT_BACK

    theirs = ql.Schedule(
        to_ql(issue),
        to_ql(maturity),
        ql.Period(months, ql.Months),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward if backward else ql.DateGeneration.Forward,
        eom,
    )
    ours = boundaries(build_schedule(issue, maturity, frequency, stub=stub, eom=eom))
    assert ours == [from_ql(d) for d in theirs]


@given(
    st.dates(date(1995, 1, 1), date(2060, 12, 31)),
    st.integers(1, 30 * 365),
    frequencies,
    st.booleans(),
)
def test_stubbed_dates_match_quantlib(start, tenor, frequency, backward):
    # Days up to the 28th exist in every month, so there is no end-of-month ambiguity.
    issue = start.replace(day=min(start.day, 28))
    maturity = issue + timedelta(days=tenor)
    maturity = maturity.replace(day=min(maturity.day, 28))
    if maturity <= issue:
        return
    theirs = ql.Schedule(
        to_ql(issue),
        to_ql(maturity),
        ql.Period(12 // frequency, ql.Months),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward if backward else ql.DateGeneration.Forward,
        False,
    )
    stub = StubType.SHORT_FRONT if backward else StubType.SHORT_BACK
    ours = boundaries(build_schedule(issue, maturity, frequency, stub=stub))
    assert ours == [from_ql(d) for d in theirs]


@pytest.mark.parametrize(
    "stub, expected",
    [
        (StubType.SHORT_FRONT, [date(2025, 3, 10), date(2025, 7, 15), date(2026, 1, 15)]),
        (StubType.LONG_FRONT, [date(2025, 3, 10), date(2026, 1, 15)]),
        (StubType.SHORT_BACK, [date(2025, 3, 10), date(2025, 9, 10), date(2026, 1, 15)]),
        (StubType.LONG_BACK, [date(2025, 3, 10), date(2026, 1, 15)]),
    ],
)
def test_stub_placement(stub, expected):
    periods = build_schedule(date(2025, 3, 10), date(2026, 1, 15), 2, stub=stub)
    assert boundaries(periods) == expected


def test_long_front_stub_has_two_reference_periods():
    (period,) = build_schedule(date(2025, 3, 10), date(2026, 1, 15), 2, stub=StubType.LONG_FRONT)
    assert period.reference_periods == (
        (date(2025, 1, 15), date(2025, 7, 15)),
        (date(2025, 7, 15), date(2026, 1, 15)),
    )


@pytest.mark.parametrize(
    "eom, middle",
    [(True, date(2025, 8, 31)), (False, date(2025, 8, 28))],
)
def test_end_of_month_rule(eom, middle):
    periods = build_schedule(date(2025, 2, 28), date(2026, 2, 28), 2, eom=eom)
    assert periods[0].end == middle


def test_day_31_does_not_drift_after_a_short_month():
    ends = [p.end for p in build_schedule(date(2024, 8, 31), date(2026, 8, 31), 2)]
    assert ends == [date(2025, 2, 28), date(2025, 8, 31), date(2026, 2, 28), date(2026, 8, 31)]


@given(issues, st.integers(-600, 600))
def test_add_months_with_end_of_month_keeps_month_ends(d, months):
    anchor = add_months(d.replace(day=1), 1) - timedelta(days=1)
    assert is_month_end(add_months(anchor, months, eom=True))


@pytest.mark.parametrize(
    "issue, maturity, frequency",
    [
        (date(2025, 1, 1), date(2025, 1, 1), 2),
        (date(2025, 1, 2), date(2025, 1, 1), 2),
        (date(2025, 1, 1), date(2026, 1, 1), 5),
        (date(2025, 1, 1), date(2026, 1, 1), 0),
    ],
)
def test_invalid_schedule_inputs(issue, maturity, frequency):
    with pytest.raises(ValueError):
        build_schedule(issue, maturity, frequency)
