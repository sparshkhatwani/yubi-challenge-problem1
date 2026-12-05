from datetime import date, datetime, timedelta

import pytest
import QuantLib as ql
from hypothesis import given
from hypothesis import strategies as st

from bondengine.daycount import DayCount, day_count, year_fraction

dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2100, 12, 31))
intervals = st.tuples(dates, dates).map(sorted)

# Month ends are where the conventions differ, and random dates rarely hit them.
month_ends = st.builds(
    lambda y, m: date(y + m // 12, m % 12 + 1, 1) - timedelta(days=1),
    st.integers(1990, 2099),
    st.integers(1, 12),
)
edge_intervals = st.tuples(dates | month_ends, dates | month_ends).map(sorted)

QUANTLIB_EQUIVALENT = {
    DayCount.THIRTY_360_US: ql.Thirty360(ql.Thirty360.BondBasis),
    DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European),
    DayCount.ACT_360: ql.Actual360(),
    DayCount.ACT_365F: ql.Actual365Fixed(),
    DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
}


def to_ql(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


@pytest.mark.parametrize(
    "start, end, convention, eom, expected",
    [
        # 30/360 US: month ends
        (date(2025, 1, 31), date(2025, 3, 31), DayCount.THIRTY_360_US, False, 60),
        (date(2025, 1, 30), date(2025, 3, 31), DayCount.THIRTY_360_US, False, 60),
        (date(2025, 1, 29), date(2025, 3, 31), DayCount.THIRTY_360_US, False, 62),
        # 30/360 US: end of February with and without the end-of-month rule
        (date(2025, 2, 28), date(2025, 8, 31), DayCount.THIRTY_360_US, True, 180),
        (date(2025, 2, 28), date(2025, 8, 31), DayCount.THIRTY_360_US, False, 183),
        (date(2024, 2, 29), date(2025, 2, 28), DayCount.THIRTY_360_US, True, 360),
        (date(2024, 2, 29), date(2025, 2, 28), DayCount.THIRTY_360_US, False, 359),
        # 28 February is not the end of February in a leap year
        (date(2024, 2, 28), date(2024, 3, 31), DayCount.THIRTY_360_US, True, 33),
        # 30E/360 caps both days at 30 independently
        (date(2025, 1, 29), date(2025, 3, 31), DayCount.THIRTY_E_360, False, 61),
        (date(2025, 2, 28), date(2025, 8, 31), DayCount.THIRTY_E_360, True, 182),
    ],
)
def test_thirty_360_day_counts(start, end, convention, eom, expected):
    assert day_count(start, end, convention, eom=eom) == expected


def test_act_act_isda_splits_at_the_year_boundary():
    # ISDA memo example: 1 Nov 2003 to 1 May 2004
    result = year_fraction(date(2003, 11, 1), date(2004, 5, 1), DayCount.ACT_ACT_ISDA)
    assert result == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)


def test_act_act_icma_full_coupon_period_is_exactly_one_over_frequency():
    start, end = date(2024, 1, 15), date(2024, 7, 15)
    result = year_fraction(
        start, end, DayCount.ACT_ACT_ICMA, ref_start=start, ref_end=end, frequency=2
    )
    assert result == 0.5


def test_act_act_icma_short_first_coupon():
    # ISDA memo example: 1 Feb 1999 to 1 Jul 1999, annual, period 1 Jul 1998 - 1 Jul 1999
    result = year_fraction(
        date(1999, 2, 1),
        date(1999, 7, 1),
        DayCount.ACT_ACT_ICMA,
        ref_start=date(1998, 7, 1),
        ref_end=date(1999, 7, 1),
        frequency=1,
    )
    assert result == pytest.approx(150 / 365, abs=1e-15)


@pytest.mark.parametrize(
    "overrides",
    [
        {"ref_start": None},
        {"ref_end": None},
        {"frequency": None},
        {"frequency": 5},
        {"frequency": 0},
        {"ref_start": date(2024, 3, 1)},  # interval starts before the period
        {"ref_end": date(2024, 3, 1)},  # interval ends after the period
        {"ref_start": date(2024, 7, 15), "ref_end": date(2024, 1, 15)},
    ],
)
def test_act_act_icma_rejects_missing_or_inconsistent_reference(overrides):
    kwargs = {"ref_start": date(2024, 1, 15), "ref_end": date(2024, 7, 15), "frequency": 2}
    with pytest.raises(ValueError):
        year_fraction(
            date(2024, 1, 15), date(2024, 4, 15), DayCount.ACT_ACT_ICMA, **(kwargs | overrides)
        )


def test_reversed_interval_is_rejected():
    with pytest.raises(ValueError):
        year_fraction(date(2025, 1, 2), date(2025, 1, 1), DayCount.ACT_360)


def test_convention_given_as_text_is_rejected():
    for function in (day_count, year_fraction):
        with pytest.raises((TypeError, ValueError)):
            function(date(2025, 1, 31), date(2025, 3, 31), "30/360 US")


def test_datetime_is_rejected():
    with pytest.raises(TypeError):
        day_count(datetime(2025, 1, 1, 12), date(2025, 2, 1), DayCount.ACT_360)


@given(edge_intervals, st.sampled_from(list(QUANTLIB_EQUIVALENT)))
def test_matches_quantlib(interval, convention):
    start, end = interval
    expected = QUANTLIB_EQUIVALENT[convention].yearFraction(to_ql(start), to_ql(end))
    assert year_fraction(start, end, convention) == pytest.approx(expected, abs=1e-12)


@given(edge_intervals)
def test_thirty_360_us_with_end_of_month_rule_matches_quantlib(interval):
    start, end = interval
    expected = ql.Thirty360(ql.Thirty360.USA).dayCount(to_ql(start), to_ql(end))
    assert day_count(start, end, DayCount.THIRTY_360_US, eom=True) == expected


@given(
    st.integers(1990, 2099),
    st.integers(1, 12),
    st.sampled_from([1, 2, 3, 4, 6, 12]),
    st.data(),
)
def test_act_act_icma_matches_quantlib(year, month, frequency, data):
    # QuantLib infers the frequency from the reference period length, so build a
    # period of that length, then pick any interval inside it.
    ref_start = date(year, month, 1)
    end_month = month - 1 + 12 // frequency
    ref_end = date(year + end_month // 12, end_month % 12 + 1, 1)
    inside = st.dates(ref_start, ref_end)
    start, end = sorted([data.draw(inside), data.draw(inside)])

    expected = ql.ActualActual(ql.ActualActual.ISMA).yearFraction(
        to_ql(start), to_ql(end), to_ql(ref_start), to_ql(ref_end)
    )
    result = year_fraction(
        start, end, DayCount.ACT_ACT_ICMA, ref_start=ref_start, ref_end=ref_end, frequency=frequency
    )
    assert result == pytest.approx(expected, abs=1e-12)


@given(
    dates,
    dates,
    dates,
    st.sampled_from([DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA]),
)
def test_actual_conventions_are_additive(a, b, c, convention):
    first, middle, last = sorted([a, b, c])
    split = year_fraction(first, middle, convention) + year_fraction(middle, last, convention)
    assert split == pytest.approx(year_fraction(first, last, convention), abs=1e-12)


@given(dates, st.sampled_from([c for c in DayCount if c is not DayCount.ACT_ACT_ICMA]))
def test_empty_interval_is_zero(d, convention):
    assert year_fraction(d, d, convention) == 0.0
