from datetime import date
from itertools import pairwise

import pytest
import QuantLib as ql
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine.cashflows import cash_flows
from bondengine.daycount import DayCount
from bondengine.marketdata import term_sheet_from_dict
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.schedule import StubType, build_schedule
from bondengine.termsheet import CouponType, TermSheet


def ends(periods):
    return [p.end for p in periods]


def to_ql(d):
    return ql.Date(d.day, d.month, d.year)


def test_very_long_first_period():
    periods = build_schedule(
        date(2025, 3, 10), date(2028, 1, 15), 2, first_coupon=date(2026, 7, 15)
    )
    assert periods[0].start == date(2025, 3, 10)
    assert ends(periods) == [
        date(2026, 7, 15), date(2027, 1, 15), date(2027, 7, 15), date(2028, 1, 15)
    ]  # fmt: skip
    # The first period spans three quasi-coupon periods.
    assert periods[0].reference_periods == (
        (date(2025, 1, 15), date(2025, 7, 15)),
        (date(2025, 7, 15), date(2026, 1, 15)),
        (date(2026, 1, 15), date(2026, 7, 15)),
    )


def test_very_long_first_coupon_amount():
    term = TermSheet(
        issue_date=date(2025, 3, 10),
        maturity_date=date(2028, 1, 15),
        coupon_rate=0.06,
        day_count=DayCount.ACT_ACT_ICMA,
        first_coupon_date=date(2026, 7, 15),
    )
    # 127 of the 181 days in the first quasi-period, then two whole ones.
    assert cash_flows(term)[0].interest == pytest.approx(3.0 * (127 / 181 + 2), abs=1e-12)


def test_odd_first_and_last_periods():
    periods = build_schedule(
        date(2025, 3, 10),
        date(2027, 2, 20),
        2,
        stub=StubType.SHORT_BACK,
        first_coupon=date(2025, 9, 1),
    )
    assert ends(periods) == [
        date(2025, 9, 1), date(2026, 3, 1), date(2026, 9, 1), date(2027, 2, 20)
    ]  # fmt: skip
    assert not periods[0].is_regular and not periods[-1].is_regular
    assert all(p.is_regular for p in periods[1:-1])


def test_long_back_stub_keeps_the_first_coupon():
    periods = build_schedule(
        date(2025, 3, 10),
        date(2027, 2, 20),
        2,
        stub=StubType.LONG_BACK,
        first_coupon=date(2025, 9, 1),
    )
    assert ends(periods) == [date(2025, 9, 1), date(2026, 3, 1), date(2027, 2, 20)]


@given(
    st.dates(date(2005, 1, 1), date(2035, 12, 31)),
    st.integers(2, 20),
    st.sampled_from([1, 2, 4]),
    st.floats(0, 0.15),
    st.floats(0.001, 0.2),
    st.data(),
)
def test_dates_and_price_match_quantlib(issue, years, frequency, coupon, y, data):
    issue = issue.replace(day=min(issue.day, 14))
    maturity = date(issue.year + years, issue.month, 15)
    regular = build_schedule(issue, maturity, frequency)
    first = data.draw(st.sampled_from(ends(regular)[:-1]))
    term = TermSheet(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=frequency,
        day_count=DayCount.ACT_ACT_ICMA,
        first_coupon_date=first,
    )
    periods = term.schedule()

    theirs_dates = ql.Schedule(
        to_ql(issue),
        to_ql(maturity),
        ql.Period(12 // frequency, ql.Months),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
        to_ql(first),
    )
    assert [to_ql(issue), *map(to_ql, ends(periods))] == list(theirs_dates)

    # QuantLib's ICMA day count cannot infer more than two quasi-periods before
    # the first coupon; longer ones are checked by hand above.
    if len(periods[0].reference_periods) > 2:
        return
    settlement = data.draw(st.dates(issue, first))
    assume(not any(f.accrual_end <= settlement < f.payment_date for f in cash_flows(term)))
    schedule = ql.Schedule(
        ql.DateVector([to_ql(issue), *(to_ql(p.end) for p in periods)]),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.Period(12 // frequency, ql.Months),
        ql.DateGeneration.Backward,
        False,
        ql.BoolVector([p.is_regular for p in periods]),
    )
    dc = ql.ActualActual(ql.ActualActual.ISMA, schedule)
    bond = ql.FixedRateBond(0, 100.0, schedule, [coupon], dc, ql.Unadjusted)
    ql.Settings.instance().evaluationDate = to_ql(settlement)
    expected = ql.BondFunctions.cleanPrice(
        bond, y, dc, ql.Compounded, frequency, to_ql(settlement)
    )
    assert price_from_yield(term, settlement, y).clean == pytest.approx(expected, abs=1e-8)


@given(
    st.dates(date(2005, 1, 1), date(2035, 1, 1)),
    st.integers(30, 500),
    st.integers(200, 4000),
    st.sampled_from([1, 2, 4, 12]),
    st.sampled_from([StubType.SHORT_BACK, StubType.SHORT_FRONT]),
)
def test_periods_stay_contiguous_and_end_the_first_on_the_given_date(
    issue, to_first, rest, frequency, stub
):
    first = date.fromordinal(issue.toordinal() + to_first)
    maturity = date.fromordinal(first.toordinal() + rest)
    if stub is StubType.SHORT_FRONT:  # the date must lie on the backward grid
        candidates = ends(build_schedule(issue, maturity, frequency))[:-1]
        assume(candidates)
        first = candidates[0]
    periods = build_schedule(issue, maturity, frequency, stub=stub, first_coupon=first)
    assert periods[0].start == issue and periods[0].end == first
    assert periods[-1].end == maturity
    assert all(a.end == b.start for a, b in pairwise(periods))
    for p in periods:
        assert p.reference_periods[0][0] <= p.start and p.reference_periods[-1][1] >= p.end


def test_price_round_trip_from_json():
    term = term_sheet_from_dict(
        {
            "issue_date": "2025-03-10",
            "maturity_date": "2030-01-15",
            "coupon_rate": 0.07,
            "first_coupon_date": "2026-01-15",
        }
    )
    flows = cash_flows(term)
    assert flows[0].accrual_end == date(2026, 1, 15)
    assert flows[0].interest == pytest.approx(7.0 * 305 / 360)
    quote = price_from_yield(term, date(2025, 6, 1), 0.08)
    solved = yield_from_price(term, date(2025, 6, 1), quote.clean)
    assert solved.quote.yield_rate == pytest.approx(0.08, abs=1e-10)


@pytest.mark.parametrize(
    "overrides",
    [
        {"first_coupon_date": date(2025, 3, 10)},  # on issue
        {"first_coupon_date": date(2030, 1, 15)},  # on maturity
        {"first_coupon_date": date(2026, 1, 16)},  # off the backward grid
        {"first_coupon_date": date(2026, 1, 15), "stub": StubType.LONG_FRONT},
        {"first_coupon_date": date(2026, 1, 15), "coupon_type": CouponType.ZERO,
         "coupon_rate": 0.0},
        {"first_coupon_date": date(2029, 12, 1), "stub": StubType.LONG_BACK},
    ],
)  # fmt: skip
def test_invalid_first_coupon_dates_are_rejected(overrides):
    fields = {
        "issue_date": date(2025, 3, 10),
        "maturity_date": date(2030, 1, 15),
        "coupon_rate": 0.07,
    }
    with pytest.raises(ValueError):
        TermSheet(**(fields | overrides))
