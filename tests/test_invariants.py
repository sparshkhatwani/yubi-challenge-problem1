"""Identities that must hold whatever the inputs, and further QuantLib parity."""

import math
from datetime import date, timedelta

import pytest
import QuantLib as ql
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention
from bondengine.cashflows import cash_flows
from bondengine.daycount import DayCount
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.schedule import StubType
from bondengine.termsheet import CouponType, TermSheet

ISSUE, MATURITY = date(2025, 1, 15), date(2033, 1, 15)


def bond(**overrides):
    fields = {"issue_date": ISSUE, "maturity_date": MATURITY, "coupon_rate": 0.07}
    return TermSheet(**(fields | overrides))


settlements = st.dates(ISSUE, date(2032, 12, 1))
yields = st.floats(-0.03, 0.3)
day_counts = st.sampled_from(list(DayCount))


@given(settlements, yields, day_counts, st.floats(1e-3, 1e7))
def test_price_scales_with_face_and_yield_does_not(settlement, y, day_count, scale):
    small = price_from_yield(bond(day_count=day_count), settlement, y)
    large = price_from_yield(bond(day_count=day_count, face=100 * scale), settlement, y)
    assert large.dirty == pytest.approx(small.dirty * scale, rel=1e-12)
    assert large.accrued == pytest.approx(small.accrued * scale, rel=1e-12)

    solved = yield_from_price(
        bond(day_count=day_count, face=100 * scale), settlement, large.clean
    )
    assert solved.quote.yield_rate == pytest.approx(y, abs=1e-7)


@given(settlements, yields, day_counts)
def test_amortizing_bond_equals_the_sum_of_its_slices(settlement, y, day_count):
    parts = [(date(2027, 1, 15), 30.0), (date(2030, 1, 15), 45.0), (MATURITY, 25.0)]
    amortizing = bond(day_count=day_count, amortization=parts[:-1])
    slices = [
        bond(day_count=day_count, maturity_date=end, face=amount)
        for end, amount in parts
        if end > settlement
    ]
    # Slices already repaid have nothing left to value.
    whole = price_from_yield(amortizing, settlement, y)
    total = [price_from_yield(s, settlement, y) for s in slices]
    assert whole.dirty == pytest.approx(math.fsum(q.dirty for q in total), rel=1e-12)
    assert whole.accrued == pytest.approx(math.fsum(q.accrued for q in total), abs=1e-10)


@given(settlements, yields)
def test_coupon_bond_equals_principal_plus_coupon_strips(settlement, y):
    coupon = price_from_yield(bond(), settlement, y).dirty
    zero = price_from_yield(bond(coupon_type=CouponType.ZERO, coupon_rate=0.0), settlement, y)
    double = price_from_yield(bond(coupon_rate=0.14), settlement, y).dirty
    # Price is linear in the coupon: two coupons minus one principal.
    assert double == pytest.approx(2 * coupon - zero.dirty, rel=1e-12)


@given(settlements, yields, day_counts)
def test_constant_index_floater_equals_a_fixed_bond(settlement, y, day_count):
    floater = bond(coupon_type=CouponType.FLOATING, coupon_rate=0.0, spread=0.01, day_count=day_count)
    fixed = bond(coupon_rate=0.07, day_count=day_count)
    ours = price_from_yield(floater, settlement, y, index_rate=lambda _: 0.06)
    assert ours.dirty == pytest.approx(price_from_yield(fixed, settlement, y).dirty, rel=1e-12)


@pytest.mark.parametrize("coupon_end", [date(2027, 1, 15), date(2029, 7, 16)])
def test_dirty_price_drops_by_the_coupon_when_it_is_paid(coupon_end):
    term = bond()
    before = price_from_yield(term, coupon_end - timedelta(days=1), 0.07)
    after = price_from_yield(term, coupon_end, 0.07)
    # One day of discounting on 30/360 is far smaller than the coupon.
    assert before.dirty - after.dirty == pytest.approx(3.5, abs=0.05)
    assert after.accrued == pytest.approx(0, abs=0.05)


def to_ql(d):
    return ql.Date(d.day, d.month, d.year)


def ql_day_count(day_count, schedule):
    return {
        DayCount.THIRTY_360_US: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European),
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_365F: ql.Actual365Fixed(),
        DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA, schedule),
    }[day_count]


def ql_schedule(term):
    periods = term.schedule()
    return ql.Schedule(
        ql.DateVector([to_ql(term.issue_date), *(to_ql(p.end) for p in periods)]),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.Period(12 // term.frequency, ql.Months),
        ql.DateGeneration.Backward,
        False,
        ql.BoolVector([p.is_regular for p in periods]),
    )


def assert_matches_quantlib(term, settlement, y, notionals, tolerance=1e-8):
    """Compare dirty value in currency, from QuantLib's own cash flows."""
    flows = cash_flows(term)
    # Holiday-delayed coupons are a deliberate difference.
    assume(not any(f.accrual_end <= settlement < f.payment_date for f in flows))
    schedule = ql_schedule(term)
    dc = ql_day_count(term.day_count, schedule)
    theirs = ql.AmortizingFixedRateBond(
        0, notionals, schedule, [term.coupon_rate], dc, ql.Unadjusted, to_ql(term.issue_date)
    )
    day = to_ql(settlement)
    ql.Settings.instance().evaluationDate = day
    rate = ql.InterestRate(y, dc, ql.Compounded, term.frequency)
    expected = ql.CashFlows.npv(theirs.cashflows(), rate, False, day, day)
    assert price_from_yield(term, settlement, y).dirty == pytest.approx(expected, abs=tolerance)


days = st.integers(0, 2500)


@given(
    st.sampled_from([DayCount.THIRTY_E_360, DayCount.ACT_360, DayCount.ACT_365F]),
    st.sampled_from([1, 2, 4]),
    days,
    yields,
)
def test_price_matches_quantlib_for_other_day_counts(day_count, frequency, offset, y):
    term = bond(day_count=day_count, frequency=frequency)
    settlement = ISSUE + timedelta(days=offset)
    settlement = settlement.replace(day=min(settlement.day, 28))
    assume(settlement >= ISSUE)
    assert_matches_quantlib(term, settlement, y, [100.0] * len(term.schedule()))


@given(st.sampled_from([StubType.SHORT_BACK, StubType.LONG_BACK]), days, yields)
def test_back_stub_price_matches_quantlib(stub, offset, y):
    term = bond(maturity_date=date(2033, 4, 3), day_count=DayCount.ACT_ACT_ICMA, stub=stub)
    assert_matches_quantlib(
        term, ISSUE + timedelta(days=offset), y, [100.0] * len(term.schedule())
    )


@given(st.sampled_from([DayCount.THIRTY_360_US, DayCount.ACT_ACT_ICMA]), days, yields)
def test_amortizing_price_matches_quantlib(day_count, offset, y):
    term = bond(
        day_count=day_count,
        amortization=[(date(2027, 1, 15), 30.0), (date(2030, 1, 15), 45.0)],
    )
    settlement = ISSUE + timedelta(days=offset)
    settlement = settlement.replace(day=min(settlement.day, 28))
    assume(settlement >= ISSUE)
    notionals = [100.0] * 4 + [70.0] * 6 + [25.0] * 6
    assert_matches_quantlib(term, settlement, y, notionals)


def test_period_adjusted_away_to_before_issue_is_a_clear_error():
    # Issued on Saturday 1 January 2005, maturing Sunday: "preceding" gives Friday.
    term = TermSheet(
        issue_date=date(2005, 1, 1),
        maturity_date=date(2005, 1, 2),
        coupon_rate=0.07,
        adjust_accrual=True,
        business_day_convention=BusinessDayConvention.PRECEDING,
    )
    with pytest.raises(ValueError, match="before the period start"):
        cash_flows(term)


@pytest.mark.parametrize(
    "issue, maturity, eom",
    [
        (date(2024, 2, 29), date(2028, 2, 29), True),  # leap day to leap day
        (date(2024, 2, 29), date(2025, 2, 28), False),
        (date(2025, 8, 31), date(2030, 2, 28), True),
        (date(2025, 1, 30), date(2025, 1, 31), False),  # one-day bond
        (date(2025, 12, 31), date(2026, 1, 1), False),  # across a year end
    ],
)
@pytest.mark.parametrize("day_count", list(DayCount))
def test_awkward_dates(issue, maturity, eom, day_count):
    term = TermSheet(
        issue_date=issue, maturity_date=maturity, coupon_rate=0.07, eom=eom, day_count=day_count
    )
    flows = cash_flows(term)
    assert flows[-1].principal == 100
    assert all(f.interest >= 0 for f in flows)
    assert price_from_yield(term, issue, 0.07).dirty > 0
