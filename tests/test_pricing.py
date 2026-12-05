import math
from datetime import date, timedelta

import pytest
import QuantLib as ql
from hypothesis import assume, given
from hypothesis import strategies as st

from bondengine.cashflows import cash_flows
from bondengine.daycount import DayCount
from bondengine.pricing import (
    Compounding,
    dirty_price_and_slope,
    price_from_yield,
    pricing_inputs,
    yield_from_price,
)
from bondengine.schedule import FREQUENCIES, StubType
from bondengine.solver import solve_decreasing
from bondengine.termsheet import CouponType, TermSheet


def bond(**overrides):
    fields = {
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2035, 1, 15),
        "coupon_rate": 0.06,
    }
    return TermSheet(**(fields | overrides))


@st.composite
def bonds_with_settlement(draw):
    issue = draw(st.dates(date(2000, 1, 1), date(2040, 12, 31)))
    tenor = draw(st.integers(60, 30 * 365))
    coupon_type = draw(st.sampled_from([CouponType.FIXED, CouponType.ZERO]))
    term = TermSheet(
        issue_date=issue,
        maturity_date=issue + timedelta(days=tenor),
        coupon_type=coupon_type,
        coupon_rate=draw(st.floats(0, 0.2)) if coupon_type is CouponType.FIXED else 0.0,
        frequency=draw(st.sampled_from(FREQUENCIES)),
        day_count=draw(st.sampled_from(list(DayCount))),
        stub=draw(st.sampled_from(list(StubType))),
        eom=draw(st.booleans()),
    )
    # At least 30 days before maturity, so the price still depends on the yield.
    settlement = issue + timedelta(days=draw(st.integers(0, tenor - 30)))
    return term, settlement


yields = st.floats(-0.05, 0.5)
compoundings = st.sampled_from(list(Compounding))


@given(bonds_with_settlement(), yields, compoundings)
def test_yield_recovers_the_price_it_came_from(case, y, compounding):
    term, settlement = case
    quote = price_from_yield(term, settlement, y, compounding=compounding)
    solved = yield_from_price(term, settlement, quote.clean, compounding=compounding)

    assert solved.quote.yield_rate == pytest.approx(y, abs=1e-7)
    again = price_from_yield(term, settlement, solved.quote.yield_rate, compounding=compounding)
    assert again.clean == pytest.approx(quote.clean, abs=1e-8, rel=1e-10)


@given(bonds_with_settlement(), yields, st.floats(0.0001, 0.1), compoundings)
def test_price_falls_as_yield_rises(case, y, bump, compounding):
    term, settlement = case
    low = price_from_yield(term, settlement, y, compounding=compounding)
    high = price_from_yield(term, settlement, y + bump, compounding=compounding)
    assert high.dirty < low.dirty


@given(bonds_with_settlement(), yields)
def test_clean_plus_accrued_is_dirty_and_accrued_is_bounded(case, y):
    term, settlement = case
    quote = price_from_yield(term, settlement, y)
    assert quote.clean + quote.accrued == pytest.approx(quote.dirty, abs=1e-9)
    coupons = math.fsum(f.interest for f in cash_flows(term) if f.payment_date > settlement)
    assert 0 <= quote.accrued <= coupons + 1e-9


@given(bonds_with_settlement(), yields)
def test_analytic_slope_matches_finite_difference(case, y):
    inputs = pricing_inputs(*case)
    h = 1e-6
    numeric = (
        dirty_price_and_slope(inputs, y + h)[0] - dirty_price_and_slope(inputs, y - h)[0]
    ) / (2 * h)
    assert dirty_price_and_slope(inputs, y)[1] == pytest.approx(numeric, rel=1e-4, abs=1e-5)


@pytest.mark.parametrize("day_count", [DayCount.THIRTY_360_US, DayCount.ACT_ACT_ICMA])
@pytest.mark.parametrize("frequency", [1, 2, 4])
def test_par_bond_on_a_coupon_date_prices_at_face(day_count, frequency):
    term = bond(day_count=day_count, frequency=frequency)
    quote = price_from_yield(term, date(2027, 1, 15), 0.06)
    assert quote.accrued == 0
    assert quote.dirty == pytest.approx(100, abs=1e-10)


def test_zero_coupon_matches_closed_form():
    term = bond(coupon_type=CouponType.ZERO, coupon_rate=0.0, maturity_date=date(2030, 1, 15))
    quote = price_from_yield(term, date(2025, 1, 15), 0.05)
    assert quote.clean == pytest.approx(100 / 1.025**10, abs=1e-12)


def test_coupon_delayed_by_a_weekend_still_belongs_to_the_buyer():
    # The 15 February 2025 coupon is a Saturday and pays on Monday the 17th.
    term = bond(issue_date=date(2024, 8, 15), maturity_date=date(2026, 8, 15))
    sunday = price_from_yield(term, date(2025, 2, 16), 0.06)
    monday = price_from_yield(term, date(2025, 2, 17), 0.06)

    assert sunday.accrued == pytest.approx(3.0 + 6.0 / 360)
    assert monday.accrued == pytest.approx(6.0 * 2 / 360)
    assert sunday.clean == pytest.approx(monday.clean, abs=0.01)


def test_floating_bond_at_index_yield_prices_at_par_on_a_coupon_date():
    term = bond(
        coupon_type=CouponType.FLOATING, coupon_rate=0.0, day_count=DayCount.ACT_ACT_ICMA
    )
    quote = price_from_yield(term, date(2027, 1, 15), 0.04, index_rate=lambda _: 0.04)
    assert quote.dirty == pytest.approx(100, abs=1e-10)


def test_amortizing_bond_round_trip():
    term = bond(amortization=[(date(2028, 1, 15), 40.0), (date(2031, 1, 15), 30.0)])
    quote = price_from_yield(term, date(2029, 3, 3), 0.071)
    solved = yield_from_price(term, date(2029, 3, 3), quote.clean)
    assert solved.quote.yield_rate == pytest.approx(0.071, abs=1e-10)


def to_ql(d):
    return ql.Date(d.day, d.month, d.year)


@given(
    st.integers(2005, 2035),
    st.integers(1, 12),
    st.integers(2, 30),
    st.sampled_from([1, 2, 4]),
    st.sampled_from([DayCount.THIRTY_360_US, DayCount.ACT_ACT_ICMA]),
    st.floats(0, 0.15),
    st.floats(0.001, 0.2),
    st.integers(0, 10_000),
)
def test_price_accrued_and_yield_match_quantlib(
    year, month, tenor, frequency, day_count, coupon, y, offset
):
    issue, maturity = date(year, month, 15), date(year + tenor, month, 15)
    settlement = issue + timedelta(days=offset % ((maturity - issue).days - 40))
    # Settle early in a month, away from the 31st where 30/360 variants differ.
    settlement = settlement.replace(day=min(settlement.day, 28))
    assume(settlement >= issue)
    term = bond(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        frequency=frequency,
        day_count=day_count,
    )

    schedule = ql.Schedule(
        to_ql(issue),
        to_ql(maturity),
        ql.Period(12 // frequency, ql.Months),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    dc = (
        ql.Thirty360(ql.Thirty360.BondBasis)
        if day_count is DayCount.THIRTY_360_US
        else ql.ActualActual(ql.ActualActual.ISMA, schedule)
    )
    theirs = ql.FixedRateBond(0, 100.0, schedule, [coupon], dc, ql.Unadjusted)
    ql.Settings.instance().evaluationDate = to_ql(settlement)

    ours = price_from_yield(term, settlement, y)
    # Skip the days between a coupon date and its delayed payment.
    delayed = any(
        f.accrual_end <= settlement < f.payment_date for f in cash_flows(term)
    )
    assume(not delayed)

    args = (dc, ql.Compounded, frequency, to_ql(settlement))
    assert ours.accrued == pytest.approx(
        ql.BondFunctions.accruedAmount(theirs, to_ql(settlement)), abs=1e-9
    )
    clean = ql.BondFunctions.cleanPrice(theirs, y, *args)
    assert ours.clean == pytest.approx(clean, abs=1e-8)

    theirs_yield = ql.BondFunctions.bondYield(
        theirs, ql.BondPrice(clean, ql.BondPrice.Clean), *args, 1e-12, 200, 0.05
    )
    solved = yield_from_price(term, settlement, clean)
    assert solved.quote.yield_rate == pytest.approx(theirs_yield, abs=1e-8)


# Prices far from par, where Newton overshoots and the fallback has to work.
@pytest.mark.parametrize("clean", [0.01, 1.0, 20.0, 300.0, 1_000.0, 100_000.0])
@pytest.mark.parametrize("compounding", list(Compounding))
def test_extreme_prices_still_solve(clean, compounding):
    term = bond(maturity_date=date(2055, 1, 15))
    solved = yield_from_price(term, date(2025, 1, 15), clean, compounding=compounding)
    again = price_from_yield(
        term, date(2025, 1, 15), solved.quote.yield_rate, compounding=compounding
    )
    assert again.clean == pytest.approx(clean, rel=1e-9)


def test_bad_guess_falls_back_to_bisection():
    solved = yield_from_price(bond(), date(2025, 1, 15), 100.0, guess=500.0)
    assert solved.method == "bracketed"
    assert solved.quote.yield_rate == pytest.approx(0.06, abs=1e-10)


def test_normal_prices_solve_quickly_with_newton():
    solved = yield_from_price(bond(), date(2026, 4, 9), 93.25)
    assert solved.method == "newton"
    assert solved.iterations <= 8


@pytest.mark.parametrize(
    "settlement",
    [date(2025, 1, 14), date(2035, 1, 15), date(2040, 1, 1)],
)
def test_settlement_outside_the_life_is_rejected(settlement):
    with pytest.raises(ValueError):
        price_from_yield(bond(), settlement, 0.05)


@pytest.mark.parametrize("clean", [math.nan, math.inf, -5.0])
def test_impossible_prices_are_rejected(clean):
    with pytest.raises(ValueError):
        yield_from_price(bond(), date(2025, 1, 15), clean)


@pytest.mark.parametrize("y", [math.nan, math.inf, -2.0, -3.0])
def test_impossible_yields_are_rejected(y):
    with pytest.raises(ValueError):
        price_from_yield(bond(), date(2025, 1, 15), y)


def test_solver_refuses_an_answer_it_cannot_make_accurate():
    # A step function jumps over the target, so no x gives it.
    with pytest.raises(ValueError):
        solve_decreasing(
            lambda x: (2.0 if x < 1 else 0.0, 0.0), 1.0, 0.0, tolerance=1e-12
        )


def test_negative_cash_flows_have_no_yield():
    term = bond(coupon_type=CouponType.FLOATING, coupon_rate=0.0)
    with pytest.raises(ValueError):
        yield_from_price(term, date(2025, 1, 15), 100.0, index_rate=lambda _: -0.01)


def test_results_are_identical_across_runs():
    first = yield_from_price(bond(), date(2026, 4, 9), 93.25)
    assert all(yield_from_price(bond(), date(2026, 4, 9), 93.25) == first for _ in range(20))


@given(
    st.integers(2005, 2035),
    st.integers(1, 4),
    st.integers(3, 20),
    st.sampled_from([StubType.SHORT_FRONT, StubType.LONG_FRONT]),
    st.floats(0.0, 0.15),
    st.floats(0.001, 0.2),
    st.integers(0, 500),
)
def test_stubbed_bond_price_matches_quantlib(year, issue_month, tenor, stub, coupon, y, offset):
    issue, maturity = date(year, issue_month, 3), date(year + tenor, 11, 15)
    settlement = issue + timedelta(days=offset)  # inside the stub and just after it
    term = bond(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        stub=stub,
        day_count=DayCount.ACT_ACT_ICMA,
    )
    assume(not any(f.accrual_end <= settlement < f.payment_date for f in cash_flows(term)))

    periods = term.schedule()
    schedule = ql.Schedule(
        ql.DateVector([to_ql(issue), *(to_ql(p.end) for p in periods)]),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.Period(6, ql.Months),
        ql.DateGeneration.Backward,
        False,
        ql.BoolVector([p.is_regular for p in periods]),
    )
    dc = ql.ActualActual(ql.ActualActual.ISMA, schedule)
    theirs = ql.FixedRateBond(0, 100.0, schedule, [coupon], dc, ql.Unadjusted)

    ours = price_from_yield(term, settlement, y)
    ql_settlement = to_ql(settlement)
    assert ours.accrued == pytest.approx(
        ql.BondFunctions.accruedAmount(theirs, ql_settlement), abs=1e-9
    )
    expected = ql.BondFunctions.cleanPrice(theirs, y, dc, ql.Compounded, 2, ql_settlement)
    assert ours.clean == pytest.approx(expected, abs=1e-8)
