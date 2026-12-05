import math
from datetime import date, timedelta
from pathlib import Path

import pytest
import QuantLib as ql
from hypothesis import given
from hypothesis import strategies as st

from bondengine.curve import DiscountCurve, bootstrap
from bondengine.daycount import DayCount
from bondengine.marketdata import load_market
from bondengine.pricing import Compounding, dirty_price_and_slope, pricing_inputs
from bondengine.risk import (
    curve_risk,
    key_rate_dv01,
    price_from_curve,
    yield_risk,
    z_spread,
)
from bondengine.termsheet import CouponType, TermSheet

CURVE = bootstrap(*load_market(Path(__file__).parents[1] / "data" / "sample_market.json"))
SETTLEMENT = CURVE.reference_date


def bond(**overrides):
    fields = {
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2035, 1, 15),
        "coupon_rate": 0.07,
    }
    return TermSheet(**(fields | overrides))


@given(
    st.integers(1, 30),
    st.floats(0, 0.15),
    st.floats(-0.03, 0.3),
    st.sampled_from([1, 2, 4, 12]),
    st.sampled_from(list(Compounding)),
    st.integers(0, 300),
)
def test_analytic_risk_matches_finite_differences(years, coupon, y, frequency, compounding, days):
    term = bond(
        maturity_date=date(2026 + years, 1, 15), coupon_rate=coupon, frequency=frequency
    )
    inputs = pricing_inputs(term, date(2025, 1, 15) + timedelta(days=days))
    risk = yield_risk(inputs, y, compounding)

    h = 1e-4
    low, mid, high = (
        dirty_price_and_slope(inputs, rate, compounding)[0] for rate in (y - h, y, y + h)
    )
    assert risk.modified_duration == pytest.approx((low - high) / (2 * h * mid), rel=1e-5)
    assert risk.convexity == pytest.approx((low + high - 2 * mid) / (h * h * mid), rel=1e-4)
    assert risk.dv01 == pytest.approx((low - high) / 2, rel=1e-5)
    factor = 1 if compounding is Compounding.CONTINUOUS else 1 + y / frequency
    assert risk.macaulay_duration == pytest.approx(risk.modified_duration * factor, rel=1e-12)


def test_zero_coupon_duration_is_its_maturity():
    term = bond(coupon_type=CouponType.ZERO, coupon_rate=0.0)
    risk = yield_risk(pricing_inputs(term, date(2025, 1, 15)), 0.06)
    assert risk.macaulay_duration == pytest.approx(10, abs=1e-12)


def test_duration_and_convexity_match_quantlib():
    settlement = date(2026, 4, 9)
    ql.Settings.instance().evaluationDate = ql.Date(9, 4, 2026)
    schedule = ql.Schedule(
        ql.Date(15, 1, 2025),
        ql.Date(15, 1, 2035),
        ql.Period(6, ql.Months),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    dc = ql.Thirty360(ql.Thirty360.BondBasis)
    theirs = ql.FixedRateBond(0, 100.0, schedule, [0.07], dc, ql.Unadjusted)
    rate = ql.InterestRate(0.065, dc, ql.Compounded, ql.Semiannual)
    day = ql.Date(9, 4, 2026)

    ours = yield_risk(pricing_inputs(bond(), settlement), 0.065)
    assert ours.modified_duration == pytest.approx(
        ql.BondFunctions.duration(theirs, rate, ql.Duration.Modified, day), rel=1e-9
    )
    assert ours.macaulay_duration == pytest.approx(
        ql.BondFunctions.duration(theirs, rate, ql.Duration.Macaulay, day), rel=1e-9
    )
    assert ours.convexity == pytest.approx(
        ql.BondFunctions.convexity(theirs, rate, day), rel=1e-9
    )


@given(st.floats(-0.02, 0.5))
def test_z_spread_recovers_the_price(spread):
    term = bond()
    dirty = price_from_curve(term, CURVE, spread=spread)
    clean = dirty - pricing_inputs(term, SETTLEMENT).accrued
    assert z_spread(term, CURVE, clean) == pytest.approx(spread, abs=1e-9)


@given(st.integers(1, 30), st.floats(0, 0.15))
def test_key_rate_dv01_adds_up_to_parallel_dv01(years, coupon):
    term = bond(maturity_date=date(2027 + years, 1, 15), coupon_rate=coupon)
    buckets = key_rate_dv01(term, CURVE)
    assert math.fsum(buckets.values()) == pytest.approx(curve_risk(term, CURVE).dv01, rel=1e-6)
    assert all(value >= 0 for value in buckets.values())


def test_fixed_bond_effective_duration_on_a_flat_curve():
    flat = DiscountCurve(SETTLEMENT, (1.0,), (-0.07,))
    term = bond(coupon_type=CouponType.ZERO, coupon_rate=0.0)
    risk = curve_risk(term, flat)
    years = (date(2035, 1, 15) - SETTLEMENT).days / 365
    assert risk.effective_duration == pytest.approx(years, rel=1e-6)
    assert risk.effective_convexity == pytest.approx(years**2, rel=1e-4)


def test_floating_bond_has_little_rate_risk():
    term = bond(
        issue_date=SETTLEMENT,
        maturity_date=date(2031, 12, 7),
        coupon_type=CouponType.FLOATING,
        coupon_rate=0.0,
        day_count=DayCount.ACT_360,
        fixing_lag_days=0,
    )

    def projection(curve):
        return curve.index_rate(6, spot_lag_days=0)

    risk = curve_risk(term, CURVE, projection=projection)
    # Close to par, and exposed only until about the next reset.
    assert risk.dirty == pytest.approx(100, abs=0.2)
    assert abs(risk.effective_duration) < 0.6


@pytest.mark.parametrize("keys", [(), (2.0, 1.0), (0.0, 1.0), (1.0, 1.0)])
def test_bad_key_tenors_are_rejected(keys):
    with pytest.raises(ValueError):
        key_rate_dv01(bond(), CURVE, keys)


def test_matured_bond_is_rejected():
    with pytest.raises(ValueError):
        price_from_curve(bond(maturity_date=date(2026, 1, 15)), CURVE)
