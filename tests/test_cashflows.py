import math
from datetime import date, timedelta

import pytest
import QuantLib as ql
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendars import TARGET, BusinessDayConvention, Calendar
from bondengine.cashflows import cash_flows
from bondengine.daycount import DayCount
from bondengine.schedule import FREQUENCIES, StubType
from bondengine.termsheet import CouponType, TermSheet


def bond(**overrides):
    fields = {
        "issue_date": date(2025, 1, 15),
        "maturity_date": date(2030, 1, 15),
        "coupon_rate": 0.06,
    }
    return TermSheet(**(fields | overrides))


def floater(**overrides):
    return bond(**({"coupon_type": CouponType.FLOATING, "coupon_rate": 0.0} | overrides))


def to_ql(d):
    return ql.Date(d.day, d.month, d.year)


def test_regular_fixed_coupons():
    flows = cash_flows(bond())
    assert len(flows) == 10
    assert [f.interest for f in flows] == [3.0] * 10
    assert [f.principal for f in flows] == [0.0] * 9 + [100.0]


def test_payment_date_moves_but_accrual_does_not():
    # 15 February 2025 is a Saturday
    flows = cash_flows(bond(issue_date=date(2024, 8, 15), maturity_date=date(2025, 8, 15)))
    assert flows[0].payment_date == date(2025, 2, 17)
    assert flows[0].accrual_end == date(2025, 2, 15)
    assert flows[0].interest == 3.0


def test_adjusted_accrual_changes_the_coupon():
    flows = cash_flows(
        bond(
            issue_date=date(2024, 8, 15),
            maturity_date=date(2025, 8, 15),
            day_count=DayCount.ACT_360,
            adjust_accrual=True,
        )
    )
    assert flows[0].accrual_end == flows[1].accrual_start == date(2025, 2, 17)
    assert flows[0].interest == pytest.approx(100 * 0.06 * 186 / 360)


@given(
    st.dates(date(2000, 1, 1), date(2040, 12, 31)),
    st.integers(40, 30 * 365),
    st.sampled_from([1, 2, 4, 12]),
    st.sampled_from(list(StubType)),
)
def test_act_act_icma_coupons_including_stubs_match_quantlib(issue, tenor, frequency, stub):
    # Roll on a day that exists in every month, so both libraries agree on dates.
    issue = issue.replace(day=min(issue.day, 14))
    maturity = (issue + timedelta(days=tenor)).replace(day=15)
    term = bond(
        issue_date=issue,
        maturity_date=maturity,
        frequency=frequency,
        stub=stub,
        day_count=DayCount.ACT_ACT_ICMA,
    )
    periods = term.schedule()
    # QuantLib needs a neighbouring period to infer a stub's reference period.
    if len(periods) < 2:
        return
    dates = ql.DateVector([to_ql(periods[0].start), *(to_ql(p.end) for p in periods)])
    tenor_ql = ql.Period(12 // frequency, ql.Months)
    schedule = ql.Schedule(
        dates,
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        tenor_ql,
        ql.DateGeneration.Backward,
        False,
        ql.BoolVector([p.is_regular for p in periods]),
    )
    theirs = ql.FixedRateBond(
        0, 100.0, schedule, [0.06], ql.ActualActual(ql.ActualActual.ISMA, schedule), ql.Unadjusted
    )
    expected = [c.amount() for c in theirs.cashflows()][:-1]  # last flow is principal
    assert [f.interest for f in cash_flows(term)] == pytest.approx(expected, abs=1e-10)


def test_zero_lag_fixing_is_never_on_a_holiday():
    # 15 February 2025 is a Saturday
    term = floater(
        issue_date=date(2025, 2, 15), maturity_date=date(2025, 8, 15), fixing_lag_days=0
    )
    asked = []
    cash_flows(term, lambda day: asked.append(day) or 0.05)
    assert asked == [date(2025, 2, 14)]


def test_zero_coupon():
    (flow,) = cash_flows(bond(coupon_type=CouponType.ZERO, coupon_rate=0.0))
    assert (flow.interest, flow.principal) == (0.0, 100.0)
    assert flow.payment_date == date(2030, 1, 15)


def test_floating_coupon_uses_fixing_lag_spread_floor_and_cap():
    fixings = {date(2025, 1, 13): -0.02, date(2025, 7, 11): 0.20, date(2026, 1, 13): 0.04}
    term = floater(maturity_date=date(2026, 7, 15), spread=0.01, floor=0.0, cap=0.08)
    flows = cash_flows(term, fixings.__getitem__)
    assert [f.rate for f in flows] == pytest.approx([0.0, 0.08, 0.05])


def test_floating_without_floor_can_pay_a_negative_coupon():
    flows = cash_flows(floater(), lambda _: -0.01)
    assert all(f.interest < 0 for f in flows)


@pytest.mark.parametrize("index_rate", [None, lambda _: math.nan, lambda _: math.inf])
def test_floating_rejects_missing_or_non_finite_index(index_rate):
    with pytest.raises(ValueError):
        cash_flows(floater(), index_rate)


def test_amortizing_interest_follows_outstanding_principal():
    term = bond(
        maturity_date=date(2027, 1, 15),
        amortization=[(date(2025, 7, 15), 40.0), (date(2026, 7, 15), 35.0)],
    )
    flows = cash_flows(term)
    assert [f.outstanding for f in flows] == [100.0, 60.0, 60.0, 25.0]
    assert [f.principal for f in flows] == [40.0, 0.0, 35.0, 25.0]
    assert [f.interest for f in flows] == pytest.approx([3.0, 1.8, 1.8, 0.75])


def test_fully_repaid_bond_stops_early():
    term = bond(amortization=[(date(2025, 7, 15), 50.0), (date(2026, 1, 15), 50.0)])
    assert len(cash_flows(term)) == 2


@given(
    st.floats(1.0, 1e9),
    st.sampled_from(FREQUENCIES),
    st.sampled_from([c for c in DayCount]),
    st.sampled_from(list(StubType)),
    st.lists(st.floats(0.01, 1.0), min_size=0, max_size=8),
    st.integers(100, 20 * 365),
)
def test_principal_repaid_always_equals_face(face, frequency, day_count, stub, weights, tenor):
    issue = date(2025, 1, 31)
    plain = bond(
        issue_date=issue,
        maturity_date=issue + timedelta(days=tenor),
        face=face,
        frequency=frequency,
        day_count=day_count,
        stub=stub,
        calendar=TARGET,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
    )
    dates = [p.end for p in plain.schedule()][: len(weights)]
    total = sum(weights) or 1.0
    amortization = [(d, face * w / total) for d, w in zip(dates, weights)]
    term = bond(
        **{
            name: getattr(plain, name)
            for name in ("issue_date", "maturity_date", "face", "frequency", "day_count", "stub")
        },
        calendar=TARGET,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        amortization=amortization,
    )
    flows = cash_flows(term)

    assert math.fsum(f.principal for f in flows) == pytest.approx(face, rel=1e-12)
    assert all(f.principal >= 0 and f.interest >= 0 and f.outstanding > 0 for f in flows)
    assert all(TARGET.is_business_day(f.payment_date) for f in flows)
    assert [f.payment_date for f in flows] == sorted(f.payment_date for f in flows)
    assert cash_flows(term) == flows  # deterministic


def test_calendar_without_coverage_fails_loudly():
    short = Calendar.from_holidays("2025 only", [date(2025, 1, 1)])
    with pytest.raises(ValueError):
        cash_flows(bond(calendar=short))


@pytest.mark.parametrize(
    "overrides",
    [
        {"maturity_date": date(2025, 1, 15)},
        {"face": 0},
        {"face": math.nan},
        {"coupon_rate": 6.0},  # percent entered instead of decimal
        {"coupon_rate": -0.01},
        {"coupon_rate": math.inf},
        {"frequency": 7},
        {"coupon_type": CouponType.ZERO, "coupon_rate": 0.0, "frequency": 7},
        {"spread": 0.01},  # not a floater
        {"floor": 0.0},  # not a floater
        {"coupon_type": CouponType.ZERO},  # still has a coupon rate
        {"day_count": DayCount.ACT_ACT_ICMA, "adjust_accrual": True},
        {"amortization": [(date(2025, 8, 1), 10.0)]},  # not a coupon date
        {"amortization": [(date(2025, 7, 15), 101.0)]},
        {"amortization": [(date(2025, 7, 15), -1.0)]},
        {"amortization": [(date(2026, 1, 15), 1.0), (date(2025, 7, 15), 1.0)]},
        {"amortization": [(date(2025, 7, 15), 1.0), (date(2025, 7, 15), 1.0)]},
    ],
)
def test_invalid_term_sheets_are_rejected(overrides):
    with pytest.raises(ValueError):
        bond(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [{"day_count": "ACT/360"}, {"stub": "short front"}, {"issue_date": "2025-01-15"}],
)
def test_wrong_types_are_rejected(overrides):
    with pytest.raises(TypeError):
        bond(**overrides)


def test_floor_above_cap_is_rejected():
    with pytest.raises(ValueError):
        floater(floor=0.05, cap=0.04)
