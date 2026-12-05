"""Random inputs across every convention at once.

The rule: a result that is finite and self-consistent, or a ValueError with a
message. Never another exception, NaN or a silently impossible number.
"""

import json
import math
from datetime import date, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bondengine import service
from bondengine.calendars import TARGET, US_GOVERNMENT_BOND, WEEKENDS_ONLY, BusinessDayConvention
from bondengine.cashflows import cash_flows
from bondengine.daycount import DayCount
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.schedule import FREQUENCIES, StubType, build_schedule
from bondengine.termsheet import CouponType, TermSheet


@st.composite
def term_sheets(draw):
    issue = draw(st.dates(date(2005, 1, 1), date(2050, 12, 31)))
    maturity = issue + timedelta(days=draw(st.integers(1, 12_000)))
    coupon_type = draw(st.sampled_from(list(CouponType)))
    fields = {
        "issue_date": issue,
        "maturity_date": maturity,
        "coupon_type": coupon_type,
        "face": draw(st.sampled_from([0.01, 1.0, 100.0, 1_000.0, 1e9])),
        "frequency": draw(st.sampled_from(FREQUENCIES)),
        "day_count": draw(st.sampled_from(list(DayCount))),
        "calendar": draw(st.sampled_from([WEEKENDS_ONLY, TARGET, US_GOVERNMENT_BOND])),
        "business_day_convention": draw(st.sampled_from(list(BusinessDayConvention))),
        "eom": draw(st.booleans()),
        "stub": draw(st.sampled_from(list(StubType))),
    }
    if fields["day_count"] is not DayCount.ACT_ACT_ICMA:
        fields["adjust_accrual"] = draw(st.booleans())
    if coupon_type is CouponType.FIXED:
        fields["coupon_rate"] = draw(st.floats(0, 0.5))
    if coupon_type is CouponType.FLOATING:
        fields["spread"] = draw(st.floats(-0.02, 0.05))
        fields["floor"] = draw(st.sampled_from([None, 0.0]))
        fields["fixing_lag_days"] = draw(st.integers(0, 5))
    schedule_fields = {k: fields[k] for k in ("stub", "eom")}
    if coupon_type is not CouponType.ZERO and draw(st.booleans()):
        regular = build_schedule(
            issue, maturity, fields["frequency"], eom=fields["eom"]
        )
        if len(regular) > 1:  # any later date on the maturity-anchored grid
            fields["first_coupon_date"] = draw(st.sampled_from([p.end for p in regular[:-1]]))
            fields["stub"] = schedule_fields["stub"] = StubType.SHORT_FRONT
            schedule_fields["first_coupon"] = fields["first_coupon_date"]
    if coupon_type is not CouponType.ZERO and draw(st.booleans()):
        ends = [
            p.end
            for p in build_schedule(issue, maturity, fields["frequency"], **schedule_fields)
        ]
        chosen = sorted(draw(st.sets(st.sampled_from(ends), max_size=5)))
        fields["amortization"] = [(d, fields["face"] / (len(chosen) + 1)) for d in chosen]
    return TermSheet(**fields)


def index_for(term):
    return (lambda _: 0.06) if term.coupon_type is CouponType.FLOATING else None


@settings(max_examples=1500, suppress_health_check=[HealthCheck.too_slow])
@given(term_sheets(), st.data())
def test_any_term_sheet_prices_consistently_or_fails_clearly(term, data):
    settlement = term.issue_date + timedelta(
        days=data.draw(st.integers(0, (term.maturity_date - term.issue_date).days))
    )
    try:
        flows = cash_flows(term, index_for(term))
    except ValueError as error:
        assert "before the period start" in str(error)
        return
    assert math.isclose(math.fsum(f.principal for f in flows), term.face, rel_tol=1e-9)
    assert all(math.isfinite(f.interest) and f.accrual_fraction >= 0 for f in flows)

    if settlement >= flows[-1].payment_date:
        return  # covered by test_settlement_outside_the_life_is_rejected
    quote = price_from_yield(term, settlement, 0.07, index_rate=index_for(term))
    assert math.isfinite(quote.dirty) and quote.dirty > 0
    assert math.isclose(quote.clean + quote.accrued, quote.dirty, rel_tol=1e-12)
    assert quote.accrued >= -1e-9 * term.face

    try:
        solved = yield_from_price(term, settlement, quote.clean, index_rate=index_for(term))
    except ValueError as error:
        assert "does not depend on yield" in str(error)
        return
    again = price_from_yield(
        term, settlement, solved.quote.yield_rate, index_rate=index_for(term)
    )
    assert math.isclose(again.dirty, quote.dirty, rel_tol=1e-9)


junk = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(-(10**20), 10**20)
    | st.floats()
    | st.text(max_size=8)
    | st.sampled_from(["2026-01-01", "9999-12-31", "0001-01-01", "ACT/360", "zero", "floating"]),
    lambda children: st.lists(children, max_size=4)
    | st.dictionaries(st.text(max_size=8), children, max_size=4),
    max_leaves=10,
)

REQUESTS = {
    "price": {
        "term": {"issue_date": "2025-01-15", "maturity_date": "2030-01-15", "coupon_rate": 0.07},
        "settlement": "2026-12-07",
        "yield": 0.07,
    },
    "curve": {
        "market": {
            "settlement": "2026-12-07",
            "deposits": [{"maturity": "2027-06-07", "rate": 0.065}],
        }
    },
    "demand": {
        "term": {"issue_date": "2025-01-15", "maturity_date": "2030-01-15", "coupon_rate": 0.07},
        "settlement": "2026-12-07",
        "quantity": 600,
    },
    "batch": {
        "bonds": [{"issue_date": "2025-01-15", "maturity_date": "2030-01-15"}],
        "settlement": "2026-12-07",
        "yields": [0.07],
    },
}

TERM_FIELDS = [
    "issue_date", "maturity_date", "coupon_type", "face", "coupon_rate", "spread", "floor",
    "cap", "fixing_lag_days", "frequency", "day_count", "calendar",
    "business_day_convention", "adjust_accrual", "eom", "stub", "amortization",
    "first_coupon_date",
]  # fmt: skip


def paths(value, prefix=()):
    """Every location inside a request that can be overwritten."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield prefix + (key,)
            yield from paths(child, prefix + (key,))
    elif isinstance(value, list):
        for i, child in enumerate(value):
            yield prefix + (i,)
            yield from paths(child, prefix + (i,))


@settings(max_examples=2000, suppress_health_check=[HealthCheck.too_slow])
@given(st.sampled_from(sorted(REQUESTS)), st.data())
def test_damaged_requests_never_crash_the_service(name, data):
    request = json.loads(json.dumps(REQUESTS[name]))
    locations = list(paths(request))
    if "term" in request:
        locations += [("term", field) for field in TERM_FIELDS]
    path = data.draw(st.sampled_from(locations))
    target = request
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = data.draw(junk)

    try:
        result = getattr(service, name)(request)
    except (ValueError, TypeError, KeyError, ArithmeticError):
        return  # the API and CLI turn these into error messages
    json.dumps(result, allow_nan=False)
