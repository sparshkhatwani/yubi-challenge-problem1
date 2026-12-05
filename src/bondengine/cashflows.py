"""Turn a term sheet into dated cash flows."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from bondengine.calendars import BusinessDayConvention
from bondengine.daycount import DayCount, year_fraction
from bondengine.schedule import Period
from bondengine.termsheet import PRINCIPAL_TOLERANCE, CouponType, TermSheet

# Index rate (decimal) for a given fixing date.
IndexRate = Callable[[date], float]


@dataclass(frozen=True, slots=True)
class CashFlow:
    payment_date: date
    accrual_start: date
    accrual_end: date
    accrual_fraction: float
    rate: float  # annual coupon rate applied
    outstanding: float  # principal on which interest accrued
    interest: float
    principal: float

    @property
    def total(self) -> float:
        return self.interest + self.principal


def accrual_fraction(term: TermSheet, period: Period, start: date, end: date) -> float:
    """Year fraction for the part `start`..`end` of a coupon period."""
    if term.day_count is not DayCount.ACT_ACT_ICMA:
        return year_fraction(start, end, term.day_count, eom=term.eom)
    return math.fsum(
        year_fraction(
            max(start, ref_start),
            min(end, ref_end),
            term.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=term.frequency,
        )
        for ref_start, ref_end in period.reference_periods
        if max(start, ref_start) < min(end, ref_end)
    )


def cash_flows(
    term: TermSheet, index_rate: IndexRate | None = None, *, settled: date | None = None
) -> tuple[CashFlow, ...]:
    """All cash flows of the bond, in payment order.

    Floating-rate bonds need `index_rate`, which is called once per period with
    that period's fixing date. Coupons paid on or before `settled` are not
    looked up, so old fixings are not needed; their rate and interest are NaN.
    """
    if term.coupon_type is CouponType.FLOATING and index_rate is None:
        raise ValueError("a floating-rate bond needs index_rate")
    if term.coupon_type is CouponType.ZERO:
        return (_zero_coupon_flow(term),)

    repayments = dict(term.amortization)
    outstanding = term.face
    dust = PRINCIPAL_TOLERANCE * term.face
    flows: list[CashFlow] = []
    periods = term.schedule()
    for number, period in enumerate(periods, start=1):
        start, end = _accrual_dates(term, period)
        fraction = accrual_fraction(term, period, start, end)
        payment = term.calendar.adjust(period.end, term.business_day_convention)
        paid = settled is not None and payment <= settled
        if paid and term.coupon_type is CouponType.FLOATING:
            rate = math.nan
        else:
            rate = _coupon_rate(term, start, index_rate)

        scheduled = repayments.get(period.end, 0.0)
        principal = outstanding if number == len(periods) else scheduled
        # Treat a rounding remainder as fully repaid.
        if outstanding - principal <= dust:
            principal = outstanding

        flows.append(
            CashFlow(
                payment_date=payment,
                accrual_start=start,
                accrual_end=end,
                accrual_fraction=fraction,
                rate=rate,
                outstanding=outstanding,
                interest=outstanding * rate * fraction,
                principal=principal,
            )
        )
        outstanding -= principal
        if outstanding == 0:
            break
    return tuple(flows)


def _accrual_dates(term: TermSheet, period: Period) -> tuple[date, date]:
    if not term.adjust_accrual:
        return period.start, period.end
    start = (
        period.start
        if period.start == term.issue_date
        else term.calendar.adjust(period.start, term.business_day_convention)
    )
    end = term.calendar.adjust(period.end, term.business_day_convention)
    if end < start:
        raise ValueError(
            f"adjusting the period end {period.end} moves it before the period start {start}"
        )
    return start, end


def _coupon_rate(term: TermSheet, accrual_start: date, index_rate: IndexRate | None) -> float:
    if term.coupon_type is CouponType.FIXED:
        return term.coupon_rate
    # No rate is published on a holiday, which matters when the lag is zero.
    fixing_date = term.calendar.adjust(
        term.calendar.add_business_days(accrual_start, -term.fixing_lag_days),
        BusinessDayConvention.PRECEDING,
    )
    index = index_rate(fixing_date)
    if not math.isfinite(index):
        raise ValueError(f"index_rate returned {index} for {fixing_date}")
    rate = index + term.spread
    if term.floor is not None:
        rate = max(rate, term.floor)
    if term.cap is not None:
        rate = min(rate, term.cap)
    return rate


def _zero_coupon_flow(term: TermSheet) -> CashFlow:
    payment = term.calendar.adjust(term.maturity_date, term.business_day_convention)
    return CashFlow(
        payment_date=payment,
        accrual_start=term.issue_date,
        accrual_end=term.maturity_date,
        accrual_fraction=0.0,
        rate=0.0,
        outstanding=term.face,
        interest=0.0,
        principal=term.face,
    )
