"""Price, accrued interest and yield.

A cash flow belongs to the buyer if it is paid after settlement. Discounting
follows street convention: times are measured on contractual dates, so a payment
delayed by a holiday does not change the yield.
"""

import math
from dataclasses import dataclass
from datetime import date
from enum import Enum

from bondengine.cashflows import IndexRate, accrual_fraction, cash_flows
from bondengine.dates import require_date
from bondengine.schedule import Period, build_schedule
from bondengine.solver import solve_decreasing
from bondengine.termsheet import CouponType, TermSheet

# Largest acceptable price error, relative to the dirty price being matched.
_PRICE_TOLERANCE = 1e-12


class Compounding(Enum):
    PERIODIC = "periodic"  # at the coupon frequency (bond-equivalent yield)
    CONTINUOUS = "continuous"


@dataclass(frozen=True, slots=True)
class PricingInputs:
    """Everything needed to value a bond at one settlement date."""

    settlement: date
    amounts: tuple[float, ...]  # remaining cash flows
    times: tuple[float, ...]  # years from settlement, one per amount
    accrued: float
    frequency: int


@dataclass(frozen=True, slots=True)
class Quote:
    settlement: date
    yield_rate: float
    clean: float
    dirty: float
    accrued: float


@dataclass(frozen=True, slots=True)
class YieldSolution:
    quote: Quote
    iterations: int
    method: str  # "newton" or "bracketed"


def pricing_inputs(
    term: TermSheet, settlement: date, index_rate: IndexRate | None = None
) -> PricingInputs:
    require_date(settlement, "settlement")
    if settlement < term.issue_date:
        raise ValueError(f"settlement {settlement} is before issue {term.issue_date}")

    flows = cash_flows(term, index_rate, settled=settlement)
    if settlement >= flows[-1].payment_date:
        raise ValueError(f"nothing is left to pay after settlement {settlement}")

    zero = term.coupon_type is CouponType.ZERO
    # A zero-coupon bond measures time on the coupon periods it would have had.
    periods = (
        build_schedule(
            term.issue_date, term.maturity_date, term.frequency, stub=term.stub, eom=term.eom
        )
        if zero
        else term.schedule()
    )

    amounts: list[float] = []
    times: list[float] = []
    accrued: list[float] = []
    if zero:
        amounts.append(flows[0].total)
        times.append(
            math.fsum(_remaining(term, p, p.start, p.end, settlement) for p in periods)
        )
    else:
        elapsed_time = 0.0
        # An amortizing bond can be repaid before its last scheduled period.
        for period, flow in zip(periods, flows, strict=False):
            start, end = flow.accrual_start, flow.accrual_end
            elapsed_time += _remaining(term, period, start, end, settlement)
            if flow.payment_date <= settlement:
                continue
            amounts.append(flow.total)
            times.append(elapsed_time)
            if start < settlement:
                fraction = accrual_fraction(term, period, start, min(settlement, end))
                accrued.append(flow.outstanding * flow.rate * fraction)

    return PricingInputs(
        settlement=settlement,
        amounts=tuple(amounts),
        times=tuple(times),
        accrued=math.fsum(accrued),
        frequency=term.frequency,
    )


def _remaining(term: TermSheet, period: Period, start: date, end: date, settlement: date) -> float:
    """Years of the period `start`..`end` that are still to run at settlement.

    Computed as the whole period minus the elapsed part, so that elapsed and
    remaining time always add up to the period, even under 30/360.
    """
    if end <= settlement:
        return 0.0
    full = accrual_fraction(term, period, start, end)
    if start >= settlement:
        return full
    return full - accrual_fraction(term, period, start, settlement)


def dirty_price_and_slope(
    inputs: PricingInputs, yield_rate: float, compounding: Compounding = Compounding.PERIODIC
) -> tuple[float, float]:
    """Present value of the remaining flows and its derivative in the yield."""
    m = inputs.frequency
    values: list[float] = []
    slopes: list[float] = []
    try:
        if compounding is Compounding.CONTINUOUS:
            for amount, t in zip(inputs.amounts, inputs.times):
                value = amount * math.exp(-yield_rate * t)
                values.append(value)
                slopes.append(-t * value)
        else:
            base = 1 + yield_rate / m
            if base <= 0:
                raise ValueError(f"yield {yield_rate} is at or below -{m} (-100% per period)")
            log_base = math.log1p(yield_rate / m)
            for amount, t in zip(inputs.amounts, inputs.times):
                value = amount * math.exp(-m * t * log_base)
                values.append(value)
                slopes.append(-t * value / base)
        return math.fsum(values), math.fsum(slopes)
    except OverflowError:
        return math.inf, -math.inf


def price_from_yield(
    term: TermSheet,
    settlement: date,
    yield_rate: float,
    *,
    compounding: Compounding = Compounding.PERIODIC,
    index_rate: IndexRate | None = None,
) -> Quote:
    _check_compounding(compounding)
    if not math.isfinite(yield_rate):
        raise ValueError(f"yield_rate must be finite, got {yield_rate}")
    inputs = pricing_inputs(term, settlement, index_rate)
    dirty = dirty_price_and_slope(inputs, yield_rate, compounding)[0]
    if not math.isfinite(dirty):
        raise ValueError(f"price overflows at yield {yield_rate}")
    return Quote(settlement, yield_rate, dirty - inputs.accrued, dirty, inputs.accrued)


def yield_from_price(
    term: TermSheet,
    settlement: date,
    clean_price: float,
    *,
    compounding: Compounding = Compounding.PERIODIC,
    index_rate: IndexRate | None = None,
    guess: float | None = None,
) -> YieldSolution:
    _check_compounding(compounding)
    if not math.isfinite(clean_price):
        raise ValueError(f"clean_price must be finite, got {clean_price}")
    inputs = pricing_inputs(term, settlement, index_rate)
    dirty = clean_price + inputs.accrued
    if dirty <= 0:
        raise ValueError(f"dirty price must be positive, got {dirty}")
    if any(amount < 0 for amount in inputs.amounts):
        raise ValueError("a bond with negative cash flows may not have a unique yield")
    if not any(a > 0 and t > 0 for a, t in zip(inputs.amounts, inputs.times)):
        raise ValueError("price does not depend on yield: no time is left to discount")

    if guess is None:
        guess = term.coupon_rate if term.coupon_type is CouponType.FIXED else 0.05
    root = solve_decreasing(
        lambda y: dirty_price_and_slope(inputs, y, compounding),
        dirty,
        guess,
        lower_limit=-inputs.frequency if compounding is Compounding.PERIODIC else -math.inf,
        tolerance=_PRICE_TOLERANCE * dirty,
    )
    quote = Quote(settlement, root.x, clean_price, dirty, inputs.accrued)
    return YieldSolution(quote, root.iterations, root.method)


def _check_compounding(compounding: Compounding) -> None:
    if not isinstance(compounding, Compounding):
        raise TypeError(f"compounding must be a Compounding, got {compounding!r}")
