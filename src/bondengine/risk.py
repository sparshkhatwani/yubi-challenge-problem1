"""Curve-based valuation and interest-rate risk."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from bondengine.cashflows import IndexRate, cash_flows
from bondengine.curve import DiscountCurve
from bondengine.pricing import Compounding, PricingInputs, dirty_price_and_slope, pricing_inputs
from bondengine.solver import solve_decreasing
from bondengine.termsheet import TermSheet

BASIS_POINT = 1e-4

# How a floating bond's coupons depend on the curve.
Projection = Callable[[DiscountCurve], IndexRate]


@dataclass(frozen=True, slots=True)
class YieldRisk:
    dirty: float
    macaulay_duration: float  # years
    modified_duration: float
    convexity: float
    dv01: float  # price fall for a 1bp rise in yield, in face units


@dataclass(frozen=True, slots=True)
class CurveRisk:
    dirty: float
    effective_duration: float
    effective_convexity: float
    dv01: float


def yield_risk(
    inputs: PricingInputs, yield_rate: float, compounding: Compounding = Compounding.PERIODIC
) -> YieldRisk:
    """Analytic sensitivities to the bond's own yield."""
    dirty, slope = dirty_price_and_slope(inputs, yield_rate, compounding)
    if not (math.isfinite(dirty) and dirty > 0):
        raise ValueError(f"no meaningful risk at price {dirty}")

    m = inputs.frequency
    weighted_time: list[float] = []
    second: list[float] = []
    for amount, t in zip(inputs.amounts, inputs.times):
        if compounding is Compounding.CONTINUOUS:
            value = amount * math.exp(-yield_rate * t)
            second.append(t * t * value)
        else:
            base = 1 + yield_rate / m
            value = amount * base ** (-m * t)
            second.append(t * (t + 1 / m) * value / base**2)
        weighted_time.append(t * value)

    return YieldRisk(
        dirty=dirty,
        macaulay_duration=math.fsum(weighted_time) / dirty,
        modified_duration=-slope / dirty,
        convexity=math.fsum(second) / dirty,
        dv01=-slope * BASIS_POINT,
    )


def _curve_flows(
    term: TermSheet, curve: DiscountCurve, projection: Projection | None
) -> list[tuple[float, float]]:
    """(time, discounted amount) for every flow still owed to the buyer."""
    settlement = curve.reference_date
    if settlement < term.issue_date:
        raise ValueError(f"curve date {settlement} is before issue {term.issue_date}")
    index_rate = projection(curve) if projection else None
    result = []
    for flow in cash_flows(term, index_rate, settled=settlement):
        if flow.payment_date > settlement:
            t = curve.time(flow.payment_date)
            result.append((t, flow.total * math.exp(curve.log_discount_at(t))))
    if not result:
        raise ValueError(f"nothing is left to pay after {settlement}")
    return result


def price_from_curve(
    term: TermSheet,
    curve: DiscountCurve,
    *,
    spread: float = 0.0,
    projection: Projection | None = None,
) -> float:
    """Dirty price at the curve date, discounting at the curve plus `spread`."""
    flows = _curve_flows(term, curve, projection)
    return math.fsum(value * math.exp(-spread * t) for t, value in flows)


def z_spread(
    term: TermSheet,
    curve: DiscountCurve,
    clean_price: float,
    *,
    projection: Projection | None = None,
) -> float:
    """Constant continuously compounded spread that reproduces the market price."""
    if not math.isfinite(clean_price):
        raise ValueError("clean_price must be finite")
    accrued = pricing_inputs(
        term, curve.reference_date, projection(curve) if projection else None
    ).accrued
    dirty = clean_price + accrued
    flows = _curve_flows(term, curve, projection)
    if dirty <= 0 or any(value < 0 for _, value in flows):
        raise ValueError("z-spread needs a positive price and non-negative cash flows")

    def value_and_slope(spread: float) -> tuple[float, float]:
        try:
            present = [(t, value * math.exp(-spread * t)) for t, value in flows]
            return math.fsum(v for _, v in present), -math.fsum(t * v for t, v in present)
        except OverflowError:
            return math.inf, -math.inf

    return solve_decreasing(value_and_slope, dirty, 0.0, tolerance=1e-12 * dirty).x


def curve_risk(
    term: TermSheet,
    curve: DiscountCurve,
    *,
    spread: float = 0.0,
    projection: Projection | None = None,
    bump: float = BASIS_POINT,
) -> CurveRisk:
    """Reprice under parallel shifts of the curve.

    A floating bond's coupons are projected again on each shifted curve.
    """
    if bump <= 0:
        raise ValueError("bump must be positive")
    base, up, down = (
        price_from_curve(term, c, spread=spread, projection=projection)
        for c in (curve, curve.shifted(bump), curve.shifted(-bump))
    )
    return CurveRisk(
        dirty=base,
        effective_duration=(down - up) / (2 * bump * base),
        effective_convexity=(up + down - 2 * base) / (bump**2 * base),
        dv01=(down - up) / 2 * (BASIS_POINT / bump),
    )


def key_rate_dv01(
    term: TermSheet,
    curve: DiscountCurve,
    key_tenors: Sequence[float] = (0.5, 1, 2, 3, 5, 7, 10, 20, 30),
    *,
    spread: float = 0.0,
) -> dict[float, float]:
    """DV01 split by maturity bucket, for bonds with fixed cash flows.

    The zero-rate bump for each key tenor is 1bp at that tenor and falls
    linearly to zero at its neighbours. The weights add to one at every
    maturity, so the buckets add up to the parallel DV01.
    """
    keys = list(key_tenors)
    if not keys or any(b <= a for a, b in zip(keys, keys[1:])) or keys[0] <= 0:
        raise ValueError("key_tenors must be positive and strictly increasing")
    flows = _curve_flows(term, curve, None)
    result = dict.fromkeys(keys, 0.0)
    for t, value in flows:
        present = value * math.exp(-spread * t)
        # Central difference of present * exp(-weight * shift * t).
        for key, weight in _weights(keys, t):
            result[key] += present * math.sinh(weight * BASIS_POINT * t)
    return result


def _weights(keys: list[float], t: float) -> list[tuple[float, float]]:
    if t <= keys[0]:
        return [(keys[0], 1.0)]
    if t >= keys[-1]:
        return [(keys[-1], 1.0)]
    upper = next(i for i, key in enumerate(keys) if key >= t)
    low, high = keys[upper - 1], keys[upper]
    share = (t - low) / (high - low)
    return [(low, 1 - share), (high, share)]
