"""Discount curve and bootstrapping from market quotes.

Time is ACT/365F from the reference date. Discount factors are interpolated
log-linearly, which means a flat forward rate between nodes. Beyond the last
node the final forward rate continues.
"""

import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

from bondengine.calendars import WEEKENDS_ONLY, Calendar
from bondengine.cashflows import IndexRate, cash_flows
from bondengine.dates import add_months, require_date
from bondengine.daycount import DayCount, year_fraction
from bondengine.pricing import pricing_inputs
from bondengine.solver import solve_decreasing
from bondengine.termsheet import TermSheet

# Largest acceptable repricing error, relative to the quoted value.
_REPRICE_TOLERANCE = 1e-13


@dataclass(frozen=True, slots=True)
class DepositQuote:
    """Simple-interest deposit from the settlement date to `maturity`."""

    maturity: date
    rate: float
    day_count: DayCount = DayCount.ACT_360


@dataclass(frozen=True, slots=True)
class BondQuote:
    term: TermSheet
    clean_price: float


@dataclass(frozen=True, slots=True)
class DiscountCurve:
    reference_date: date
    times: tuple[float, ...]  # node times, strictly increasing, all positive
    log_discounts: tuple[float, ...]  # natural log of the discount factor at each node

    def __post_init__(self) -> None:
        require_date(self.reference_date, "reference_date")
        if not self.times or len(self.times) != len(self.log_discounts):
            raise ValueError("a curve needs matching, non-empty times and discounts")
        previous = 0.0
        for t, log_df in zip(self.times, self.log_discounts):
            if not (math.isfinite(t) and math.isfinite(log_df) and t > previous):
                raise ValueError("node times must be positive, finite and strictly increasing")
            previous = t

    def time(self, d: date) -> float:
        require_date(d, "d")
        if d < self.reference_date:
            raise ValueError(f"{d} is before the curve date {self.reference_date}")
        return (d - self.reference_date).days / 365

    def log_discount_at(self, t: float) -> float:
        index = min(bisect_left(self.times, t), len(self.times) - 1)
        t1, y1 = self.times[index], self.log_discounts[index]
        t0, y0 = (self.times[index - 1], self.log_discounts[index - 1]) if index else (0.0, 0.0)
        return y0 + (y1 - y0) * (t - t0) / (t1 - t0)

    def discount(self, d: date) -> float:
        return math.exp(self.log_discount_at(self.time(d)))

    def zero_rate(self, d: date) -> float:
        """Continuously compounded zero rate to `d`."""
        t = self.time(d)
        if t == 0:
            return -self.log_discounts[0] / self.times[0]
        return -self.log_discount_at(t) / t

    def forward_rate(self, start: date, end: date, day_count: DayCount = DayCount.ACT_360) -> float:
        """Simple forward rate between two dates."""
        if end <= start:
            raise ValueError("end must be after start")
        tau = year_fraction(start, end, day_count)
        return (self.discount(start) / self.discount(end) - 1) / tau

    def shifted(self, bump: float) -> "DiscountCurve":
        """A copy with every continuously compounded zero rate moved by `bump`."""
        return DiscountCurve(
            self.reference_date,
            self.times,
            tuple(y - bump * t for t, y in zip(self.times, self.log_discounts)),
        )

    def index_rate(
        self,
        tenor_months: int,
        *,
        spot_lag_days: int = 2,
        calendar: Calendar = WEEKENDS_ONLY,
        day_count: DayCount = DayCount.ACT_360,
        past_fixings: Mapping[date, float] | None = None,
    ) -> IndexRate:
        """Projected index for a floating-rate bond.

        A fixing on or after the curve date is the forward rate for the tenor.
        An earlier one must be supplied in `past_fixings`: it has already been
        published and cannot be projected.
        """
        history = dict(past_fixings or {})

        def rate(fixing_date: date) -> float:
            if fixing_date in history:
                return history[fixing_date]
            start = calendar.add_business_days(fixing_date, spot_lag_days)
            if fixing_date < self.reference_date:
                raise ValueError(f"no past fixing supplied for {fixing_date}")
            return self.forward_rate(start, add_months(start, tenor_months), day_count)

        return rate


def bootstrap(settlement: date, quotes: Sequence[DepositQuote | BondQuote]) -> DiscountCurve:
    """Curve that reprices every quote, one node per quote at its last payment.

    Quotes are solved in maturity order. Each one fixes the flat forward rate
    between the previous node and its own last payment.
    """
    require_date(settlement, "settlement")
    if not quotes:
        raise ValueError("no market quotes")
    instruments = sorted((_instrument(settlement, q) for q in quotes), key=lambda i: i[0][-1][0])

    times: list[float] = []
    log_discounts: list[float] = []
    previous_t, previous_log, previous_forward = 0.0, 0.0, 0.05
    for flows, value in instruments:
        node_t = (flows[-1][0] - settlement).days / 365
        if node_t <= previous_t:
            raise ValueError(f"two quotes end on {flows[-1][0]}")

        # The curve solved so far, which values flows up to the previous node.
        solved = DiscountCurve(settlement, tuple(times), tuple(log_discounts)) if times else None
        known: list[float] = []
        unknown: list[tuple[float, float]] = []  # (amount, years past previous node)
        for when, amount in flows:
            if amount < 0:
                raise ValueError("cannot bootstrap from negative cash flows")
            t = (when - settlement).days / 365
            if t <= previous_t:  # only possible once a node exists
                known.append(amount * math.exp(solved.log_discount_at(t)))
            else:
                unknown.append((amount, t - previous_t))
        remainder = value - math.fsum(known)
        if remainder <= 0:
            raise ValueError(
                f"quote ending {flows[-1][0]} is inconsistent with shorter quotes: "
                "its earlier flows are already worth more than its price"
            )

        def value_and_slope(forward: float, flows_=unknown, base=previous_log):
            try:
                present = [(a * math.exp(base - forward * dt), dt) for a, dt in flows_]
                return math.fsum(v for v, _ in present), -math.fsum(v * dt for v, dt in present)
            except OverflowError:
                return math.inf, -math.inf

        forward = solve_decreasing(
            value_and_slope, remainder, previous_forward, tolerance=_REPRICE_TOLERANCE * value
        ).x
        previous_log -= forward * (node_t - previous_t)
        previous_t, previous_forward = node_t, forward
        times.append(node_t)
        log_discounts.append(previous_log)

    return DiscountCurve(settlement, tuple(times), tuple(log_discounts))


def _instrument(
    settlement: date, quote: DepositQuote | BondQuote
) -> tuple[list[tuple[date, float]], float]:
    """(dated cash flows, value paid at settlement) for one quote."""
    if isinstance(quote, DepositQuote):
        require_date(quote.maturity, "maturity")
        if quote.maturity <= settlement or not math.isfinite(quote.rate):
            raise ValueError(f"invalid deposit quote: {quote}")
        growth = 1 + quote.rate * year_fraction(settlement, quote.maturity, quote.day_count)
        if growth <= 0:
            raise ValueError(f"deposit rate {quote.rate} implies a non-positive repayment")
        return [(quote.maturity, growth)], 1.0

    if not isinstance(quote, BondQuote):
        raise TypeError(f"unknown quote type: {type(quote).__name__}")
    if not math.isfinite(quote.clean_price):
        raise ValueError("clean_price must be finite")
    accrued = pricing_inputs(quote.term, settlement).accrued
    flows = [
        (f.payment_date, f.total)
        for f in cash_flows(quote.term, settled=settlement)
        if f.payment_date > settlement
    ]
    return flows, quote.clean_price + accrued
