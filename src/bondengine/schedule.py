"""Coupon schedule generation on unadjusted dates."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from datetime import date
from enum import Enum
from itertools import pairwise

from bondengine.dates import add_months, require_date

FREQUENCIES = (1, 2, 3, 4, 6, 12)


class StubType(Enum):
    """Where an irregular period goes, if the dates do not divide evenly.

    Front stubs roll backward from maturity; back stubs roll forward from issue.
    """

    SHORT_FRONT = "short front"
    LONG_FRONT = "long front"
    SHORT_BACK = "short back"
    LONG_BACK = "long back"


@dataclass(frozen=True, slots=True)
class Period:
    start: date
    end: date
    # Regular (quasi-coupon) periods covering start..end, used by ACT/ACT ICMA.
    # A regular period has exactly one, equal to itself.
    reference_periods: tuple[tuple[date, date], ...]

    @property
    def is_regular(self) -> bool:
        return self.reference_periods == ((self.start, self.end),)


def build_schedule(
    issue: date,
    maturity: date,
    frequency: int,
    *,
    stub: StubType = StubType.SHORT_FRONT,
    eom: bool = False,
    first_coupon: date | None = None,
) -> tuple[Period, ...]:
    """Contiguous coupon periods from `issue` to `maturity`.

    `eom` keeps coupon dates at month end when the anchor date (maturity for
    front stubs, issue for back stubs) is itself a month end.

    `first_coupon` fixes where the first period ends. With the default front
    stub, dates still roll backward from maturity and `first_coupon` must be one
    of them. With a back stub, dates roll forward from `first_coupon`, so both
    the first and the last period can be irregular.
    """
    require_date(issue, "issue")
    require_date(maturity, "maturity")
    if maturity <= issue:
        raise ValueError(f"maturity {maturity} must be after issue {issue}")
    if frequency not in FREQUENCIES:
        raise ValueError(f"frequency must be one of {FREQUENCIES}, got {frequency}")
    if not isinstance(stub, StubType):
        raise TypeError(f"stub must be a StubType, got {stub!r}")

    step = 12 // frequency
    if first_coupon is not None:
        grid, interior = _with_first_coupon(issue, maturity, step, stub, eom, first_coupon)
    elif stub in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        grid = _roll_back(maturity, issue, step, eom)
        interior = [d for d in grid if issue < d < maturity]
        if stub is StubType.LONG_FRONT and grid[0] != issue and interior:
            del interior[0]
    else:
        grid = _roll_forward(issue, maturity, step, eom)
        interior = [d for d in grid if issue < d < maturity]
        if stub is StubType.LONG_BACK and grid[-1] != maturity and interior:
            del interior[-1]

    # The grid is sorted, so the reference periods overlapping a coupon period are
    # a slice of it. Scanning them all would be quadratic in the number of coupons.
    quasi = tuple(pairwise(grid))
    return tuple(
        Period(start, end, quasi[bisect_right(grid, start) - 1 : bisect_left(grid, end)])
        for start, end in pairwise([issue, *interior, maturity])
    )


def _roll_back(anchor: date, until: date, step: int, eom: bool) -> list[date]:
    """Ascending dates ending at `anchor`; the first is on or before `until`."""
    grid = [anchor]
    count = 0
    while grid[-1] > until:
        count += 1
        grid.append(add_months(anchor, -count * step, eom=eom))
    return grid[::-1]


def _roll_forward(anchor: date, until: date, step: int, eom: bool) -> list[date]:
    """Ascending dates starting at `anchor`; the last is on or after `until`."""
    grid = [anchor]
    count = 0
    while grid[-1] < until:
        count += 1
        grid.append(add_months(anchor, count * step, eom=eom))
    return grid


def _with_first_coupon(
    issue: date,
    maturity: date,
    step: int,
    stub: StubType,
    eom: bool,
    first_coupon: date,
) -> tuple[list[date], list[date]]:
    """(regular date grid, coupon dates before maturity)."""
    require_date(first_coupon, "first_coupon")
    if not issue < first_coupon < maturity:
        raise ValueError(f"first coupon {first_coupon} must be between issue and maturity")
    if stub is StubType.LONG_FRONT:
        raise ValueError("a first coupon date already sets the front stub; do not use long front")

    if stub is StubType.SHORT_FRONT:  # the default: anchored at maturity
        grid = _roll_back(maturity, issue, step, eom)
        if first_coupon not in grid:
            nearby = sorted(grid, key=lambda d: abs((d - first_coupon).days))[:2]
            raise ValueError(
                f"first coupon {first_coupon} is not a coupon date counted back from maturity "
                f"(nearest: {', '.join(map(str, sorted(nearby)))}); "
                "use a back stub to roll forward from it instead"
            )
        return grid, [d for d in grid if first_coupon <= d < maturity]

    after = _roll_forward(first_coupon, maturity, step, eom)
    grid = _roll_back(first_coupon, issue, step, eom)[:-1] + after
    interior = [d for d in after if d < maturity]
    if stub is StubType.LONG_BACK and after[-1] != maturity:
        if len(interior) == 1:
            raise ValueError("no room for a long back stub after the first coupon")
        del interior[-1]
    return grid, interior
