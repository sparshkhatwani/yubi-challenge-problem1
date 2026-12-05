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
) -> tuple[Period, ...]:
    """Contiguous coupon periods from `issue` to `maturity`.

    `eom` keeps coupon dates at month end when the anchor date (maturity for
    front stubs, issue for back stubs) is itself a month end.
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
    if stub in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        grid = [maturity]
        count = 0
        while grid[-1] > issue:
            count += 1
            grid.append(add_months(maturity, -count * step, eom=eom))
        grid.reverse()
        interior = [d for d in grid if issue < d < maturity]
        if stub is StubType.LONG_FRONT and grid[0] != issue and interior:
            del interior[0]
    else:
        grid = [issue]
        count = 0
        while grid[-1] < maturity:
            count += 1
            grid.append(add_months(issue, count * step, eom=eom))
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
