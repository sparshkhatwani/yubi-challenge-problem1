"""Bond term sheet: the contractual inputs, validated on construction."""

import math
from dataclasses import dataclass
from datetime import date
from enum import Enum
from numbers import Real

from bondengine.calendars import WEEKENDS_ONLY, BusinessDayConvention, Calendar
from bondengine.dates import require_date
from bondengine.daycount import DayCount
from bondengine.schedule import FREQUENCIES, Period, StubType, build_schedule

# Rates are decimals. Anything above 100% is almost certainly a percentage
# entered by mistake (5 instead of 0.05).
_MAX_ABS_RATE = 1.0
# Rounding allowance when principal amounts are compared with face value.
PRINCIPAL_TOLERANCE = 1e-9


class CouponType(Enum):
    FIXED = "fixed"
    ZERO = "zero"
    FLOATING = "floating"


@dataclass(frozen=True, slots=True, kw_only=True)
class TermSheet:
    issue_date: date
    maturity_date: date
    coupon_type: CouponType = CouponType.FIXED
    face: float = 100.0
    coupon_rate: float = 0.0  # fixed bonds only
    spread: float = 0.0  # floating bonds only, added to the index rate
    floor: float | None = None  # floating bonds only, on index + spread
    cap: float | None = None  # floating bonds only, on index + spread
    fixing_lag_days: int = 2  # business days before the period starts
    frequency: int = 2  # coupons per year; a zero-coupon bond pays none
    day_count: DayCount = DayCount.THIRTY_360_US
    calendar: Calendar = WEEKENDS_ONLY
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    adjust_accrual: bool = False  # accrue between adjusted instead of contractual dates
    eom: bool = False
    stub: StubType = StubType.SHORT_FRONT
    first_coupon_date: date | None = None  # contractual end of the first period
    # (coupon date, principal repaid) pairs; what remains is repaid at maturity.
    amortization: tuple[tuple[date, float], ...] = ()

    def __post_init__(self) -> None:
        self._check_types()
        self._check_dates()
        self._check_amounts()
        self._check_coupon_fields()
        object.__setattr__(self, "amortization", tuple(tuple(x) for x in self.amortization))
        self._check_first_coupon()
        self._check_amortization()

    def schedule(self) -> tuple[Period, ...]:
        """Coupon periods on contractual dates. Empty for a zero-coupon bond."""
        if self.coupon_type is CouponType.ZERO:
            return ()
        return build_schedule(
            self.issue_date,
            self.maturity_date,
            self.frequency,
            stub=self.stub,
            eom=self.eom,
            first_coupon=self.first_coupon_date,
        )

    def _check_types(self) -> None:
        for name, expected in (
            ("coupon_type", CouponType),
            ("day_count", DayCount),
            ("calendar", Calendar),
            ("business_day_convention", BusinessDayConvention),
            ("stub", StubType),
            ("eom", bool),
            ("adjust_accrual", bool),
        ):
            if not isinstance(getattr(self, name), expected):
                raise TypeError(f"{name} must be a {expected.__name__}")

    def _check_dates(self) -> None:
        require_date(self.issue_date, "issue_date")
        require_date(self.maturity_date, "maturity_date")
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")

    def _check_amounts(self) -> None:
        _require_finite(self.face, "face")
        if self.face <= 0:
            raise ValueError("face must be positive")
        for name in ("coupon_rate", "spread", "floor", "cap"):
            value = getattr(self, name)
            if value is None and name in ("floor", "cap"):
                continue
            _require_finite(value, name)
            if abs(value) > _MAX_ABS_RATE:
                raise ValueError(f"{name} is a decimal (0.05 = 5%), got {value}")
        if self.coupon_rate < 0:
            raise ValueError("coupon_rate cannot be negative")
        if not isinstance(self.fixing_lag_days, int) or self.fixing_lag_days < 0:
            raise ValueError("fixing_lag_days must be a non-negative integer")

    def _check_coupon_fields(self) -> None:
        """Reject fields that would be silently ignored for this coupon type."""
        if self.coupon_type is not CouponType.FIXED and self.coupon_rate != 0:
            raise ValueError("coupon_rate applies to fixed-coupon bonds only")
        if self.coupon_type is not CouponType.FLOATING and (
            self.spread != 0 or self.floor is not None or self.cap is not None
        ):
            raise ValueError("spread, floor and cap apply to floating-rate bonds only")
        if self.floor is not None and self.cap is not None and self.floor > self.cap:
            raise ValueError("floor cannot exceed cap")
        if self.frequency not in FREQUENCIES:
            raise ValueError(f"frequency must be one of {FREQUENCIES}")
        if self.adjust_accrual and self.day_count is DayCount.ACT_ACT_ICMA:
            raise ValueError("ACT/ACT ICMA accrues on contractual dates; adjust_accrual must be off")

    def _check_first_coupon(self) -> None:
        if self.first_coupon_date is None:
            return
        if self.coupon_type is CouponType.ZERO:
            raise ValueError("a zero-coupon bond has no first coupon date")
        self.schedule()  # fail now if the date does not fit

    def _check_amortization(self) -> None:
        if not self.amortization:
            return
        if self.coupon_type is CouponType.ZERO:
            raise ValueError("a zero-coupon bond cannot amortize")
        coupon_dates = {period.end for period in self.schedule()}
        previous = self.issue_date
        for when, amount in self.amortization:
            require_date(when, "amortization date")
            _require_finite(amount, "amortization amount")
            if when not in coupon_dates:
                raise ValueError(f"amortization date {when} is not a contractual coupon date")
            if when <= previous:
                raise ValueError("amortization dates must be strictly increasing")
            if amount <= 0:
                raise ValueError("amortization amounts must be positive")
            previous = when
        total = math.fsum(amount for _, amount in self.amortization)
        if total > self.face + PRINCIPAL_TOLERANCE * self.face:
            raise ValueError(f"amortization repays {total}, more than face {self.face}")


def _require_finite(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
