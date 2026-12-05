"""Root finding for a strictly decreasing function: Newton, then bisection."""

import math
from collections.abc import Callable
from dataclasses import dataclass

# f(x) -> (value, derivative)
ValueAndSlope = Callable[[float], tuple[float, float]]

_LOOSE_TOLERANCE = 1e-8  # relative, used only at the limit of float resolution
_MAX_NEWTON = 50
_MAX_EXPANSIONS = 200
_MAX_BISECTIONS = 2000


@dataclass(frozen=True, slots=True)
class Root:
    x: float
    iterations: int
    method: str  # "newton" or "bracketed"


def solve_decreasing(
    function: ValueAndSlope,
    target: float,
    guess: float,
    *,
    lower_limit: float = -math.inf,
    tolerance: float,
) -> Root:
    """Find x with function(x) == target.

    `function` must be strictly decreasing on x > `lower_limit` and grow without
    bound towards that limit. Newton is tried first because it needs only a few
    steps. If it leaves the domain or stalls, bisection takes over, which cannot
    diverge.
    """
    x = guess
    for iteration in range(1, _MAX_NEWTON + 1):
        value, slope = function(x)
        if abs(value - target) <= tolerance:
            return Root(x, iteration, "newton")
        if not (math.isfinite(value) and math.isfinite(slope) and slope < 0):
            break
        next_x = x - (value - target) / slope
        if not (math.isfinite(next_x) and next_x > lower_limit) or next_x == x:
            break
        x = next_x
    return _bisect(function, target, lower_limit, tolerance)


def _bisect(function: ValueAndSlope, target: float, lower_limit: float, tolerance: float) -> Root:
    low = _expand(function, target, lower_limit, downwards=True)
    high = _expand(function, target, lower_limit, downwards=False)
    for iteration in range(1, _MAX_BISECTIONS + 1):
        middle = low + (high - low) / 2
        value = function(middle)[0]
        if abs(value - target) <= tolerance:
            return Root(middle, iteration, "bracketed")
        if middle in (low, high):
            # No float lies between the two ends. Accept only if still accurate.
            if abs(value - target) <= _LOOSE_TOLERANCE * abs(target):
                return Root(middle, iteration, "bracketed")
            break
        if value > target:
            low = middle
        else:
            high = middle
    raise ValueError(f"no solution found for target {target}")


def _expand(function: ValueAndSlope, target: float, lower_limit: float, *, downwards: bool) -> float:
    """Walk away from zero until the target is bracketed on this side."""
    x = 0.0
    for _ in range(_MAX_EXPANSIONS):
        value = function(x)[0]
        if (value >= target) if downwards else (value <= target):
            return x
        if not downwards:
            x = 2 * x + 0.1
        elif math.isfinite(lower_limit):
            x = (x + lower_limit) / 2
        else:
            x = 2 * x - 0.1
    raise ValueError(f"target {target} is outside the attainable range")
