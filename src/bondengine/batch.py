"""Vectorized pricing of many bonds at once.

Cash-flow generation (Python, once per settlement date) is separated from
discounting (compiled by Numba, run on every market update). All bonds' flows
are packed into flat arrays; bond `i` owns `offsets[i]:offsets[i + 1]`.

Results do not depend on the number of threads: each bond is computed by one
thread, adds its flows in a fixed order and writes only its own output slot.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import IntEnum

import numpy as np
from numba import njit, prange

from bondengine.cashflows import IndexRate
from bondengine.pricing import Compounding, PricingInputs, pricing_inputs
from bondengine.termsheet import TermSheet

_BASIS_POINT = 1e-4
_PRICE_TOLERANCE = 1e-12  # relative to the dirty price, as in the scalar solver
_LOOSE_TOLERANCE = 1e-8
_GUESS = 0.05

# Numba's fallback thread pool must not be entered by two threads at once.
_LOCK = threading.Lock()


class Status(IntEnum):
    OK = 0
    BAD_INPUT = 1  # non-finite, outside the domain, or no yield dependence
    NO_SOLUTION = 2  # no yield reproduces the price accurately


@dataclass(frozen=True)
class BatchPrices:
    dirty: np.ndarray
    clean: np.ndarray
    status: np.ndarray


@dataclass(frozen=True)
class BatchYields:
    yields: np.ndarray
    status: np.ndarray


@dataclass(frozen=True)
class BatchRisk:
    dirty: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray
    status: np.ndarray


# --- compiled kernels --------------------------------------------------------
# m is the coupons per year, or 0 for continuous compounding.


@njit(cache=True)
def _value(amounts, times, y, m):
    """(price, first derivative) of one bond."""
    price = 0.0
    slope = 0.0
    if m > 0:
        base = 1.0 + y / m
        if base <= 0.0:
            return np.inf, -np.inf
        rate = m * np.log1p(y / m)
    else:
        base = 1.0
        rate = y
    for k in range(amounts.size):
        if amounts[k] == 0.0:  # avoids 0 * inf
            continue
        value = amounts[k] * np.exp(-rate * times[k])
        price += value
        slope -= times[k] * value / base
    return price, slope


@njit(cache=True)
def _solve(amounts, times, target, m):
    """(yield, status): Newton first, then bisection."""
    tolerance = _PRICE_TOLERANCE * target
    y = _GUESS
    for _ in range(50):
        price, slope = _value(amounts, times, y, m)
        if abs(price - target) <= tolerance:
            return y, 0
        if not (np.isfinite(price) and np.isfinite(slope) and slope < 0.0):
            break
        step = y - (price - target) / slope
        if not np.isfinite(step) or (m > 0 and step <= -m) or step == y:
            break
        y = step

    low = 0.0
    for _ in range(200):
        if _value(amounts, times, low, m)[0] >= target:
            break
        low = (low - m) / 2 if m > 0 else 2 * low - 0.1
    else:
        return np.nan, 2
    high = 0.0
    for _ in range(200):
        if _value(amounts, times, high, m)[0] <= target:
            break
        high = 2 * high + 0.1
    else:
        return np.nan, 2

    for _ in range(2000):
        middle = low + (high - low) / 2
        price = _value(amounts, times, middle, m)[0]
        if abs(price - target) <= tolerance:
            return middle, 0
        if middle == low or middle == high:
            if abs(price - target) <= _LOOSE_TOLERANCE * target:
                return middle, 0
            break
        if price > target:
            low = middle
        else:
            high = middle
    return np.nan, 2


@njit(cache=True, parallel=True)
def _price_kernel(amounts, times, offsets, frequency, yields, dirty, status):
    for i in prange(yields.size):
        a, b, m, y = offsets[i], offsets[i + 1], frequency[i], yields[i]
        dirty[i] = np.nan
        status[i] = 1
        if np.isfinite(y) and (m == 0 or y > -m):
            price = _value(amounts[a:b], times[a:b], y, m)[0]
            if np.isfinite(price):
                dirty[i] = price
                status[i] = 0


@njit(cache=True, parallel=True)
def _yield_kernel(amounts, times, offsets, frequency, solvable, targets, yields, status):
    for i in prange(targets.size):
        a, b = offsets[i], offsets[i + 1]
        yields[i] = np.nan
        status[i] = 1
        if solvable[i] and np.isfinite(targets[i]) and targets[i] > 0.0:
            yields[i], status[i] = _solve(amounts[a:b], times[a:b], targets[i], frequency[i])


@njit(cache=True, parallel=True)
def _risk_kernel(amounts, times, offsets, frequency, yields, out, status):
    """out columns: dirty, Macaulay, modified, convexity, DV01."""
    for i in prange(yields.size):
        m, y = frequency[i], yields[i]
        out[i, :] = np.nan
        status[i] = 1
        if not (np.isfinite(y) and (m == 0 or y > -m)):
            continue
        base = 1.0 + y / m if m > 0 else 1.0
        rate = m * np.log1p(y / m) if m > 0 else y
        step = 1.0 / m if m > 0 else 0.0
        price = 0.0
        weighted = 0.0
        second = 0.0
        for k in range(offsets[i], offsets[i + 1]):
            if amounts[k] == 0.0:
                continue
            t = times[k]
            value = amounts[k] * np.exp(-rate * t)
            price += value
            weighted += t * value
            second += t * (t + step) * value / (base * base)
        if np.isfinite(price) and price > 0.0:
            out[i, 0] = price
            out[i, 1] = weighted / price
            out[i, 2] = weighted / base / price
            out[i, 3] = second / price
            out[i, 4] = weighted / base * _BASIS_POINT
            status[i] = 0


# --- public interface --------------------------------------------------------


def _frozen(values, dtype) -> np.ndarray:
    array = np.array(values, dtype=dtype)
    array.setflags(write=False)
    return array


class Portfolio:
    """Immutable packed cash flows for many bonds at their settlement dates."""

    def __init__(self, inputs: Sequence[PricingInputs]) -> None:
        if not inputs:
            raise ValueError("a portfolio needs at least one bond")
        counts = [len(i.amounts) for i in inputs]
        self._offsets = _frozen(np.concatenate(([0], np.cumsum(counts))), np.int64)
        self._amounts = _frozen([a for i in inputs for a in i.amounts], np.float64)
        self._times = _frozen([t for i in inputs for t in i.times], np.float64)
        self._frequency = _frozen([i.frequency for i in inputs], np.int64)
        self._solvable = _frozen(
            [
                all(a >= 0 for a in i.amounts)
                and any(a > 0 and t > 0 for a, t in zip(i.amounts, i.times))
                for i in inputs
            ],
            np.bool_,
        )
        self.accrued = _frozen([i.accrued for i in inputs], np.float64)

    @classmethod
    def build(
        cls,
        terms: Sequence[TermSheet],
        settlement: date,
        index_rate: IndexRate | None = None,
    ) -> "Portfolio":
        return cls([pricing_inputs(term, settlement, index_rate) for term in terms])

    def __len__(self) -> int:
        return self.accrued.size

    def price(self, yields, compounding: Compounding = Compounding.PERIODIC) -> BatchPrices:
        """Prices at one yield per bond (or a single yield for all)."""
        y = self._per_bond(yields)
        dirty = np.empty(len(self))
        status = np.empty(len(self), np.int8)
        with _LOCK:
            _price_kernel(*self._packed(compounding), y, dirty, status)
        return BatchPrices(dirty, dirty - self.accrued, status)

    def solve_yields(
        self, clean_prices, compounding: Compounding = Compounding.PERIODIC
    ) -> BatchYields:
        targets = self._per_bond(clean_prices) + self.accrued
        yields = np.empty(len(self))
        status = np.empty(len(self), np.int8)
        amounts, times, offsets, frequency = self._packed(compounding)
        with _LOCK:
            _yield_kernel(
                amounts, times, offsets, frequency, self._solvable, targets, yields, status
            )
        return BatchYields(yields, status)

    def risk(self, yields, compounding: Compounding = Compounding.PERIODIC) -> BatchRisk:
        y = self._per_bond(yields)
        out = np.empty((len(self), 5))
        status = np.empty(len(self), np.int8)
        with _LOCK:
            _risk_kernel(*self._packed(compounding), y, out, status)
        return BatchRisk(*(out[:, column].copy() for column in range(5)), status)

    def _packed(self, compounding: Compounding):
        if not isinstance(compounding, Compounding):
            raise TypeError(f"compounding must be a Compounding, got {compounding!r}")
        frequency = self._frequency
        if compounding is Compounding.CONTINUOUS:
            frequency = np.zeros_like(frequency)
            frequency.setflags(write=False)
        return self._amounts, self._times, self._offsets, frequency

    def _per_bond(self, values) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if array.shape not in ((), (len(self),)):
            raise ValueError(f"expected a scalar or {len(self)} values, got shape {array.shape}")
        # A private contiguous copy: the caller cannot change it mid-computation.
        return np.ascontiguousarray(np.broadcast_to(array, (len(self),))).copy()
