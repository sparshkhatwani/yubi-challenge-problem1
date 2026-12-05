"""Price elasticity of demand, estimated from observed (price, quantity) data.

Model: ln(quantity) = intercept + slope * x, where x is ln(price) for constant
elasticity, or price for the semi-log form.

Ordinary least squares measures the demand curve only if prices were set
independently of demand. When strong demand also pushes the price up, it is
biased. Passing an `instrument` (something that moves the price but affects
demand only through it) switches to two-stage least squares.
"""

import csv
import math
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path

import numpy as np

from bondengine.pricing import pricing_inputs, yield_from_price
from bondengine.risk import yield_risk
from bondengine.termsheet import TermSheet

_MIN_OBSERVATIONS = 8
# Usual rule of thumb: below this first-stage F statistic an instrument is weak.
_WEAK_INSTRUMENT_F = 10.0
_CHUNK = 200


class DemandForm(Enum):
    CONSTANT_ELASTICITY = "constant elasticity"
    SEMI_LOG = "semi-log"

    def transform(self, price):
        return np.log(price) if self is DemandForm.CONSTANT_ELASTICITY else np.asarray(price)


@dataclass(frozen=True)
class DemandModel:
    form: DemandForm
    intercept: float
    slope: float
    slope_interval: tuple[float, float]  # bootstrap percentile interval
    confidence: float
    r_squared: float  # of ln(quantity); can be negative under two-stage least squares
    observations: int
    price_range: tuple[float, float]
    method: str  # "ols" or "2sls"
    first_stage_f: float | None  # instrument strength, 2SLS only

    @property
    def weak_instrument(self) -> bool:
        return self.first_stage_f is not None and self.first_stage_f < _WEAK_INSTRUMENT_F

    @property
    def significantly_downward(self) -> bool:
        """True if the whole interval says demand falls as price rises."""
        return self.slope_interval[1] < 0

    def quantity(self, price: float) -> float:
        """Median quantity demanded at `price`."""
        _require_price(price)
        return _exp(self.intercept + self.slope * float(self.form.transform(price)))

    def elasticity(self, price: float) -> float:
        """d ln(quantity) / d ln(price)."""
        return self.slope * self._scale(price)

    def elasticity_interval(self, price: float) -> tuple[float, float]:
        scale = self._scale(price)
        return self.slope_interval[0] * scale, self.slope_interval[1] * scale

    def price_for_quantity(self, quantity: float) -> float:
        """Price at which median demand equals `quantity`."""
        if not (math.isfinite(quantity) and quantity > 0):
            raise ValueError(f"quantity must be positive, got {quantity}")
        if self.slope >= 0:
            raise ValueError("estimated demand does not fall with price, so it cannot be inverted")
        x = (math.log(quantity) - self.intercept) / self.slope
        price = _exp(x) if self.form is DemandForm.CONSTANT_ELASTICITY else x
        _require_price(price)
        return price

    def is_extrapolation(self, price: float) -> bool:
        low, high = self.price_range
        return not low <= price <= high

    def _scale(self, price: float) -> float:
        _require_price(price)
        return 1.0 if self.form is DemandForm.CONSTANT_ELASTICITY else price


def fit_demand(
    prices,
    quantities,
    *,
    instrument=None,
    form: DemandForm | None = None,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> DemandModel:
    """Fit a demand curve. With no `form`, the one with smaller errors is chosen."""
    p, q = _series(prices, "prices"), _series(quantities, "quantities")
    if p.size != q.size:
        raise ValueError("prices and quantities differ in length")
    if p.size < _MIN_OBSERVATIONS:
        raise ValueError(f"need at least {_MIN_OBSERVATIONS} observations, got {p.size}")
    if (p <= 0).any() or (q <= 0).any():
        raise ValueError("prices and quantities must be positive")
    if np.unique(p).size < 3:
        raise ValueError("need at least three different prices")
    if not 0 < confidence < 1 or resamples < 100:
        raise ValueError("need 0 < confidence < 1 and at least 100 resamples")

    z = None
    if instrument is not None:
        z = _series(instrument, "instrument")
        if z.size != p.size:
            raise ValueError("instrument differs in length from prices")
        if np.ptp(z) == 0:
            raise ValueError("instrument is constant")

    y = np.log(q)
    candidates = [form] if form else list(DemandForm)
    fits = []
    for candidate in candidates:
        x = candidate.transform(p)
        slope, intercept = _estimate(x, y, z)
        if not math.isfinite(slope):
            raise ValueError("instrument is unrelated to price")
        # With an instrument, forms are compared on the price it predicts (the
        # second-stage regression). Errors on the observed price would favour the
        # fit that absorbs the demand shocks, which is the bias being removed.
        selector = x if z is None else _first_stage_fit(x, z)
        score = float(np.sum((y - intercept - slope * selector) ** 2))
        fits.append((score, candidate, x, float(slope), float(intercept)))
    _, chosen, x, slope, intercept = min(fits, key=lambda f: f[0])

    residual = float(np.sum((y - intercept - slope * x) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    return DemandModel(
        form=chosen,
        intercept=intercept,
        slope=slope,
        slope_interval=_bootstrap(x, y, z, confidence, resamples, seed),
        confidence=confidence,
        r_squared=1 - residual / total if total > 0 else 1.0,
        observations=p.size,
        price_range=(float(p.min()), float(p.max())),
        method="ols" if z is None else "2sls",
        first_stage_f=None if z is None else _first_stage_f(x, z),
    )


def _estimate(x: np.ndarray, y: np.ndarray, z: np.ndarray | None):
    """(slope, intercept) along the last axis, so it works on many resamples."""
    w = x if z is None else z
    w_centred = w - w.mean(axis=-1, keepdims=True)
    denominator = np.sum(w_centred * x, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.sum(w_centred * y, axis=-1) / denominator
    return slope, y.mean(axis=-1) - slope * x.mean(axis=-1)


def _bootstrap(x, y, z, confidence, resamples, seed) -> tuple[float, float]:
    """Percentile interval for the slope from resampled (price, quantity) pairs."""
    rng = np.random.default_rng(seed)
    slopes = []
    for done in range(0, resamples, _CHUNK):
        index = rng.integers(0, x.size, (min(_CHUNK, resamples - done), x.size))
        slopes.append(_estimate(x[index], y[index], None if z is None else z[index])[0])
    values = np.concatenate(slopes)
    values = values[np.isfinite(values)]  # a resample can have a single distinct price
    tail = (1 - confidence) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)


def _first_stage_fit(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The part of `x` explained by the instrument."""
    slope, intercept = _estimate(z, x, None)
    return intercept + slope * z


def _first_stage_f(x: np.ndarray, z: np.ndarray) -> float:
    r_squared = float(np.corrcoef(z, x)[0, 1] ** 2)
    if r_squared >= 1:
        return math.inf
    return r_squared / (1 - r_squared) * (x.size - 2)


@dataclass(frozen=True)
class IssuePricing:
    clean_price: float
    yield_rate: float
    elasticity: float
    # Percent change in quantity for a 1 basis point rise in yield. Quoted per
    # basis point because the linear approximation is poor over larger moves.
    quantity_percent_per_bp: float
    warnings: tuple[str, ...]  # reasons not to rely on this answer


def price_issue(
    model: DemandModel, term: TermSheet, settlement: date, quantity: float
) -> IssuePricing:
    """Price and yield at which median demand for the bond equals `quantity`."""
    price = model.price_for_quantity(quantity)
    solution = yield_from_price(term, settlement, price)
    elasticity = model.elasticity(price)
    # Chain rule: d ln Q / dy = (d ln Q / d ln P) * (d ln P / dy), and the
    # second factor is minus the modified duration of the dirty price.
    risk = yield_risk(pricing_inputs(term, settlement), solution.quote.yield_rate)
    clean_duration = risk.modified_duration * risk.dirty / price
    return IssuePricing(
        clean_price=price,
        yield_rate=solution.quote.yield_rate,
        elasticity=elasticity,
        quantity_percent_per_bp=-elasticity * clean_duration * 0.01,
        warnings=_warnings(model, price),
    )


def _warnings(model: DemandModel, price: float) -> tuple[str, ...]:
    found = []
    if model.is_extrapolation(price):
        low, high = model.price_range
        found.append(f"price {price:.4f} is outside the observed range {low:.4f} to {high:.4f}")
    if not model.significantly_downward:
        found.append("the data does not clearly show demand falling as price rises")
    if model.weak_instrument:
        found.append("the instrument is weak, so the estimate is unreliable")
    return tuple(found)


def load_observations(path: str | Path) -> dict[str, np.ndarray]:
    """CSV with `price` and `quantity` columns and, optionally, `instrument`."""
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        names = set(reader.fieldnames or ())
        if not {"price", "quantity"} <= names:
            raise ValueError(f"{path}: need 'price' and 'quantity' columns")
        rows = list(reader)
    columns = ["price", "quantity"] + (["instrument"] if "instrument" in names else [])
    try:
        return {c: np.array([float(row[c]) for row in rows]) for c in columns}
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: every value must be a number ({error})") from None


def _series(values, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a list of finite numbers")
    return array


def _exp(value: float) -> float:
    try:
        return math.exp(value)
    except OverflowError:
        raise ValueError("the value is far outside anything the data supports") from None


def _require_price(price: float) -> None:
    if not (math.isfinite(price) and price > 0):
        raise ValueError(f"price must be positive, got {price}")
