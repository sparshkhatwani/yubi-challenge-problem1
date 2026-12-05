"""Benchmark suite. Prints a Markdown report built only from measurements.

    docker run --rm yubi-bondengine python benchmarks/run.py

All data is synthetic and generated from fixed seeds. QuantLib appears only as
an independent reference for accuracy and speed.
"""

import hashlib
import os
import platform
import random
import statistics
import sys
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numba  # noqa: E402
import numpy as np  # noqa: E402
import QuantLib as ql  # noqa: E402

from bondengine.batch import Portfolio  # noqa: E402
from bondengine.curve import bootstrap  # noqa: E402
from bondengine.demand import DemandForm, fit_demand  # noqa: E402
from bondengine.marketdata import load_market  # noqa: E402
from bondengine.pricing import (  # noqa: E402
    price_from_yield,
    pricing_inputs,
    yield_from_price,
)
from bondengine.termsheet import TermSheet  # noqa: E402

SETTLEMENT = date(2026, 12, 7)


def make_bonds(count: int, seed: int) -> list[TermSheet]:
    """Fixed semi-annual 30/360 bonds, which QuantLib can reproduce exactly."""
    rng = random.Random(seed)
    bonds = []
    for _ in range(count):
        issue = date(rng.randint(2018, 2026), rng.randint(1, 11), 15)
        maturity = date(rng.randint(2028, 2056), issue.month, 15)
        bonds.append(
            TermSheet(
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=round(rng.uniform(0.02, 0.12), 4),
            )
        )
    return bonds


def timed(function, repeats: int) -> np.ndarray:
    """Seconds for each of `repeats` calls."""
    samples = np.empty(repeats)
    for i in range(repeats):
        start = time.perf_counter()
        function()
        samples[i] = time.perf_counter() - start
    return samples


def percentiles(samples: np.ndarray, scale: float) -> str:
    return " | ".join(f"{v * scale:,.2f}" for v in np.percentile(samples, [50, 95, 99]))


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment() -> None:
    print("## Environment\n")
    print(f"- CPU: {cpu_model()}, {os.cpu_count()} logical processors")
    print(f"- OS: {platform.platform()}")
    print(
        f"- Python {platform.python_version()}, NumPy {np.__version__}, "
        f"Numba {numba.__version__}, QuantLib {ql.__version__} (reference only)"
    )


def cold_start() -> None:
    """Must run before anything else touches the compiled kernels."""
    portfolio = Portfolio.build(make_bonds(10, 1), SETTLEMENT)

    def all_kernels():
        portfolio.solve_yields(portfolio.price(0.07).clean)
        portfolio.risk(0.07)

    first = timed(all_kernels, 1)[0]
    second = timed(all_kernels, 1)[0]
    print("\n## Start-up cost\n")
    cache = "an on-disk cache may already exist" if first < 1 else "compiled during this call"
    print(f"- First call of the three kernels: {first:.3f} s ({cache})")
    print(f"- Second call: {second * 1000:.3f} ms")


def single_bond(bonds: list[TermSheet]) -> None:
    prices = [price_from_yield(b, SETTLEMENT, 0.07).clean for b in bonds]
    price_times = np.array(
        [timed(lambda b=b: price_from_yield(b, SETTLEMENT, 0.07), 1)[0] for b in bonds]
    )
    yield_times = np.array(
        [
            timed(lambda b=b, p=p: yield_from_price(b, SETTLEMENT, p), 1)[0]
            for b, p in zip(bonds, prices)
        ]
    )
    print(f"\n## One bond at a time ({len(bonds)} bonds, cash flows included)\n")
    print("| Operation | p50 ms | p95 ms | p99 ms |\n|---|---|---|---|")
    print(f"| Price from yield | {percentiles(price_times, 1000)} |")
    print(f"| Yield from price | {percentiles(yield_times, 1000)} |")

    market = load_market(ROOT / "data" / "sample_market.json")
    curve_times = timed(lambda: bootstrap(*market), 200)
    print(f"| Curve bootstrap, {len(market[1])} quotes | {percentiles(curve_times, 1000)} |")


def batch(bonds: list[TermSheet]) -> None:
    start = time.perf_counter()
    inputs = [pricing_inputs(b, SETTLEMENT) for b in bonds]
    preparation = time.perf_counter() - start
    start = time.perf_counter()
    base = Portfolio(inputs)
    packing = time.perf_counter() - start
    flows = sum(len(i.amounts) for i in inputs)

    print("\n## Preparation (pure Python, once per settlement date)\n")
    print(
        f"- {len(bonds):,} bonds, {flows:,} cash flows: {preparation:.2f} s "
        f"({len(bonds) / preparation:,.0f} bonds/s), plus {packing:.2f} s to pack"
    )

    print(f"\n## Batch repricing, {numba.get_num_threads()} threads\n")
    print("Portfolios above 10,000 repeat the same bonds.\n")
    print("| Bonds | Operation | p50 ms | p95 ms | p99 ms | bonds/s at p50 |")
    print("|---|---|---|---|---|---|")
    for size, repeats in ((1_000, 500), (10_000, 200), (100_000, 50)):
        portfolio = Portfolio((inputs * (size // len(inputs) + 1))[:size])
        yields = np.random.default_rng(size).uniform(0.01, 0.15, size)
        clean = portfolio.price(yields).clean
        for name, function in (
            ("price", lambda: portfolio.price(yields)),
            ("yield", lambda: portfolio.solve_yields(clean)),
            ("risk", lambda: portfolio.risk(yields)),
        ):
            samples = timed(function, repeats)
            rate = size / statistics.median(samples)
            print(f"| {size:,} | {name} | {percentiles(samples, 1000)} | {rate:,.0f} |")

    scaling(base)


def scaling(portfolio: Portfolio) -> None:
    clean = portfolio.price(0.07).clean
    available = numba.config.NUMBA_NUM_THREADS
    counts = sorted({n for n in (1, 2, 4, 8, 16, available) if n <= available})
    print(f"\n## Thread scaling, {len(portfolio):,} bonds, yield solving\n")
    print("| Threads | p50 ms | Speed-up |\n|---|---|---|")
    original = numba.get_num_threads()
    single = None
    for threads in counts:
        numba.set_num_threads(threads)
        median = statistics.median(timed(lambda: portfolio.solve_yields(clean), 100))
        single = single or median
        print(f"| {threads} | {median * 1000:.2f} | {single / median:.2f}x |")
    numba.set_num_threads(original)


def accuracy_and_determinism(bonds: list[TermSheet]) -> None:
    portfolio = Portfolio.build(bonds, SETTLEMENT)
    yields = np.random.default_rng(5).uniform(-0.02, 0.25, len(bonds))
    clean = portfolio.price(yields).clean
    solved = portfolio.solve_yields(clean)
    reprice = portfolio.price(solved.yields).clean

    def digest(threads: int) -> str:
        numba.set_num_threads(threads)
        prices = portfolio.price(yields).clean
        data = prices.tobytes() + portfolio.solve_yields(prices).yields.tobytes()
        return hashlib.sha256(data).hexdigest()

    original = numba.get_num_threads()
    digests = {digest(t) for t in (1, 2, original) for _ in range(20)}
    numba.set_num_threads(original)

    print(f"\n## Accuracy and determinism ({len(bonds):,} bonds)\n")
    print(f"- Solver failures: {int((solved.status != 0).sum())}")
    print(f"- Largest yield round-trip error: {np.abs(solved.yields - yields).max():.1e}")
    print(f"- Largest price round-trip error (face 100): {np.abs(reprice - clean).max():.1e}")
    print(f"- Distinct output hashes over 60 runs on 1, 2 and {original} threads: {len(digests)}")


def to_ql(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def quantlib_bond(term: TermSheet):
    schedule = ql.Schedule(
        to_ql(term.issue_date),
        to_ql(term.maturity_date),
        ql.Period(6, ql.Months),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    day_count = ql.Thirty360(ql.Thirty360.BondBasis)
    bond = ql.FixedRateBond(0, 100.0, schedule, [term.coupon_rate], day_count, ql.Unadjusted)
    return bond, day_count


def against_quantlib(bonds: list[TermSheet]) -> None:
    day = to_ql(SETTLEMENT)
    ql.Settings.instance().evaluationDate = day
    yields = np.random.default_rng(9).uniform(0.01, 0.15, len(bonds))
    # Yield-based prices use contractual dates in both libraries, and the
    # settlement date is not a coupon date for any of these bonds.
    theirs = [quantlib_bond(b) for b in bonds]

    def ql_price(bond, day_count, y):
        return ql.BondFunctions.cleanPrice(
            bond, float(y), day_count, ql.Compounded, ql.Semiannual, day
        )

    expected = np.array([ql_price(b, d, y) for (b, d), y in zip(theirs, yields)])
    portfolio = Portfolio.build(bonds, SETTLEMENT)
    ours = portfolio.price(yields).clean

    def ql_yields():
        for (bond, day_count), price in zip(theirs, expected):
            ql.BondFunctions.bondYield(
                bond,
                ql.BondPrice(float(price), ql.BondPrice.Clean),
                day_count,
                ql.Compounded,
                ql.Semiannual,
                day,
                1e-12,
                200,
                0.05,
            )

    quantlib = statistics.median(timed(ql_yields, 5))
    batch_time = statistics.median(timed(lambda: portfolio.solve_yields(expected), 50))
    end_to_end = statistics.median(
        timed(lambda: Portfolio.build(bonds, SETTLEMENT).solve_yields(expected), 3)
    )
    ql_end_to_end = statistics.median(
        timed(lambda: ([quantlib_bond(b) for b in bonds], ql_yields()), 3)
    )

    print(f"\n## Against QuantLib ({len(bonds):,} fixed semi-annual 30/360 bonds)\n")
    print(f"- Largest clean-price difference (face 100): {np.abs(ours - expected).max():.1e}")
    print("\n| Yield solving, all bonds | This engine | QuantLib from Python |")
    print("|---|---|---|")
    print(
        f"| Bonds already built | {batch_time * 1000:.1f} ms | {quantlib * 1000:.1f} ms |"
    )
    print(
        f"| Including building them | {end_to_end * 1000:.0f} ms | "
        f"{ql_end_to_end * 1000:.0f} ms |"
    )
    print(
        "\nNot a like-for-like language comparison: this engine solves in parallel; "
        "QuantLib is called one bond at a time through its Python wrapper."
    )


def calibration(trials: int = 1000) -> None:
    """How often the demand slope interval contains the true value."""
    levels = (0.80, 0.90, 0.95)
    covered = dict.fromkeys(levels, 0)
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        prices = rng.uniform(97, 103, 80)
        quantities = np.exp(6 - 20 * np.log(prices / 100) + rng.normal(0, 0.05, 80))
        for level in levels:
            low, high = fit_demand(
                prices,
                quantities,
                form=DemandForm.CONSTANT_ELASTICITY,
                confidence=level,
                resamples=1000,
                seed=seed,
            ).slope_interval
            covered[level] += low <= -20 <= high
    print(f"\n## Calibration of the demand interval ({trials:,} simulated datasets of 80)\n")
    print("| Stated confidence | Observed coverage |\n|---|---|")
    for level in levels:
        print(f"| {level:.0%} | {covered[level] / trials:.1%} |")


def main() -> None:
    started = time.perf_counter()
    print("# Benchmark results\n")
    environment()
    cold_start()
    bonds = make_bonds(10_000, 3)
    single_bond(bonds[:2_000])
    batch(bonds)
    accuracy_and_determinism(bonds[:5_000])
    against_quantlib(make_bonds(2_000, 17))
    calibration()
    print(f"\nTotal run time: {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
