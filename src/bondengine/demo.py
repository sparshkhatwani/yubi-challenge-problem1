"""End-to-end run on the synthetic sample data."""

import platform
import time
from datetime import date, timedelta

import numpy as np

from bondengine import __version__, service
from bondengine.batch import Portfolio
from bondengine.marketdata import market_from_dict, term_sheet_from_dict
from bondengine.termsheet import TermSheet

_BATCH_SIZE = 2_000


def run_demo() -> None:
    data = service.sample()
    settlement, _ = market_from_dict(data["market"])
    print(f"bondengine {__version__} on Python {platform.python_version()}")
    print(f"Synthetic sample data, settlement {settlement}")

    print("\n1. Discount curve bootstrapped from market quotes")
    for node in service.curve({"market": data["market"]})["nodes"]:
        print(
            f"   {node['date']}  zero {node['zero_rate']:8.4%}  discount {node['discount']:.6f}"
        )

    print("\n2. Bonds with different term-sheet conventions, priced at a 7.25% yield")
    print(f"   {'bond':<38}{'clean':>10}{'accrued':>9}{'mod dur':>9}{'DV01':>9}")
    for bond in data["bonds"]:
        request = {"term": bond["term"], "settlement": settlement.isoformat(), "yield": 0.0725}
        if "index_rate" in bond:
            request["index_rate"] = bond["index_rate"]
        result = service.price(request)
        print(
            f"   {bond['name']:<38}{result['clean']:>10.4f}{result['accrued']:>9.4f}"
            f"{result['risk']['modified_duration']:>9.4f}{result['risk']['dv01']:>9.5f}"
            f"{' *' if result['notes'] else ''}"
        )
    print("   * floating: risk holds the coupons fixed and overstates market-rate sensitivity")

    print("\n3. Yield, spread to curve and key-rate risk of the first bond at 98.00")
    term = data["bonds"][0]["term"]
    solved = service.price(
        {"term": term, "settlement": settlement.isoformat(), "clean_price": 98.0}
    )
    analysed = service.curve({"market": data["market"], "term": term, "clean_price": 98.0})
    print(
        f"   yield {solved['yield']:.4%} ({solved['solver']['method']}, "
        f"{solved['solver']['iterations']} iterations)"
    )
    print(f"   z-spread {analysed['bond']['z_spread'] * 1e4:.1f} bp")
    buckets = analysed["bond"]["key_rate_dv01"]
    print("   key-rate DV01: " + ", ".join(f"{k}y {v:.5f}" for k, v in buckets.items() if v))

    print(f"\n4. Batch: {_BATCH_SIZE} bonds")
    _batch_demo(settlement)

    print("\n5. Price elasticity of demand: sell 600 units of the first bond")
    answer = service.demand(
        {"term": term, "settlement": settlement.isoformat(), "quantity": 600}
    )
    model = answer["model"]
    low, high = model["elasticity_interval"]
    print(f"   {model['form']}, {model['method']}, {model['observations']} observations")
    print(f"   elasticity {model['elasticity']:.2f} (95% interval {low:.2f} to {high:.2f})")
    print(f"   price {answer['clean_price']:.4f}, yield {answer['yield']:.4%}")
    print(f"   demand rises {answer['quantity_percent_per_bp']:.3f}% per 1 bp of extra yield")


def _batch_demo(settlement: date) -> None:
    terms: list[TermSheet] = []
    for i in range(_BATCH_SIZE):
        terms.append(
            term_sheet_from_dict(
                {
                    "issue_date": (settlement - timedelta(days=i % 900)).isoformat(),
                    "maturity_date": (settlement + timedelta(days=90 + i * 5)).isoformat(),
                    "coupon_rate": 0.05 + (i % 40) / 1000,
                }
            )
        )
    start = time.perf_counter()
    portfolio = Portfolio.build(terms, settlement)
    prepared = time.perf_counter() - start

    yields = np.linspace(0.05, 0.10, _BATCH_SIZE)
    clean = portfolio.price(yields).clean
    solved = portfolio.solve_yields(clean)  # first call compiles the kernel
    start = time.perf_counter()
    solved = portfolio.solve_yields(clean)
    elapsed = time.perf_counter() - start
    print(f"   cash flows prepared in {prepared:.2f} s")
    print(f"   {_BATCH_SIZE} yields solved in {elapsed * 1000:.2f} ms on this machine")
    print(f"   largest round-trip error {np.max(np.abs(solved.yields - yields)):.1e}")
