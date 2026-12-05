import random
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import numba
import numpy as np
import pytest

from bondengine.batch import Portfolio, Status
from bondengine.daycount import DayCount
from bondengine.pricing import (
    Compounding,
    PricingInputs,
    price_from_yield,
    pricing_inputs,
    yield_from_price,
)
from bondengine.risk import yield_risk
from bondengine.schedule import FREQUENCIES, StubType
from bondengine.termsheet import CouponType, TermSheet

SETTLEMENT = date(2026, 12, 7)


def random_bonds(count, seed=7):
    rng = random.Random(seed)
    terms = []
    for _ in range(count):
        issue = SETTLEMENT - timedelta(days=rng.randint(0, 3000))
        zero = rng.random() < 0.15
        terms.append(
            TermSheet(
                issue_date=issue,
                maturity_date=SETTLEMENT + timedelta(days=rng.randint(40, 11_000)),
                coupon_type=CouponType.ZERO if zero else CouponType.FIXED,
                coupon_rate=0.0 if zero else rng.uniform(0, 0.15),
                frequency=rng.choice(FREQUENCIES),
                day_count=rng.choice(list(DayCount)),
                stub=rng.choice(list(StubType)),
            )
        )
    return terms


TERMS = random_bonds(400)
PORTFOLIO = Portfolio.build(TERMS, SETTLEMENT)
YIELDS = np.random.default_rng(11).uniform(-0.02, 0.30, len(TERMS))


@pytest.mark.parametrize("compounding", list(Compounding))
def test_batch_prices_match_the_scalar_engine(compounding):
    result = PORTFOLIO.price(YIELDS, compounding)
    expected = [
        price_from_yield(term, SETTLEMENT, y, compounding=compounding)
        for term, y in zip(TERMS, YIELDS)
    ]
    assert not result.status.any()
    assert result.dirty == pytest.approx([q.dirty for q in expected], rel=1e-12)
    assert result.clean == pytest.approx([q.clean for q in expected], abs=1e-9)


@pytest.mark.parametrize("compounding", list(Compounding))
def test_batch_yields_match_the_scalar_engine(compounding):
    clean = PORTFOLIO.price(YIELDS, compounding).clean
    result = PORTFOLIO.solve_yields(clean, compounding)
    expected = [
        yield_from_price(term, SETTLEMENT, price, compounding=compounding).quote.yield_rate
        for term, price in zip(TERMS, clean)
    ]
    assert not result.status.any()
    assert result.yields == pytest.approx(expected, abs=1e-9)
    assert result.yields == pytest.approx(YIELDS, abs=1e-8)


@pytest.mark.parametrize("compounding", list(Compounding))
def test_batch_risk_matches_the_scalar_engine(compounding):
    result = PORTFOLIO.risk(YIELDS, compounding)
    expected = [
        yield_risk(pricing_inputs(term, SETTLEMENT), y, compounding)
        for term, y in zip(TERMS, YIELDS)
    ]
    for name in ("dirty", "macaulay_duration", "modified_duration", "convexity", "dv01"):
        assert getattr(result, name) == pytest.approx(
            [getattr(r, name) for r in expected], rel=1e-10
        ), name


def everything():
    clean = PORTFOLIO.price(YIELDS).clean
    risk = PORTFOLIO.risk(YIELDS)
    return np.concatenate(
        [clean, PORTFOLIO.solve_yields(clean).yields, risk.convexity, risk.dv01]
    ).tobytes()


def test_results_are_bit_identical_for_any_thread_count():
    original = numba.get_num_threads()
    try:
        outputs = set()
        for threads in {1, 2, numba.config.NUMBA_NUM_THREADS}:
            numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
            outputs.add(everything())
            outputs.add(everything())
    finally:
        numba.set_num_threads(original)
    assert len(outputs) == 1


def test_concurrent_callers_get_the_same_results():
    expected = everything()
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: everything(), range(32)))
    assert set(results) == {expected}


def test_a_bad_value_affects_only_its_own_bond():
    clean = PORTFOLIO.price(0.07).clean
    broken = clean.copy()
    broken[3], broken[5], broken[8] = np.nan, -500.0, np.inf
    result = PORTFOLIO.solve_yields(broken)

    bad = [3, 5, 8]
    assert list(np.flatnonzero(result.status)) == bad
    assert all(result.status[i] == Status.BAD_INPUT for i in bad)
    assert np.isnan(result.yields[bad]).all()
    assert np.delete(result.yields, bad) == pytest.approx(0.07, abs=1e-8)


def test_yields_outside_the_domain_are_flagged():
    yields = np.full(len(PORTFOLIO), 0.05)
    yields[0], yields[1] = np.nan, -100.0
    for result in (PORTFOLIO.price(yields), PORTFOLIO.risk(yields)):
        assert list(np.flatnonzero(result.status)) == [0, 1]
        assert np.isnan(result.dirty[:2]).all()


def test_extreme_prices_agree_with_the_scalar_solver():
    term = TermSheet(
        issue_date=SETTLEMENT, maturity_date=date(2056, 12, 7), coupon_rate=0.06
    )
    prices = [0.01, 1.0, 20.0, 300.0, 1_000.0, 100_000.0]
    result = Portfolio.build([term] * len(prices), SETTLEMENT).solve_yields(prices)
    expected = [yield_from_price(term, SETTLEMENT, p).quote.yield_rate for p in prices]
    assert not result.status.any()
    assert result.yields == pytest.approx(expected, rel=1e-8)


def test_bond_without_a_unique_yield_is_flagged():
    inputs = PricingInputs(SETTLEMENT, (-1.0, 101.0), (0.5, 1.0), 0.0, 2)
    assert Portfolio([inputs]).solve_yields(100.0).status[0] == Status.BAD_INPUT


def test_inputs_are_not_modified_and_outputs_are_independent():
    yields = YIELDS.copy()
    first = PORTFOLIO.price(yields)
    yields[:] = 0
    assert np.array_equal(first.dirty, PORTFOLIO.price(YIELDS).dirty)
    with pytest.raises(ValueError):
        PORTFOLIO.accrued[0] = 1.0


@pytest.mark.parametrize("values", [[0.05, 0.06], np.zeros((400, 1))])
def test_wrong_shape_is_rejected(values):
    with pytest.raises(ValueError):
        PORTFOLIO.price(values)


def test_empty_portfolio_is_rejected():
    with pytest.raises(ValueError):
        Portfolio([])
