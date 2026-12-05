import math
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bondengine.demand import DemandForm, fit_demand, load_observations, price_issue
from bondengine.pricing import price_from_yield
from bondengine.termsheet import TermSheet

SAMPLE = Path(__file__).parents[1] / "data" / "sample_demand.csv"
TRUE_ELASTICITY = -25.0  # used by scripts/make_sample_demand.py


def simulate(seed, n=80, elasticity=-20.0, noise=0.05):
    rng = np.random.default_rng(seed)
    prices = rng.uniform(97, 103, n)
    quantities = np.exp(6 + elasticity * np.log(prices / 100) + rng.normal(0, noise, n))
    return prices, quantities


def simulate_endogenous(seed, n=400, elasticity=-20.0):
    """Unobserved demand raises both price and quantity; cost moves price only."""
    rng = np.random.default_rng(seed)
    cost, shock = rng.normal(0, 1, n), rng.normal(0, 1, n)
    prices = 100 + 0.8 * cost + 0.5 * shock
    quantities = np.exp(6 + elasticity * np.log(prices / 100) + 0.12 * shock)
    return prices, quantities, cost


@pytest.mark.parametrize("form, slope", [(DemandForm.CONSTANT_ELASTICITY, -18.0),
                                         (DemandForm.SEMI_LOG, -0.18)])
def test_recovers_a_known_curve_and_picks_its_form(form, slope):
    prices = np.linspace(60, 140, 50)
    quantities = np.exp(5 + slope * (form.transform(prices) - form.transform(100.0)))
    model = fit_demand(prices, quantities)

    assert model.form is form
    assert model.slope == pytest.approx(slope, rel=1e-9)
    assert model.r_squared == pytest.approx(1.0)
    expected = slope if form is DemandForm.CONSTANT_ELASTICITY else slope * 90
    assert model.elasticity(90) == pytest.approx(expected, rel=1e-9)


def test_interval_covers_the_true_value_at_about_the_stated_rate():
    trials = 300
    covered = 0
    for seed in range(trials):
        prices, quantities = simulate(seed)
        low, high = fit_demand(
            prices, quantities, form=DemandForm.CONSTANT_ELASTICITY, resamples=500, seed=seed
        ).slope_interval
        covered += low <= -20.0 <= high
    # Nominal 95%. The percentile bootstrap runs slightly below that.
    assert 0.90 <= covered / trials <= 0.98


def test_instrument_removes_the_bias_that_least_squares_has():
    prices, quantities, cost = simulate_endogenous(5)
    form = DemandForm.CONSTANT_ELASTICITY
    naive = fit_demand(prices, quantities, form=form)
    instrumented = fit_demand(prices, quantities, instrument=cost, form=form)

    assert naive.slope_interval[0] > -20.0  # confidently wrong
    assert instrumented.slope == pytest.approx(-20.0, abs=1.5)
    assert instrumented.slope_interval[0] <= -20.0 <= instrumented.slope_interval[1]
    assert instrumented.method == "2sls" and not instrumented.weak_instrument


def test_unrelated_instrument_is_flagged_as_weak():
    prices, quantities = simulate(1)
    noise = np.random.default_rng(99).normal(0, 1, prices.size)
    assert fit_demand(prices, quantities, instrument=noise).weak_instrument


def test_demand_with_no_price_effect_is_not_called_downward():
    prices, quantities = simulate(3, elasticity=0.0, noise=0.3)
    assert not fit_demand(prices, quantities).significantly_downward


def test_upward_sloping_demand_cannot_be_inverted():
    prices, quantities = simulate(3, elasticity=15.0)
    model = fit_demand(prices, quantities)
    with pytest.raises(ValueError):
        model.price_for_quantity(400)


@pytest.mark.parametrize("form", list(DemandForm))
def test_quantity_and_price_are_inverses_and_demand_falls(form):
    model = fit_demand(*simulate(2), form=form)
    for price in (95.0, 100.0, 104.0):
        assert model.price_for_quantity(model.quantity(price)) == pytest.approx(price)
        assert model.quantity(price + 0.5) < model.quantity(price)
        low, high = model.elasticity_interval(price)
        assert low <= model.elasticity(price) <= high
    assert model.is_extrapolation(120) and not model.is_extrapolation(100)


def test_same_data_and_seed_give_identical_models():
    data = simulate(4)
    assert fit_demand(*data) == fit_demand(*data)


def test_issue_pricing_links_demand_to_the_bond():
    model = fit_demand(*simulate(6), form=DemandForm.CONSTANT_ELASTICITY)
    term = TermSheet(
        issue_date=date(2026, 12, 7), maturity_date=date(2031, 12, 7), coupon_rate=0.07
    )
    settlement = date(2026, 12, 7)
    result = price_issue(model, term, settlement, 500.0)

    assert model.quantity(result.clean_price) == pytest.approx(500.0)
    assert price_from_yield(term, settlement, result.yield_rate).clean == pytest.approx(
        result.clean_price
    )
    # Check the chain rule numerically: raise the yield slightly and re-read demand.
    one_bp = 1e-4
    up, down = (
        model.quantity(price_from_yield(term, settlement, result.yield_rate + s).clean)
        for s in (one_bp / 2, -one_bp / 2)
    )
    percent = (up - down) / model.quantity(result.clean_price) * 100
    assert result.quantity_percent_per_bp == pytest.approx(percent, rel=1e-4)
    assert result.quantity_percent_per_bp > 0  # higher yield, more buyers


def test_extreme_quantity_is_an_error_not_a_crash():
    model = fit_demand(*simulate(2, elasticity=-0.001, noise=0.0001))
    with pytest.raises(ValueError):
        model.price_for_quantity(1e9)


def test_unreliable_answers_carry_warnings():
    model = fit_demand(*simulate(6), form=DemandForm.CONSTANT_ELASTICITY)
    term = TermSheet(
        issue_date=date(2026, 12, 7), maturity_date=date(2031, 12, 7), coupon_rate=0.07
    )
    inside = price_issue(model, term, date(2026, 12, 7), model.quantity(100.0))
    outside = price_issue(model, term, date(2026, 12, 7), model.quantity(110.0))
    assert inside.warnings == ()
    assert "outside the observed range" in outside.warnings[0]


def test_sample_file():
    data = load_observations(SAMPLE)
    form = DemandForm.CONSTANT_ELASTICITY
    model = fit_demand(
        data["price"], data["quantity"], instrument=data["instrument"], form=form
    )
    low, high = model.slope_interval
    assert low <= TRUE_ELASTICITY <= high


@pytest.mark.parametrize(
    "prices, quantities",
    [
        ([100, 101], [5, 4]),  # too few
        ([100] * 10, range(1, 11)),  # one price
        (range(95, 105), [1] * 9),  # lengths differ
        (range(95, 105), [0] + [1] * 9),
        ([-1] + list(range(95, 104)), range(1, 11)),
        ([math.nan] + list(range(95, 104)), range(1, 11)),
    ],
)
def test_unusable_data_is_rejected(prices, quantities):
    with pytest.raises(ValueError):
        fit_demand(list(prices), list(quantities))


@pytest.mark.parametrize(
    "text", ["price,qty\n1,2\n", "price,quantity\n1,abc\n", "price,quantity\n1\n"]
)
def test_bad_csv_is_rejected(tmp_path, text):
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_observations(path)
