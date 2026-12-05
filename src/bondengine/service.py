"""Plain-data requests and responses, shared by the CLI and the HTTP API."""

import json
import math
from collections.abc import Mapping
from datetime import date, timedelta
from pathlib import Path

from bondengine.batch import Portfolio, Status
from bondengine.cashflows import cash_flows
from bondengine.curve import bootstrap
from bondengine.demand import fit_demand, load_observations, price_issue
from bondengine.marketdata import market_from_dict, term_sheet_from_dict
from bondengine.pricing import (
    Compounding,
    price_from_yield,
    pricing_inputs,
    yield_from_price,
)
from bondengine.risk import curve_risk, key_rate_dv01, price_from_curve, yield_risk, z_spread
from bondengine.termsheet import CouponType, TermSheet

DATA_DIR = Path(__file__).parents[2] / "data"

# Limits that keep one request from tying up the process.
MAX_TENOR_DAYS = 100 * 366
MAX_BATCH_BONDS = 5_000
MAX_OBSERVATIONS = 5_000


def price(request: Mapping) -> dict:
    """Price, yield, risk and remaining cash flows of one bond."""
    _check_keys(
        request, {"term", "settlement", "yield", "clean_price", "compounding", "index_rate"}
    )
    term = _term(request["term"])
    settlement = _date(request["settlement"])
    compounding = Compounding(request.get("compounding", "periodic"))
    index_rate = _flat_index(term, request.get("index_rate"))
    if ("yield" in request) == ("clean_price" in request):
        raise ValueError("give exactly one of 'yield' and 'clean_price'")

    solver = None
    if "yield" in request:
        quote = price_from_yield(
            term,
            settlement,
            _number(request["yield"], "yield"),
            compounding=compounding,
            index_rate=index_rate,
        )
    else:
        solution = yield_from_price(
            term,
            settlement,
            _number(request["clean_price"], "clean_price"),
            compounding=compounding,
            index_rate=index_rate,
        )
        quote = solution.quote
        solver = {"method": solution.method, "iterations": solution.iterations}

    inputs = pricing_inputs(term, settlement, index_rate)
    risk = yield_risk(inputs, quote.yield_rate, compounding)
    notes = []
    if term.coupon_type is CouponType.FLOATING:
        notes.append(
            "Duration, convexity and DV01 hold the projected coupons fixed, which "
            "overstates a floating bond's sensitivity to market rates."
        )
    return {
        "notes": notes,
        "clean": quote.clean,
        "dirty": quote.dirty,
        "accrued": quote.accrued,
        "yield": quote.yield_rate,
        "solver": solver,
        "risk": {
            "macaulay_duration": risk.macaulay_duration,
            "modified_duration": risk.modified_duration,
            "convexity": risk.convexity,
            "dv01": risk.dv01,
        },
        "cash_flows": [
            {
                "payment_date": f.payment_date.isoformat(),
                "accrual_start": f.accrual_start.isoformat(),
                "accrual_end": f.accrual_end.isoformat(),
                "rate": f.rate,
                "interest": f.interest,
                "principal": f.principal,
                "total": f.total,
            }
            for f in cash_flows(term, index_rate, settled=settlement)
            if f.payment_date > settlement
        ],
    }


def curve(request: Mapping) -> dict:
    """Bootstrap a curve and, optionally, analyse one bond against it."""
    _check_keys(request, {"market", "term", "clean_price"})
    market = request.get("market") or _read_json("sample_market.json")
    settlement, quotes = market_from_dict(market)
    if len(quotes) > 200:
        raise ValueError("at most 200 market quotes")
    for quote in quotes:
        end = getattr(quote, "maturity", None) or quote.term.maturity_date
        if (end - settlement).days > MAX_TENOR_DAYS:
            raise ValueError("quote maturity is too far in the future")
    built = bootstrap(settlement, quotes)

    nodes = []
    for t in built.times:
        day = settlement + timedelta(days=round(t * 365))
        nodes.append(
            {
                "date": day.isoformat(),
                "years": t,
                "zero_rate": built.zero_rate(day),
                "discount": built.discount(day),
            }
        )
    result = {"settlement": settlement.isoformat(), "nodes": nodes}

    if "term" in request:
        term = _term(request["term"])
        if term.coupon_type is CouponType.FLOATING:
            raise ValueError("curve analysis here covers fixed and zero-coupon bonds")
        dirty = price_from_curve(term, built)
        risk = curve_risk(term, built)
        bond = {
            "curve_dirty": dirty,
            "curve_clean": dirty - pricing_inputs(term, settlement).accrued,
            "effective_duration": risk.effective_duration,
            "effective_convexity": risk.effective_convexity,
            "dv01": risk.dv01,
            "key_rate_dv01": {str(k): v for k, v in key_rate_dv01(term, built).items()},
        }
        if "clean_price" in request:
            market_price = _number(request["clean_price"], "clean_price")
            bond["z_spread"] = z_spread(term, built, market_price)
        result["bond"] = bond
    return result


def demand(request: Mapping) -> dict:
    """Fit demand and find the price and yield that sell a given quantity."""
    _check_keys(request, {"observations", "use_instrument", "term", "settlement", "quantity"})
    data = request.get("observations")
    if data is None:
        data = load_observations(DATA_DIR / "sample_demand.csv")
    elif not isinstance(data, Mapping) or not {"price", "quantity"} <= set(data):
        raise ValueError("observations need 'price' and 'quantity' lists")
    if len(data["price"]) > MAX_OBSERVATIONS:
        raise ValueError(f"at most {MAX_OBSERVATIONS} observations")

    use_instrument = request.get("use_instrument", "instrument" in data)
    if use_instrument and "instrument" not in data:
        raise ValueError("use_instrument needs an 'instrument' list")
    model = fit_demand(
        data["price"],
        data["quantity"],
        instrument=data["instrument"] if use_instrument else None,
    )
    issue = price_issue(
        model,
        _term(request["term"]),
        _date(request["settlement"]),
        _number(request["quantity"], "quantity"),
    )
    return {
        "model": {
            "form": model.form.value,
            "method": model.method,
            "observations": model.observations,
            "r_squared": model.r_squared,
            "elasticity": issue.elasticity,
            "elasticity_interval": list(model.elasticity_interval(issue.clean_price)),
            "confidence": model.confidence,
        },
        "clean_price": issue.clean_price,
        "yield": issue.yield_rate,
        "quantity_percent_per_bp": issue.quantity_percent_per_bp,
        "warnings": list(issue.warnings),
    }


def batch(request: Mapping) -> dict:
    """Prices or yields for many bonds. A bad value affects only its own row."""
    _check_keys(request, {"bonds", "settlement", "yields", "clean_prices"})
    bonds = request["bonds"]
    if not isinstance(bonds, list) or not 0 < len(bonds) <= MAX_BATCH_BONDS:
        raise ValueError(f"'bonds' must list 1 to {MAX_BATCH_BONDS} term sheets")
    if ("yields" in request) == ("clean_prices" in request):
        raise ValueError("give exactly one of 'yields' and 'clean_prices'")
    portfolio = Portfolio.build([_term(b) for b in bonds], _date(request["settlement"]))

    if "yields" in request:
        result = portfolio.price(request["yields"])
        columns = {"clean": result.clean, "dirty": result.dirty}
    else:
        result = portfolio.solve_yields(request["clean_prices"])
        columns = {"yield": result.yields}
    return {
        **{name: [_finite_or_none(v) for v in values] for name, values in columns.items()},
        "status": [Status(s).name for s in result.status],
    }


def sample() -> dict:
    """The sample market data and term sheets shipped with the engine."""
    return {"market": _read_json("sample_market.json"), "bonds": _read_json("sample_bonds.json")}


def _read_json(name: str):
    with open(DATA_DIR / name, encoding="utf-8") as handle:
        return json.load(handle)


def _check_keys(request: Mapping, allowed: set[str]) -> None:
    if not isinstance(request, Mapping):
        raise ValueError("the request must be a JSON object")
    if unknown := set(request) - allowed:
        raise ValueError(f"unknown request fields: {sorted(unknown)}")


def _term(data: object) -> TermSheet:
    # Check the tenor before building anything, since cost grows with it.
    if isinstance(data, Mapping) and "issue_date" in data and "maturity_date" in data:
        tenor = _date(data["maturity_date"]) - _date(data["issue_date"])
        if tenor.days > MAX_TENOR_DAYS:
            raise ValueError("bond tenor is limited to 100 years")
    return term_sheet_from_dict(data)


def _date(value: object) -> date:
    if not isinstance(value, str):
        raise ValueError(f"dates are YYYY-MM-DD strings, got {value!r}")
    return date.fromisoformat(value)


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def _flat_index(term: TermSheet, rate: object):
    if term.coupon_type is not CouponType.FLOATING:
        if rate is not None:
            raise ValueError("index_rate applies to floating-rate bonds only")
        return None
    if rate is None:
        raise ValueError("a floating-rate bond needs index_rate")
    value = _number(rate, "index_rate")
    return lambda _fixing_date: value


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None
