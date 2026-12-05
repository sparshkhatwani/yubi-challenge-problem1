import json
import math
from datetime import date, timedelta
from pathlib import Path

import pytest
import QuantLib as ql
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendars import BusinessDayConvention
from bondengine.curve import BondQuote, DepositQuote, DiscountCurve, bootstrap
from bondengine.marketdata import load_market, market_from_dict, term_sheet_from_dict
from bondengine.pricing import pricing_inputs
from bondengine.risk import price_from_curve
from bondengine.termsheet import TermSheet

SAMPLE = Path(__file__).parents[1] / "data" / "sample_market.json"


def assert_reprices(curve, quotes):
    for quote in quotes:
        if isinstance(quote, DepositQuote):
            tau = (quote.maturity - curve.reference_date).days / 360
            assert curve.discount(quote.maturity) * (1 + quote.rate * tau) == pytest.approx(
                1, abs=1e-12
            )
        else:
            dirty = quote.clean_price + pricing_inputs(quote.term, curve.reference_date).accrued
            assert price_from_curve(quote.term, curve) == pytest.approx(dirty, abs=1e-9)


def test_sample_market_reprices_every_quote():
    settlement, quotes = load_market(SAMPLE)
    curve = bootstrap(settlement, quotes)
    assert len(curve.times) == len(quotes)
    assert_reprices(curve, quotes)


def test_quote_order_does_not_matter():
    settlement, quotes = load_market(SAMPLE)
    assert bootstrap(settlement, quotes) == bootstrap(settlement, quotes[::-1])


@given(
    st.dates(date(2005, 1, 1), date(2035, 1, 1)),
    st.lists(st.floats(-0.01, 0.20), min_size=6, max_size=6),
)
def test_curves_from_random_par_rates_reprice(settlement, rates):
    quotes = [DepositQuote(settlement + timedelta(days=d), r) for d, r in zip((91, 182), rates)]
    for years, rate in zip((1, 3, 7, 15), rates[2:]):
        term = TermSheet(
            issue_date=settlement,
            maturity_date=settlement + timedelta(days=365 * years + 4),
            coupon_rate=max(rate, 0.0),
        )
        quotes.append(BondQuote(term, 100.0))
    try:
        curve = bootstrap(settlement, quotes)
    except ValueError as error:
        # Steeply falling random rates can be mutually impossible.
        assert "inconsistent" in str(error)
        return
    assert_reprices(curve, quotes)


def to_ql(d):
    return ql.Date(d.day, d.month, d.year)


def test_bootstrap_matches_quantlib():
    settlement = date(2026, 3, 16)
    ql.Settings.instance().evaluationDate = to_ql(settlement)
    deposits = [(3, 0.064), (6, 0.0655)]
    bonds = [(2, 0.066, 99.8), (5, 0.070, 100.9), (10, 0.072, 101.4), (20, 0.073, 99.3)]

    quotes, helpers = [], []
    for months, rate in deposits:
        maturity = date(2026, 3 + months, 16)
        quotes.append(DepositQuote(maturity, rate))
        helpers.append(
            ql.DepositRateHelper(
                ql.QuoteHandle(ql.SimpleQuote(rate)),
                ql.Period(months, ql.Months),
                0,
                ql.NullCalendar(),
                ql.Unadjusted,
                False,
                ql.Actual360(),
            )
        )
    for years, coupon, price in bonds:
        issue, maturity = date(2025, 9, 15), date(2025 + years, 9, 15)
        term = TermSheet(
            issue_date=issue,
            maturity_date=maturity,
            coupon_rate=coupon,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        quotes.append(BondQuote(term, price))
        schedule = ql.Schedule(
            to_ql(issue),
            to_ql(maturity),
            ql.Period(6, ql.Months),
            ql.NullCalendar(),
            ql.Unadjusted,
            ql.Unadjusted,
            ql.DateGeneration.Backward,
            False,
        )
        helpers.append(
            ql.FixedRateBondHelper(
                ql.QuoteHandle(ql.SimpleQuote(price)),
                0,
                100.0,
                schedule,
                [coupon],
                ql.Thirty360(ql.Thirty360.BondBasis),
                ql.Unadjusted,
                100.0,
                to_ql(issue),
            )
        )

    ours = bootstrap(settlement, quotes)
    theirs = ql.PiecewiseLogLinearDiscount(to_ql(settlement), helpers, ql.Actual365Fixed())
    theirs.enableExtrapolation()
    for offset in range(1, 19 * 365, 97):
        day = settlement + timedelta(days=offset)
        assert ours.discount(day) == pytest.approx(theirs.discount(to_ql(day)), abs=1e-9)


def test_flat_forward_interpolation_and_extrapolation():
    curve = DiscountCurve(date(2026, 1, 1), (1.0, 2.0), (-0.05, -0.12))
    assert curve.log_discount_at(0.0) == 0.0
    assert curve.log_discount_at(0.5) == pytest.approx(-0.025)
    assert curve.log_discount_at(1.5) == pytest.approx(-0.085)
    assert curve.log_discount_at(3.0) == pytest.approx(-0.19)
    assert curve.discount(date(2026, 1, 1)) == 1.0
    with pytest.raises(ValueError):
        curve.discount(date(2025, 12, 31))


def test_shift_moves_every_zero_rate_by_the_same_amount():
    curve = bootstrap(*load_market(SAMPLE))
    for years in (1, 4, 9, 25):
        day = curve.reference_date + timedelta(days=365 * years)
        moved = curve.shifted(0.01).zero_rate(day) - curve.zero_rate(day)
        assert moved == pytest.approx(0.01, abs=1e-12)


def test_projected_index_needs_past_fixings():
    curve = bootstrap(*load_market(SAMPLE))
    past = curve.reference_date - timedelta(days=30)
    with pytest.raises(ValueError):
        curve.index_rate(6)(past)
    assert curve.index_rate(6, past_fixings={past: 0.061})(past) == 0.061


@pytest.mark.parametrize(
    "quotes",
    [
        [],
        [DepositQuote(date(2026, 1, 1), 0.05)],  # not after settlement
        [DepositQuote(date(2026, 6, 1), math.nan)],
        [DepositQuote(date(2026, 6, 1), -5.0)],
        [DepositQuote(date(2026, 6, 1), 0.05), DepositQuote(date(2026, 6, 1), 0.06)],
    ],
)
def test_bad_quotes_are_rejected(quotes):
    with pytest.raises(ValueError):
        bootstrap(date(2026, 1, 1), quotes)


def test_arbitrageable_quotes_are_rejected():
    term = TermSheet(
        issue_date=date(2026, 1, 15), maturity_date=date(2028, 1, 15), coupon_rate=0.9
    )
    quotes = [DepositQuote(date(2027, 7, 15), 0.0), BondQuote(term, 50.0)]
    with pytest.raises(ValueError, match="inconsistent"):
        bootstrap(date(2026, 1, 15), quotes)


def test_term_sheet_from_json_values():
    term = term_sheet_from_dict(
        json.loads(
            '{"issue_date": "2025-01-15", "maturity_date": "2027-01-15", "coupon_rate": 0.06,'
            ' "day_count": "ACT/360", "calendar": "TARGET", "stub": "long back",'
            ' "business_day_convention": "modified following",'
            ' "amortization": [["2026-01-15", 40]]}'
        )
    )
    assert term.calendar.name == "TARGET"
    assert term.amortization == ((date(2026, 1, 15), 40),)


@pytest.mark.parametrize(
    "change",
    [
        {"cupon_rate": 0.06},  # misspelt field
        {"day_count": "ACT/364"},
        {"calendar": "Mars"},
        {"issue_date": 20250115},
        {"issue_date": "15/01/2025"},
    ],
)
def test_bad_term_sheet_json_is_rejected(change):
    data = {"issue_date": "2025-01-15", "maturity_date": "2027-01-15"}
    with pytest.raises(ValueError):
        term_sheet_from_dict(data | change)


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"settlement": "2026-01-01", "swaps": []},
        {"settlement": "2026-01-01", "deposits": [{"rate": 0.05}]},
        {"settlement": "2026-01-01", "deposits": [{"maturity": "2027-01-01", "rate": "0.05"}]},
        {"settlement": "2026-01-01", "bonds": [{"issue_date": "2025-01-15"}]},
    ],
)
def test_bad_market_json_is_rejected(data):
    with pytest.raises(ValueError):
        market_from_dict(data)
