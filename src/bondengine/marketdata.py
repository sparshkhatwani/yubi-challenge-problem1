"""Load term sheets and market quotes from JSON, rejecting anything unexpected."""

import json
from collections.abc import Mapping
from dataclasses import fields
from datetime import date
from pathlib import Path

from bondengine.calendars import (
    TARGET,
    US_GOVERNMENT_BOND,
    WEEKENDS_ONLY,
    BusinessDayConvention,
)
from bondengine.curve import BondQuote, DepositQuote
from bondengine.daycount import DayCount
from bondengine.schedule import StubType
from bondengine.termsheet import CouponType, TermSheet

CALENDARS = {c.name: c for c in (WEEKENDS_ONLY, TARGET, US_GOVERNMENT_BOND)}

_ENUMS = {
    "coupon_type": CouponType,
    "day_count": DayCount,
    "business_day_convention": BusinessDayConvention,
    "stub": StubType,
}
_TERM_FIELDS = {f.name for f in fields(TermSheet)}


def term_sheet_from_dict(data: Mapping) -> TermSheet:
    """Build a term sheet from plain JSON values.

    Dates are YYYY-MM-DD, conventions use their display names (for example
    "ACT/360" or "modified following"), and amortization is [[date, amount]].
    """
    _check_keys(data, _TERM_FIELDS, {"issue_date", "maturity_date"}, "term sheet")
    values = dict(data)
    for name in ("issue_date", "maturity_date"):
        values[name] = _date(values[name], name)
    for name, enum in _ENUMS.items():
        if name in values:
            values[name] = enum(values[name])  # ValueError for an unknown name
    if values.get("first_coupon_date") is not None:
        values["first_coupon_date"] = _date(values["first_coupon_date"], "first_coupon_date")
    if "calendar" in values:
        if values["calendar"] not in CALENDARS:
            raise ValueError(f"calendar must be one of {sorted(CALENDARS)}")
        values["calendar"] = CALENDARS[values["calendar"]]
    if "amortization" in values:
        values["amortization"] = tuple(
            (_date(when, "amortization date"), amount) for when, amount in values["amortization"]
        )
    return TermSheet(**values)


def market_from_dict(data: Mapping) -> tuple[date, list[DepositQuote | BondQuote]]:
    _check_keys(data, {"note", "settlement", "deposits", "bonds"}, {"settlement"}, "market data")
    quotes: list[DepositQuote | BondQuote] = []
    for item in data.get("deposits", []):
        _check_keys(item, {"maturity", "rate", "day_count"}, {"maturity", "rate"}, "deposit")
        extra = {"day_count": DayCount(item["day_count"])} if "day_count" in item else {}
        maturity = _date(item["maturity"], "maturity")
        quotes.append(DepositQuote(maturity, _number(item["rate"], "rate"), **extra))
    for item in data.get("bonds", []):
        if "clean_price" not in item:
            raise ValueError("each bond quote needs a clean_price")
        term = {k: v for k, v in item.items() if k != "clean_price"}
        price = _number(item["clean_price"], "clean_price")
        quotes.append(BondQuote(term_sheet_from_dict(term), price))
    return _date(data["settlement"], "settlement"), quotes


def load_market(path: str | Path) -> tuple[date, list[DepositQuote | BondQuote]]:
    with open(path, encoding="utf-8-sig") as handle:
        return market_from_dict(json.load(handle))


def _check_keys(data: Mapping, allowed: set[str], required: set[str], what: str) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"{what} must be a JSON object")
    if unknown := set(data) - allowed:
        raise ValueError(f"unknown {what} fields: {sorted(unknown)}")
    if missing := required - set(data):
        raise ValueError(f"missing {what} fields: {sorted(missing)}")


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    return float(value)


def _date(value: object, name: str) -> date:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a YYYY-MM-DD string")
    return date.fromisoformat(value)
