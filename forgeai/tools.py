"""Tool registry: the 4 tools the factory may attach to a generated agent.

The factory must attach ONLY what a brief needs (see generator.select_tools).
Each tool has a precondition so it can't even be offered when it can't work
(e.g. csv_lookup needs a CSV in the document folder).
"""
from __future__ import annotations

import ast
import operator as op
import os
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable

import requests

from .docs import Doc


@dataclass
class ToolSpec:
    name: str
    description: str          # shown to the factory AND to the generated agent
    args: dict[str, str]      # arg name -> description (kept tiny for small models)
    fn: Callable[[dict, dict], Any]
    precondition: Callable[[list[Doc]], bool] = lambda docs: True
    precondition_text: str = "always available"


# ---------------------------------------------------------------- calculator
_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.Pow: op.pow, ast.Mod: op.mod, ast.FloorDiv: op.floordiv,
        ast.USub: op.neg, ast.UAdd: op.pos}
_FUNCS = {"round": round, "min": min, "max": max, "abs": abs, "sum": lambda *a: sum(a)}


def safe_eval(expr: str) -> float:
    """Evaluate an arithmetic expression without eval(): AST whitelist only."""
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError("unsupported expression")
    cleaned = str(expr).replace(",", "").replace("$", "").replace("%", "/100").replace("^", "**").replace("×", "*")
    return ev(ast.parse(cleaned.strip(), mode="eval"))


def _calculator(args: dict, ctx: dict) -> dict:
    expr = args.get("expression", "")
    val = safe_eval(expr)
    return {"expression": expr, "result": round(val, 6) if isinstance(val, float) else val}


# ---------------------------------------------------------------- current date
def _current_date(args: dict, ctx: dict) -> dict:
    d = date.fromisoformat(os.getenv("FORGE_FAKE_DATE")) if os.getenv("FORGE_FAKE_DATE") else date.today()
    return {"date": d.isoformat(), "weekday": d.strftime("%A")}


# ---------------------------------------------------------------- csv lookup
_CMP = re.compile(r"^\s*(<=|>=|<|>|=)\s*(-?[\d.,]+)\s*$")


def _csv_lookup(args: dict, ctx: dict) -> dict:
    csvs = [d for d in ctx["docs"] if d.kind == "csv"]
    if not csvs:
        raise ValueError("no CSV available")
    name = args.get("file")
    doc = next((d for d in csvs if d.id == name or d.id.endswith(str(name))), None) if name else csvs[0]
    if doc is None:
        raise ValueError(f"unknown file {name!r}; available: {[d.id for d in csvs]}")
    rows = doc.rows
    filters = args.get("filters") or {}
    if isinstance(filters, dict):
        for col, want in filters.items():
            real = next((c for c in doc.columns if c.lower() == str(col).lower()), None)
            if real is None:
                raise ValueError(f"unknown column {col!r}; columns: {doc.columns}")
            m = _CMP.match(str(want))
            if m:
                lim = float(m.group(2).replace(",", ""))
                cmp = {"<": op.lt, ">": op.gt, "<=": op.le, ">=": op.ge, "=": op.eq}[m.group(1)]
                def ok(r, real=real):
                    try:
                        return cmp(float(str(r[real]).replace(",", "")), lim)
                    except ValueError:
                        return False
                rows = [r for r in rows if ok(r)]
            else:
                rows = [r for r in rows if str(want).lower() in str(r[real]).lower()]
    text = args.get("text")
    if text:
        words = [w for w in re.findall(r"\w+", str(text).lower()) if len(w) > 1]
        rows = [r for r in rows if all(w in " ".join(map(str, r.values())).lower() for w in words)]
    sort_by = args.get("sort_by")
    if sort_by:
        real = next((c for c in doc.columns if c.lower() == str(sort_by).lower()), None)
        if real:
            def key(r):
                try:
                    return float(str(r[real]).replace(",", ""))
                except ValueError:
                    return float("inf")
            rows = sorted(rows, key=key, reverse=bool(args.get("descending")))
    limit = min(int(args.get("limit", 5) or 5), 10)
    return {"file": doc.id, "columns": doc.columns, "matched": len(rows), "rows": rows[:limit]}


# ---------------------------------------------------------------- weather
def _weather(args: dict, ctx: dict) -> dict:
    city = str(args.get("city", "")).strip()
    if not city:
        raise ValueError("city is required")
    g = requests.get("https://geocoding-api.open-meteo.com/v1/search",
                     params={"name": city, "count": 1}, timeout=8).json()
    if not g.get("results"):
        raise ValueError(f"city not found: {city}")
    loc = g["results"][0]
    w = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": loc["latitude"], "longitude": loc["longitude"],
        "current": "temperature_2m,wind_speed_10m,precipitation",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "forecast_days": 3, "timezone": "auto"}, timeout=8).json()
    return {"location": f"{loc['name']}, {loc.get('country', '')}", "current": w.get("current"),
            "daily": w.get("daily")}


REGISTRY: dict[str, ToolSpec] = {t.name: t for t in [
    ToolSpec("csv_lookup",
             "Exact lookup / filter / sort over a CSV file from the knowledge base (prices, stock, lead times...).",
             {"file": "CSV file name (optional if only one)", "filters": "object {column: value or '<100' / '>=5'}",
              "text": "free-text match across all columns", "sort_by": "column to sort by",
              "descending": "true/false", "limit": "max rows (<=10)"},
             _csv_lookup, lambda docs: any(d.kind == "csv" for d in docs), "requires a .csv file in the document folder"),
    ToolSpec("calculator",
             "Exact arithmetic (totals, percentages, discounts, unit conversions). Use instead of mental maths.",
             {"expression": "arithmetic expression, e.g. '3*1250.5*0.95'"}, _calculator),
    ToolSpec("current_date",
             "Today's date and weekday. For deadlines, 'how many days until', expiry or notice-period questions.",
             {}, _current_date),
    ToolSpec("weather_forecast",
             "Live weather (current + 3-day forecast) for a named city via the keyless Open-Meteo API.",
             {"city": "city name, e.g. 'Mumbai'"}, _weather),
]}


def available_tools(docs: list[Doc]) -> list[ToolSpec]:
    return [t for t in REGISTRY.values() if t.precondition(docs)]


def run_tool(name: str, args: dict, docs: list[Doc]) -> dict:
    """Run a tool; never raises - errors come back as data the agent can react to."""
    spec = REGISTRY.get(name)
    if spec is None:
        return {"ok": False, "error": f"unknown tool {name!r}"}
    try:
        return {"ok": True, "result": spec.fn(args if isinstance(args, dict) else {}, {"docs": docs})}
    except Exception as e:  # tool errors are observations, not crashes
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
