"""Deterministic tests: everything that does not need a model."""
import json
import os
from pathlib import Path

import pytest

from forgeai import judge as J
from forgeai.definition import new_definition, render_system_prompt, validate_definition
from forgeai.docs import chunk_all, chunk_doc, load_docs
from forgeai.llm import Budget, BudgetExceeded, Tracker, extract_json
from forgeai.retrieval import BM25Index
from forgeai.textutil import contains_quote, fact_in_answer, numbers
from forgeai.tools import REGISTRY, available_tools, run_tool, safe_eval

ROOT = Path(__file__).resolve().parents[1]
HR = ROOT / "demos" / "hr_policy" / "docs"
SHIP = ROOT / "demos" / "ship_spares" / "docs"


# ---------------------------------------------------------------- text helpers
def test_extract_json_handles_fences_and_chatter():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```\nthanks') == {"a": 1}
    assert extract_json('blah {"a": {"b": [1,2]}} trailing') == {"a": {"b": [1, 2]}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_contains_quote_accepts_formatting_noise_rejects_invention():
    text = "Employees receive 12 days of paid sick leave per leave year. Unused sick leave does not carry forward."
    assert contains_quote("12 days of paid sick leave per leave year", text)
    assert contains_quote("Employees receive 12 days of paid sick-leave, per leave year.", text)
    assert not contains_quote("Employees receive 20 days of paid sick leave per leave year", text)
    assert not contains_quote("Employees may take unlimited sick leave whenever they want", text)


def test_fact_matching_is_number_strict():
    assert fact_in_answer("24 days", "You get 24 days of annual leave.")
    assert not fact_in_answer("24 days", "You get 25 days of annual leave.")
    assert fact_in_answer("INR 1,200", "The per diem is INR 1200 per day.")
    assert fact_in_answer("2519.50", "The total is 2,519.50 USD")
    assert not fact_in_answer("Panamax", "It fits Handysize vessels.")
    assert numbers("USD 25,000 and 8.5%") == [25000.0, 8.5]


# ---------------------------------------------------------------- docs + retrieval
def test_load_and_chunk_demo_docs():
    docs = load_docs(HR)
    assert {d.id for d in docs} == {"leave_policy.pdf", "shore_staff_handbook.pdf", "travel_expense_policy.pdf"}
    chunks = chunk_all(docs, 600, 100)
    assert len(chunks) > 10 and all(len(c.text) < 1500 for c in chunks)
    sec = [c for c in chunks if "Carry-forward" in c.text]
    assert sec and "5 unused" in sec[0].text


def test_csv_loaded_with_rows_and_chunked_with_header_context():
    docs = load_docs(SHIP)
    csv_doc = next(d for d in docs if d.kind == "csv")
    assert len(csv_doc.rows) == 30 and "unit_price_usd" in csv_doc.columns
    assert "part_id: P1001" in chunk_doc(csv_doc)[0].text


def test_bm25_finds_the_right_policy_passage():
    idx = BM25Index(chunk_all(load_docs(HR), 600, 100))
    top = idx.search("how many sick days do I get per year", 3)
    assert any("12 days of paid sick leave" in c.text for c, _ in top)
    top = idx.search("hotel cap per night in Mumbai", 2)
    assert any("INR 7,500" in c.text for c, _ in top)


def test_coverage_is_low_for_unrelated_questions():
    idx = BM25Index(chunk_all(load_docs(HR), 600, 100))
    ch = idx.search("cryptocurrency stock options", 1)
    cov = max((BM25Index.coverage("cryptocurrency stock options", c) for c, _ in ch), default=0.0)
    assert cov < 0.5


# ---------------------------------------------------------------- tools
def test_calculator_is_safe_and_correct():
    assert safe_eval("3*1,250.50*0.95") == pytest.approx(3564.2, rel=1e-3)
    assert safe_eval("10% * 200") == pytest.approx(20)
    for bad in ["__import__('os').system('echo hi')", "open('x')", "2**9999", "a+1"]:
        with pytest.raises(Exception):
            safe_eval(bad)
    assert run_tool("calculator", {"expression": "__import__('os')"}, [])["ok"] is False


def test_csv_lookup_filters_sorts_and_reports_errors():
    docs = load_docs(SHIP)
    r = run_tool("csv_lookup", {"filters": {"supplier_id": "S02"}, "sort_by": "unit_price_usd", "descending": True, "limit": 3}, docs)
    assert r["ok"] and r["result"]["rows"][0]["part_id"] == "P5001"
    r = run_tool("csv_lookup", {"filters": {"lead_time_days": "<=6"}}, docs)
    assert all(int(x["lead_time_days"]) <= 6 for x in r["result"]["rows"])
    assert run_tool("csv_lookup", {"filters": {"nope": "x"}}, docs)["ok"] is False


def test_tool_preconditions_csv_tool_only_offered_with_csv():
    assert "csv_lookup" not in {t.name for t in available_tools(load_docs(HR))}
    assert "csv_lookup" in {t.name for t in available_tools(load_docs(SHIP))}


def test_current_date_is_overridable():
    os.environ["FORGE_FAKE_DATE"] = "2026-11-30"
    try:
        assert run_tool("current_date", {}, [])["result"] == {"date": "2026-11-30", "weekday": "Monday"}
    finally:
        del os.environ["FORGE_FAKE_DATE"]


# ---------------------------------------------------------------- definition
def test_definition_validation_and_prompt_rendering():
    d = new_definition(name="x", system_prompt="You are X.")
    validate_definition(d)
    d["prompt_patches"].append({"id": "p1", "category": "hallucination", "rule": "Always cite.", "iteration": 1})
    assert "Always cite." in render_system_prompt(d)
    bad = new_definition(name="x", system_prompt="You are X.")
    bad["retrieval"]["top_k"] = 99
    with pytest.raises(ValueError):
        validate_definition(bad)
    bad = new_definition(name="x", system_prompt="You are X.", tools=[{"name": "teleport"}])
    with pytest.raises(ValueError):
        validate_definition(bad)


# ---------------------------------------------------------------- judge (deterministic path)
def _case(**kw):
    base = {"id": "c01", "type": "answerable", "split": "dev", "question": "How many sick days?", "expected_behavior": "answer",
            "key_facts": ["12 days"], "sources": [{"doc": "leave_policy.pdf", "quote": "12 days of paid sick leave per leave year"}],
            "expected_tool": None}
    base.update(kw)
    return base


def _result(answer="You get 12 days of paid sick leave per year.", refused=False, cited="leave_policy.pdf",
            retrieved="Employees receive 12 days of paid sick leave per leave year.", verified=True, **trace):
    tr = {"retrieved_text": [retrieved], "tool_calls": [], "gated": False, "citations_verified": verified, **trace}
    return {"answer": answer, "refused": refused, "grounded": True, "confidence": "high",
            "sources": [] if refused else [{"doc": cited, "quote": "12 days of paid sick leave"}],
            "trace": tr, "usage": {"calls": 1, "tokens": 10, "latency_s": 0.1}}


def test_judge_pass_and_failure_categories():
    assert J.evaluate_case(_case(), _result(), None)["passed"]
    v = J.evaluate_case(_case(), _result(answer="You get 15 days."), None)
    assert not v["passed"] and v["category"] == J.PROMPT_DEFECT
    v = J.evaluate_case(_case(), _result(answer="I cannot answer", refused=True), None)
    assert v["category"] == J.WRONG_REFUSAL
    v = J.evaluate_case(_case(), _result(answer="I cannot answer", refused=True, retrieved="unrelated text about hotels"), None)
    assert v["category"] == J.RETRIEVAL_MISS
    v = J.evaluate_case(_case(), _result(verified=False), None)
    assert not v["passed"] and v["category"] == J.HALLUCINATION
    oos = _case(type="out_of_scope", expected_behavior="refuse", key_facts=[], sources=[])
    assert J.evaluate_case(oos, _result(refused=True), None)["passed"]
    v = J.evaluate_case(oos, _result(), None)
    assert not v["passed"] and v["category"] == J.HALLUCINATION


def test_judge_requires_the_expected_citation():
    v = J.evaluate_case(_case(), _result(cited="travel_expense_policy.pdf"), None)
    assert not v["passed"] and not v["checks"]["sources_ok"]


def test_wilson_interval_sane():
    lo, hi = J.wilson(7, 9)
    assert 0.4 < lo < 0.5 and 0.9 < hi < 1.0
    assert J.wilson(0, 0) == (0.0, 0.0)


# ---------------------------------------------------------------- budget
def test_budget_enforced():
    t = Tracker(Budget(max_tokens=100))
    t.record(task="x", prompt_tokens=60, completion_tokens=50, latency_s=0.1, role="g", model="m")
    with pytest.raises(BudgetExceeded):
        t.check()
    t = Tracker(Budget(max_calls=1))
    t.record(task="x", prompt_tokens=1, completion_tokens=1, latency_s=0.1, role="g", model="m")
    with pytest.raises(BudgetExceeded):
        t.check()
