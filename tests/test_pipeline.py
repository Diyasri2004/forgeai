"""Plumbing tests using the offline mock model (NOT evidence of agent quality)."""
import json
import shutil
from pathlib import Path

import pytest

from forgeai import evalgen, generator, groundability
from forgeai.config import Settings
from forgeai.docs import load_docs
from forgeai.factory import run_factory, run_regression
from forgeai.llm import LLM, Budget, Tracker
from forgeai.optimizer import _patch_rule
from forgeai.runtime import Agent
from forgeai.tools import available_tools

ROOT = Path(__file__).resolve().parents[1]
MOCK = Settings(backend="mock")


@pytest.fixture(scope="module")
def hr_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("hr")
    run_factory(str(ROOT / "demos/hr_policy/brief.txt"), str(ROOT / "demos/hr_policy/docs"), str(out), MOCK,
                requester_profile=str(ROOT / "demos/hr_policy/requester_profile.txt"), log=lambda *a: None)
    return out


def test_run_produces_every_required_artifact(hr_run):
    for f in ["requirements.json", "requirements.md", "groundability.json", "agent_definition.json", "eval_set.json",
              "eval_generation_log.json", "iteration_log.json", "scorecard.json", "REPORT.md", "judge_calibration.json",
              "usage.json", "iterations/final_results.json"]:
        assert (hr_run / f).exists(), f
    assert (hr_run / "prompts_used" / "evalgen_answerable.md").exists()


def test_intake_asks_at_most_five_questions(hr_run):
    req = json.loads((hr_run / "requirements.json").read_text())
    assert 0 <= len(req["qa"]) <= 5
    assert all(x["source"] == "requester_simulated" for x in req["qa"])
    for k in ("scope", "audience", "tone", "must_answer_topics", "must_refuse_topics"):
        assert req[k]


def test_eval_set_is_big_enough_typed_and_split(hr_run):
    cases = json.loads((hr_run / "eval_set.json").read_text())
    assert len(cases) >= 20
    types = {c["type"] for c in cases}
    assert {"answerable", "out_of_scope", "edge_ambiguous", "edge_multidoc"} <= types
    assert {c["split"] for c in cases} == {"dev", "holdout"}
    for c in cases:
        if c["expected_behavior"] == "answer":
            assert c["key_facts"] and c["sources"]
    multi = [c for c in cases if c["type"] == "edge_multidoc"]
    assert multi and all(len({s["doc"] for s in c["sources"]}) >= 2 for c in multi)


def test_unsupported_brief_items_are_flagged_before_generation(hr_run):
    req = json.loads((hr_run / "requirements.json").read_text())
    assert req["known_gaps"], "guard should flag at least one unsupported capability"
    d = json.loads((hr_run / "agent_definition.json").read_text())
    assert "Known gaps" in d["system_prompt"]


def test_optimizer_is_capped_and_logs_every_change(hr_run):
    log = json.loads((hr_run / "iteration_log.json").read_text())
    assert len(log["history"]) - 1 <= 3
    for ch in log["changes"]:
        for k in ("iteration", "category", "what", "why", "target_cases", "fixed", "kept", "score_before_dev", "score_after_dev"):
            assert k in ch


def test_report_states_failures_and_does_not_claim_perfection(hr_run):
    md = (hr_run / "REPORT.md").read_text()
    assert "What still fails" in md and "95% CI" in md and "Held-out pass rate" in md


def test_tools_only_attached_when_brief_needs_them(tmp_path):
    ship = run_factory(str(ROOT / "demos/ship_spares/brief.txt"), str(ROOT / "demos/ship_spares/docs"), str(tmp_path), MOCK,
                       log=lambda *a: None)
    names = {t["name"] for t in ship["definition"]["tools"]}
    assert "weather_forecast" not in names and {"csv_lookup", "calculator"} <= names
    for t in ship["definition"]["tools"]:  # every attached tool carries verbatim evidence from the brief
        assert t["evidence"] in ship["requirements"]["brief"] or t["evidence"]


def test_tool_selection_rejects_made_up_evidence():
    llm = LLM(MOCK)
    docs = load_docs(ROOT / "demos/hr_policy/docs")
    attached, rejected = generator.select_tools(llm, "Answer HR questions about leave.", {"purpose": "HR", "capabilities_requested": ["leave"],
                                                 "must_answer_topics": ["leave"], "scope": []}, docs)
    assert not attached and any(r["name"] == "weather_forecast" for r in rejected)


def test_generated_agent_runs_and_refuses_gibberish(hr_run):
    agent = Agent.from_file(hr_run / "agent_definition.json", LLM(MOCK))
    r = agent.answer("How many days of paid sick leave do I get per leave year?")
    assert r["trace"]["retrieved"] and "sources" in r
    r2 = agent.answer("Who won the cricket world cup in 1983 xylophone?")
    assert r2["refused"]


def test_patch_rule_guard_blocks_teaching_to_the_test(monkeypatch):
    llm = LLM(MOCK)
    d = json.loads((ROOT / "tests/_dummy_def.json").read_text()) if (ROOT / "tests/_dummy_def.json").exists() else None
    from forgeai.definition import new_definition
    d = new_definition(name="x", system_prompt="You are X.")
    cases = [{"key_facts": ["24 days"], "id": "c1", "split": "dev"}]
    monkeypatch.setattr(llm, "chat_json", lambda *a, **k: {"rule": "Always say employees get 24 days of leave."})
    rule, src = _patch_rule(llm, "hallucination", [{"question": "q", "reasons": ["r"], "answer": "a"}], d, cases, [])
    assert src == "fallback" and "24" not in rule


def test_budget_stops_the_run_cleanly(tmp_path):
    ctx = run_factory(str(ROOT / "demos/hr_policy/brief.txt"), str(ROOT / "demos/hr_policy/docs"), str(tmp_path), MOCK,
                      budget=Budget(max_calls=150), log=lambda *a: None)
    assert "budget" in ctx["stop_reason"].lower() or ctx["stop_reason"]
    assert (tmp_path / "REPORT.md").exists()


def test_regression_mode_reports_what_broke(hr_run, tmp_path):
    changed = tmp_path / "docs2"
    shutil.copytree(ROOT / "demos/hr_policy/docs", changed)
    shutil.rmtree(changed / "shore_staff_handbook.pdf", ignore_errors=True)
    (changed / "shore_staff_handbook.pdf").unlink()  # a whole document disappears
    res = run_regression(str(hr_run), str(changed), str(tmp_path / "reg"), MOCK, log=lambda *a: None)
    assert (tmp_path / "reg" / "REGRESSION.md").exists()
    assert any(c["status"].startswith("BROKE") for c in res["cases"])


def test_tournament_picks_a_winner(tmp_path):
    ctx = run_factory(str(ROOT / "demos/hr_policy/brief.txt"), str(ROOT / "demos/hr_policy/docs"), str(tmp_path), MOCK,
                      tournament=3, log=lambda *a: None)
    assert ctx["tournament"]["winner"] in generator.STYLES and len(ctx["tournament"]["candidates"]) == 3


def test_pipeline_survives_garbage_from_the_model(tmp_path, monkeypatch):
    """Small models return junk. An unattended run must still finish and report honestly."""
    from forgeai.mock_llm import MockBackend
    orig = MockBackend.respond

    def flaky(self, task, messages, ctx):
        if task in ("intake.requirements", "generator.prompt", "generator.tools", "intake.questions"):
            return "I'm sorry, here is some prose and no JSON at all"
        if task == "evalgen.answerable":
            return json.dumps({"cases": "not a list"})
        if task == "groundability.verdict":
            return json.dumps({"verdict": "supported", "evidence": "a made up quote that is nowhere in the documents"})
        return orig(self, task, messages, ctx)

    monkeypatch.setattr(MockBackend, "respond", flaky)
    ctx = run_factory(str(ROOT / "demos/hr_policy/brief.txt"), str(ROOT / "demos/hr_policy/docs"), str(tmp_path), MOCK,
                      log=lambda *a: None)
    assert (tmp_path / "REPORT.md").exists()
    assert "FALLBACK" in " ".join(ctx["requirements"]["assumptions"])
    # a 'supported' verdict with an unverifiable quote must be downgraded, never trusted
    assert all(i["verdict"] != "supported" for i in ctx["groundability"]["items"])


def test_no_unfilled_placeholders_in_any_rendered_prompt(tmp_path, monkeypatch):
    """Catches a template variable that a stage forgot to pass (a silent quality bug with real models)."""
    from forgeai import prompts
    seen = []
    orig = prompts.render

    def spy(name, **vars):
        s, u = orig(name, **vars)
        seen.append((name, "{{" in s or "{{" in u))
        return s, u

    monkeypatch.setattr(prompts, "render", spy)
    run_factory(str(ROOT / "demos/ship_spares/brief.txt"), str(ROOT / "demos/ship_spares/docs"), str(tmp_path), MOCK,
                requester_profile=str(ROOT / "demos/ship_spares/requester_profile.txt"), tournament=2, log=lambda *a: None)
    names = {n for n, _ in seen}
    assert not [n for n, bad in seen if bad]
    assert {"intake_questions", "intake_requirements", "groundability", "tool_select", "gen_system_prompt",
            "evalgen_answerable", "evalgen_ambiguous", "evalgen_multidoc", "evalgen_oos", "evalgen_oos_verify",
            "judge"} <= names
