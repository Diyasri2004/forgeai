"""The factory: brief + document folder in -> tested agent + honest report out.

    python -m forgeai build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --out runs/hr_policy
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from . import evalgen, generator, groundability, intake, prompts
from .config import Settings
from .definition import save_definition, validate_definition
from .docs import load_docs
from .judge import calibrate_judge, run_eval, scorecard
from .llm import LLM, Budget, BudgetExceeded, Tracker
from .optimizer import evaluate_definition, optimize
from .report import render_report
from .tools import available_tools


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def human_checkpoint(req: dict, req_path: Path, log) -> dict:
    """Stretch: requester approves/edits the requirements before generation proceeds."""
    if not sys.stdin.isatty():
        log("  [checkpoint] --review requested but stdin is not a terminal; continuing without approval")
        return req
    print("\n" + intake.requirements_markdown(req))
    while True:
        ans = input("Approve these requirements? [y = approve / e = I edited requirements.json / q = abort] ").strip().lower()
        if ans in ("y", "yes", ""):
            return req
        if ans == "q":
            raise SystemExit("aborted by requester")
        if ans == "e":
            print(f"Edit {req_path} in your editor, save, then press Enter.")
            input()
            try:
                edited = json.loads(req_path.read_text(encoding="utf-8"))
                for k in ("purpose", "capabilities_requested", "must_answer_topics", "must_refuse_topics", "agent_name"):
                    assert k in edited
                return edited
            except Exception as e:
                print(f"Could not read the edited file ({e}); try again.")


def run_factory(brief_path: str, docs_dir: str, out_dir: str, settings: Settings | None = None, *,
                answers_file: str | None = None, requester_profile: str | None = None, interactive: bool | None = None, review: bool = False,
                n_cases: int = 30, max_iter: int = 3, target: float = 0.9, budget: Budget | None = None,
                tournament: int = 0, seed: int = 7, log=print) -> dict:
    settings = settings or Settings.from_env()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    brief = Path(brief_path).read_text(encoding="utf-8").strip()
    tracker = Tracker(budget or Budget())
    llm, judge = LLM(settings, tracker, "generator"), LLM(settings, tracker, "judge")

    # self-contained run folder: docs + brief + the exact prompts that were used
    kb = out / "knowledge_base"
    if kb.exists():
        shutil.rmtree(kb)
    shutil.copytree(docs_dir, kb)
    (out / "brief.txt").write_text(brief, encoding="utf-8")
    pdir = out / "prompts_used"
    pdir.mkdir(exist_ok=True)
    for n in prompts.all_prompt_names():
        (pdir / f"{n}.md").write_text(prompts.raw(n), encoding="utf-8")
    docs = load_docs(kb)
    log(f"[0] loaded {len(docs)} document(s): {', '.join(d.id for d in docs)}")
    if settings.judge_is_same_model and settings.backend != "mock":
        log("  WARNING: judge model == generator model; set FORGE_JUDGE_MODEL to another model to reduce self-preference bias")

    # ---- 1. intake
    log("[1] intake interview")
    questions = intake.ask_questions(llm, brief, docs)
    simulated = None
    if requester_profile and not answers_file:
        simulated = intake.simulate_answers(llm, questions, Path(requester_profile).read_text(encoding="utf-8"))
    qa = intake.collect_answers(questions, answers_file, interactive, simulated)
    req = intake.build_requirements(llm, brief, docs, qa)
    log(f"  {len(questions)} question(s) asked; {len(req['capabilities_requested'])} capabilities requested")

    # ---- 2. groundability guard
    log("[2] groundability guard")
    tools_offered = available_tools(docs)
    g = groundability.audit(llm, req, docs, tools_offered)
    req = groundability.apply_to_requirements(req, g)
    _dump(out / "groundability.json", g)
    log(f"  verdicts: {g['summary']}")
    _dump(out / "requirements.json", req)
    if review:
        req = human_checkpoint(req, out / "requirements.json", log)
    _dump(out / "requirements.json", req)
    (out / "requirements.md").write_text(intake.requirements_markdown(req), encoding="utf-8")

    # ---- 3. generate agent (optionally a prompt tournament)
    log("[3] generating agent definition")
    defn = generator.generate_agent(llm, brief, req, docs, style="concise")
    save_definition(defn, out / "agent_definition.v0.json")
    log(f"  tools attached: {[t['name'] for t in defn['tools']] or 'none'}; retrieval: {defn['retrieval']}")

    # ---- 4. eval set (generated, verified, committed with its generation log)
    log("[4] generating eval set from the documents")
    cases, elog = evalgen.generate_eval_set(llm, req, docs, {t["name"] for t in defn["tools"]}, n_total=n_cases, seed=seed)
    _dump(out / "eval_set.json", cases)
    _dump(out / "eval_generation_log.json", elog)
    log(f"  {len(cases)} cases {elog['accepted_by_type']} ({elog['rejected_count']} rejected by verification)")

    # ---- 5. judge self-test
    log("[5] calibrating the judge on planted good/bad answers")
    cal = calibrate_judge(judge, cases)
    _dump(out / "judge_calibration.json", cal)
    use_judge = cal["reliable"]
    log(f"  raw accuracy {cal['raw_accuracy']:.0%}, defended {cal['defended_accuracy']:.0%} -> LLM judge {'ON' if use_judge else 'OFF (deterministic only)'}")

    stop_reason, tour = None, None
    result = None
    try:
        # ---- 5b. stretch: prompt tournament on DEV cases only
        if tournament and tournament > 1:
            log(f"[5b] prompt tournament over {tournament} candidate prompts (dev cases only)")
            dev = [c for c in cases if c["split"] == "dev"]
            cands = []
            for style in list(generator.STYLES)[:tournament]:
                cand = generator.generate_agent(llm, brief, req, docs, style=style)
                _, s = evaluate_definition(cand, docs, dev, llm, judge, use_judge)
                dv = s["dev"]
                cands.append({"style": style, "dev": dv, "avg_tokens": s["avg_tokens"], "definition": cand})
                log(f"  {style}: dev {dv['pass_rate']:.0%}")
            win = max(cands, key=lambda x: (x["dev"]["pass_rate"], -x["avg_tokens"]))
            defn = win["definition"]
            defn["provenance"]["tournament_winner"] = win["style"]
            save_definition(defn, out / "agent_definition.v0.json")
            tour = {"winner": win["style"], "candidates": [{k: v for k, v in c.items() if k != "definition"} for c in cands]}
            _dump(out / "prompt_tournament.json", tour)

        # ---- 6. critic-optimizer
        log("[6] critic-optimizer loop")
        result = optimize(defn, docs, cases, llm, judge, use_judge, max_iter=max_iter, target=target, log=log)
        stop_reason = result["stop_reason"]
    except BudgetExceeded as e:
        stop_reason = f"budget exhausted before optimisation finished ({e})"
        log(f"  {stop_reason}")
    if result is None:  # budget died early: report the un-optimised agent honestly
        res0 = None
        try:
            tracker.budget = Budget()
            res0, sc0 = evaluate_definition(defn, docs, cases, llm, judge, use_judge)
        except Exception:
            pass
        result = {"definition": defn, "history": [{"iteration": 0, "label": "baseline", "scorecard": sc0 if res0 else scorecard([]),
                                                  "changes": []}], "changes": [], "stop_reason": stop_reason,
                  "final_results": res0 or [], "final_scorecard": sc0 if res0 else scorecard([])}

    final = result["definition"]
    validate_definition(final)
    save_definition(final, out / "agent_definition.json")
    for h in result["history"]:
        _dump(out / "iterations" / f"iter_{h['iteration']:02d}_scorecard.json", h)
    _dump(out / "iterations" / "final_results.json", result["final_results"])
    _dump(out / "iteration_log.json", {"history": result["history"], "changes": result["changes"], "stop_reason": result["stop_reason"]})
    _dump(out / "scorecard.json", {"final": result["final_scorecard"], "per_iteration": [
        {"iteration": h["iteration"], "dev": h["scorecard"]["dev"], "holdout": h["scorecard"]["holdout"], "overall": h["scorecard"]["overall"],
         "decision": h.get("decision", "baseline")} for h in result["history"]]})
    usage = tracker.summary()
    _dump(out / "usage.json", {**usage, "calls_detail": tracker.calls})
    ctx = {"requirements": req, "definition": final, "history": result["history"], "final_scorecard": result["final_scorecard"],
           "final_results": result["final_results"], "changes": result["changes"], "stop_reason": result["stop_reason"],
           "groundability": g, "calibration": cal, "eval_log": elog, "usage": usage, "tournament": tour,
           "models": {"generator": settings.model, "judge": settings.judge_model}}
    (out / "REPORT.md").write_text(render_report(ctx), encoding="utf-8")
    log(f"[7] done. final held-out pass rate {result['final_scorecard']['holdout']['pass_rate']:.0%}; report: {out / 'REPORT.md'}")
    return ctx


# ------------------------------------------------------------------ stretch: regression mode
def run_regression(old_run: str, new_docs: str, out_dir: str, settings: Settings | None = None, log=print) -> dict:
    """Documents changed: regenerate the agent, re-run the OLD eval set, report what broke."""
    settings = settings or Settings.from_env()
    old, out = Path(old_run), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tracker = Tracker()
    llm, judge = LLM(settings, tracker, "generator"), LLM(settings, tracker, "judge")
    cases = json.loads((old / "eval_set.json").read_text(encoding="utf-8"))
    req = json.loads((old / "requirements.json").read_text(encoding="utf-8"))
    old_results = {r["case_id"]: r for r in json.loads((old / "iterations" / "final_results.json").read_text(encoding="utf-8"))}
    shutil.copytree(new_docs, out / "knowledge_base", dirs_exist_ok=True)
    docs = load_docs(out / "knowledge_base")
    g = groundability.audit(llm, req, docs, available_tools(docs))
    req = groundability.apply_to_requirements({k: v for k, v in req.items() if k not in ("known_gaps", "caveats", "groundability")}, g)
    defn = generator.generate_agent(llm, req["brief"], req, docs)
    save_definition(defn, out / "agent_definition.json")
    results, sc = evaluate_definition(defn, docs, cases, llm, judge, True)
    corpus = " ".join(d.text for d in docs)
    from .textutil import contains_quote
    rows = []
    for r in results:
        case = next(c for c in cases if c["id"] == r["case_id"])
        was = old_results.get(r["case_id"], {}).get("passed")
        gone = [s["doc"] for s in case["sources"] if not contains_quote(s["quote"], corpus)]
        status = ("still passes" if r["passed"] and was else "newly passes" if r["passed"] else
                  "fails (also failed before)" if not was else
                  "BROKE: expected source text was removed/changed in the new documents (eval case is now obsolete)" if gone else
                  "BROKE: regression (source text still present but the regenerated agent now fails)")
        rows.append({"case_id": r["case_id"], "question": r["question"], "before": was, "after": r["passed"], "status": status,
                     "category": r["category"], "reasons": r["reasons"]})
    broke = [x for x in rows if x["status"].startswith("BROKE")]
    md = ["# Regression report", f"Old run: `{old_run}`; new documents: `{new_docs}`.",
          f"New agent: held-out pass rate {sc['holdout']['pass_rate']:.0%}, dev {sc['dev']['pass_rate']:.0%}, overall {sc['overall']['pass_rate']:.0%}.",
          f"**{len(broke)} case(s) broke.**\n", "| Case | Before | After | Status |\n|---|---|---|---|"]
    md += [f"| {x['case_id']} | {x['before']} | {x['after']} | {x['status']} |" for x in rows if x["status"] != "still passes"]
    (out / "REGRESSION.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    _dump(out / "regression.json", {"scorecard": sc, "cases": rows})
    log(f"regression: {len(broke)} broke; report {out / 'REGRESSION.md'}")
    return {"scorecard": sc, "cases": rows}
