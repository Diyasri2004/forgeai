"""Stage 6 - Critic-optimizer loop.

run evals -> classify every failure -> apply a TARGETED fix per failure
category (never a full regeneration) -> re-run -> keep only if it helped.
At most 3 iterations. Every change is logged with what/why/which failures it
addressed and the score before and after.

Targeted fixes by category
  retrieval_miss -> retrieval parameters (top_k, then chunk size/overlap)
  hallucination  -> one grounding rule appended to the prompt + (no tools) a retrieval gate
  wrong_refusal  -> one rule that restores answering; relax the gate if one is active
  prompt_defect  -> one rule about completeness/citation

Honesty guards
  * decisions use the DEV split only; the HOLDOUT split is scored but never looked at
  * a patch rule may not contain numbers/facts from the eval set (no teaching to the test)
  * an iteration is kept only if dev passes strictly increase, otherwise reverted
  * stops early when iterations stop paying for themselves, or the budget is nearly gone
"""
from __future__ import annotations

import json
import re
from collections import defaultdict

from . import prompts
from .definition import clone, render_system_prompt, validate_definition
from .judge import HALLUCINATION, PROMPT_DEFECT, RETRIEVAL_MISS, WRONG_REFUSAL, run_eval, scorecard
from .llm import LLM, BudgetExceeded, LLMError
from .runtime import Agent
from .textutil import jaccard

CATEGORY_HELP = {
    HALLUCINATION: "The assistant answered with content that the context does not support, or answered a question it should have refused.",
    WRONG_REFUSAL: "The assistant refused although the context contained the answer.",
    PROMPT_DEFECT: "The right passage was available but the answer omitted required facts, missed citations, or broke the output format.",
}
FALLBACK_RULES = {
    HALLUCINATION: "Before answering, check that every number, name and rule in your answer appears in a quote you cite; remove anything unsupported, and refuse if nothing supported remains.",
    WRONG_REFUSAL: "Do not refuse when the CONTEXT contains the answer, even if the question is informal or vague; answer from the passage and cite it. Refuse only when the context truly lacks the information.",
    PROMPT_DEFECT: "State every detail the user asked for explicitly (numbers with their units, conditions, exceptions) and cite the document id of every passage you used.",
}


def evaluate_definition(defn: dict, docs, cases: list[dict], llm: LLM, judge: LLM | None, use_judge: bool):
    agent = Agent(defn, docs, llm)
    results = run_eval(agent, cases, judge, use_judge)
    return results, scorecard(results)


def _eval_leak_terms(cases: list[dict]) -> tuple[set[str], list[str]]:
    nums, facts = set(), []
    for c in cases:
        for f in c.get("key_facts", []):
            facts.append(f.lower())
            nums.update(re.findall(r"\d[\d,.]*", f))
    return nums, facts


def _patch_rule(llm: LLM, category: str, fails: list[dict], defn: dict, cases: list[dict], rejected: list[str]) -> tuple[str | None, str]:
    existing = [p["rule"] for p in defn["prompt_patches"]]
    desc = "\n\n".join(f"Q: {f['question']}\nWhat happened: {'; '.join(f['reasons'])[:300]}\nAnswer given: {f['answer'][:200]}"
                       for f in fails[:4])
    system, user = prompts.render("optimizer_patch", category=category, category_help=CATEGORY_HELP[category],
                                  prompt_summary=defn["system_prompt"][:350], existing=existing + rejected, failures=desc)
    nums, facts = _eval_leak_terms(cases)
    try:
        out = llm.chat_json("optimizer.patch", system, user, required=["rule"], retries=1,
                            ctx={"category": category, "existing": existing + rejected})
        rule = str(out["rule"]).strip()
        bad_nums = [n for n in re.findall(r"\d[\d,.]*", rule) if n in nums]
        if (len(rule) < 15 or len(rule) > 320 or bad_nums or any(f in rule.lower() for f in facts if len(f) > 6)
                or any(jaccard(rule, e) > 0.6 for e in existing + rejected)):
            raise ValueError("rule rejected by guard")
        return rule, "llm"
    except (LLMError, ValueError):
        fb = FALLBACK_RULES[category]
        if any(jaccard(fb, e) > 0.6 for e in existing + rejected):
            return None, "none"
        return fb, "fallback"


def _retrieval_fix(defn: dict, ladder_pos: int) -> dict | None:
    r = defn["retrieval"]
    before = dict(r)
    if ladder_pos == 0 and r["top_k"] < 10:
        r["top_k"] = min(10, r["top_k"] + 2)
    elif ladder_pos == 1 and r["chunk_size"] < 1600:
        r["chunk_size"] = min(1600, int(r["chunk_size"] * 1.5))
        r["chunk_overlap"] = int(r["chunk_size"] * 0.15)
    elif ladder_pos >= 2 and r["top_k"] < 12:
        r["top_k"] = min(12, r["top_k"] + 2)
    else:
        return None
    changed = {k: (before[k], r[k]) for k in r if before[k] != r[k]}
    return {"type": "retrieval_param", "what": f"retrieval {changed}", "before": before, "after": dict(r),
            "why": "relevant passage was not among the retrieved chunks (retrieval miss); widen/reshape retrieval"} if changed else None


def _apply_fixes(defn: dict, fails_by_cat: dict[str, list[dict]], llm: LLM, cases: list[dict], state: dict, iteration: int) -> list[dict]:
    changes = []
    for cat, fails in fails_by_cat.items():
        ids = [f["case_id"] for f in fails]
        if cat == RETRIEVAL_MISS:
            ch = _retrieval_fix(defn, state["ladder"])
            state["ladder"] += 1
            if ch:
                changes.append({**ch, "category": cat, "target_cases": ids})
            continue
        # gate lever (only when there are no tools: with tools a low-overlap question may still be answerable)
        gate = defn["retrieval"].get("min_term_coverage", 0.0)
        if cat == HALLUCINATION and not defn["tools"] and any(f["type"] == "out_of_scope" for f in fails) and gate < 0.4:
            new = 0.25 if gate == 0 else 0.35
            defn["retrieval"]["min_term_coverage"] = new
            changes.append({"type": "retrieval_gate", "category": cat, "target_cases": ids,
                            "what": f"retrieval gate min_term_coverage {gate} -> {new}", "before": gate, "after": new,
                            "why": "out-of-scope questions were answered; refuse deterministically when the best passage barely overlaps the question"})
        if cat == WRONG_REFUSAL and gate > 0 and any(f["gated"] for f in fails):
            defn["retrieval"]["min_term_coverage"] = 0.0
            changes.append({"type": "retrieval_gate", "category": cat, "target_cases": ids,
                            "what": f"retrieval gate {gate} -> 0.0 (disabled)", "before": gate, "after": 0.0,
                            "why": "the gate refused answerable questions"})
            continue
        rule, src = _patch_rule(llm, cat, fails, defn, cases, state["rejected_rules"])
        if rule:
            pid = f"p{len(defn['prompt_patches']) + len(state['rejected_rules']) + 1}"
            defn["prompt_patches"].append({"id": pid, "category": cat, "rule": rule, "iteration": iteration, "source": src})
            changes.append({"type": "prompt_patch", "category": cat, "target_cases": ids, "what": f"add prompt rule {pid}: {rule}",
                            "before": None, "after": rule, "why": CATEGORY_HELP[cat], "rule_source": src, "patch_id": pid})
    return changes


def optimize(defn: dict, docs, cases: list[dict], llm: LLM, judge: LLM | None, use_judge: bool = True,
             max_iter: int = 3, target: float = 0.9, log=print, min_gain: int = 1) -> dict:
    """Returns {definition, history, changes, stop_reason, final_results}."""
    max_iter = min(max_iter, 3)
    dev_cases = [c for c in cases if c["split"] == "dev"]
    cur = clone(defn)
    tok0 = llm.tracker.total_tokens
    results, sc = evaluate_definition(cur, docs, cases, llm, judge, use_judge)
    eval_cost = llm.tracker.total_tokens - tok0
    history = [{"iteration": 0, "label": "baseline (as generated)", "scorecard": sc, "kept": True, "changes": []}]
    all_changes: list[dict] = []
    state = {"ladder": 0, "rejected_rules": []}
    stop, flat = "max iterations reached", 0
    for it in range(1, max_iter + 1):
        dev_fail = [r for r in results if r["split"] == "dev" and not r["passed"]]
        if not dev_fail or sc["dev"]["pass_rate"] >= target:
            stop = f"target reached (dev pass rate {sc['dev']['pass_rate']:.0%} >= {target:.0%})" if dev_fail else "all dev cases pass"
            break
        b = llm.tracker.budget
        if b.max_tokens and (b.max_tokens - llm.tracker.total_tokens) < 1.3 * eval_cost:
            stop = "budget: not enough tokens left for another full iteration"
            break
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for f in dev_fail:
            by_cat[f["category"]].append(f)
        cand = clone(cur)
        try:
            changes = _apply_fixes(cand, dict(by_cat), llm, cases, state, it)
            if not changes:
                stop = "no further targeted fix available for the remaining failures"
                break
            validate_definition(cand)
            tok1 = llm.tracker.total_tokens
            new_results, new_sc = evaluate_definition(cand, docs, cases, llm, judge, use_judge)
            eval_cost = llm.tracker.total_tokens - tok1
        except BudgetExceeded as e:
            stop = f"budget exhausted mid-iteration ({e}); iteration discarded"
            break
        before_pass = {r["case_id"]: r["passed"] for r in results}
        after_pass = {r["case_id"]: r["passed"] for r in new_results}
        broke = [cid for cid in after_pass if before_pass.get(cid) and not after_pass[cid]]
        for ch in changes:
            ch["iteration"] = it
            ch["fixed"] = [c for c in ch["target_cases"] if after_pass.get(c)]
            ch["still_failing"] = [c for c in ch["target_cases"] if not after_pass.get(c)]
            ch["regressed_elsewhere"] = broke
        gain = new_sc["dev"]["passed"] - sc["dev"]["passed"]
        kept = gain >= min_gain
        entry = {"iteration": it, "label": "; ".join(c["what"][:80] for c in changes), "scorecard": new_sc, "kept": kept,
                 "dev_pass_before": sc["dev"]["pass_rate"], "dev_pass_after": new_sc["dev"]["pass_rate"],
                 "holdout_before": sc["holdout"]["pass_rate"], "holdout_after": new_sc["holdout"]["pass_rate"],
                 "changes": changes, "decision": "kept" if kept else "REVERTED (dev passes did not increase)"}
        for ch in changes:
            ch["kept"] = kept
            ch["score_before_dev"], ch["score_after_dev"] = sc["dev"]["pass_rate"], new_sc["dev"]["pass_rate"]
        all_changes += changes
        history.append(entry)
        log(f"  iteration {it}: dev {sc['dev']['pass_rate']:.0%} -> {new_sc['dev']['pass_rate']:.0%}  "
            f"holdout {sc['holdout']['pass_rate']:.0%} -> {new_sc['holdout']['pass_rate']:.0%}  [{entry['decision']}]")
        if kept:
            cur, results, sc = cand, new_results, new_sc
            flat = 0
        else:
            state["rejected_rules"] += [c["after"] for c in changes if c["type"] == "prompt_patch" and isinstance(c["after"], str)]
            flat += 1
            if flat >= 2:
                stop = "stopped early: two iterations in a row did not pay for themselves"
                break
    return {"definition": cur, "history": history, "changes": all_changes, "stop_reason": stop,
            "final_results": results, "final_scorecard": sc}
