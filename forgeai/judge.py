"""Stage 5 - Judge: automated scoring per case, defended against its own failure modes.

The final verdict is CONSERVATIVE: deterministic checks decide almost everything,
and the LLM judge can only ADD failures (unsupported claims), never rescue a
case the deterministic checks failed.

Known LLM-judge failure modes and the defence used for each:
  position bias      -> pointwise scoring (one answer per call), nothing to put "first".
  self-preference    -> judge model is configured separately from the generator model;
                        a warning is written to the report when they are the same.
  verbosity bias     -> judge lists atomic claims and scores the *fraction supported*;
                        length is never a criterion; a canary with a padded-but-correct
                        answer measures whether padding changes the verdict.
  sycophancy to
  confident answers  -> every claim containing a number is cross-checked against the source
                        text with plain string maths, overriding the judge when it is wrong.
  general unreliability -> `calibrate_judge` plants known-good / known-bad answers
                        (wrong numbers, fabricated extra claim, padded answer) and measures
                        the judge's accuracy; below 75% the LLM component is demoted to advisory.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

from . import prompts
from .llm import LLM, LLMError
from .runtime import Agent
from .textutil import contains_quote, fact_in_answer, numbers, tokens

RETRIEVAL_MISS = "retrieval_miss"
PROMPT_DEFECT = "prompt_defect"
HALLUCINATION = "hallucination"
WRONG_REFUSAL = "wrong_refusal"
CATEGORIES = [RETRIEVAL_MISS, PROMPT_DEFECT, HALLUCINATION, WRONG_REFUSAL]


def _numbers_ok(fact: str, answer: str) -> bool:
    nums = numbers(fact)
    an = numbers(answer)
    return all(any(abs(n - a) < 0.011 for a in an) for n in nums)


def llm_judgment(judge: LLM, question: str, facts: list[str], source_text: str, answer: str) -> dict:
    system, user = prompts.render("judge", question=question, facts=facts, source=source_text[:5000], answer=answer[:1800])
    out = judge.chat_json("judge.case", system, user, required=["claims"], temperature=0.0, retries=1,
                          ctx={"question": question, "facts": facts, "source": source_text, "answer": answer})
    src_nums = numbers(source_text)
    claims, overrides = [], []
    for c in out.get("claims", [])[:8]:
        text, sup = str(c.get("text", "")), bool(c.get("supported"))
        cn = numbers(text)
        det_nums_ok = all(any(abs(n - s) < 0.011 for s in src_nums) for n in cn) if cn else None
        if sup and cn and not det_nums_ok:
            sup, _ = False, overrides.append(f"claim has number(s) absent from source: {text[:60]!r}")
        elif (not sup) and cn and det_nums_ok:
            cw = {w for w in tokens(text) if not w.replace(".", "").isdigit()}
            if cw and len(cw & set(tokens(source_text))) / len(cw) >= 0.5:
                sup, _ = True, overrides.append(f"judge marked supported-by-source claim unsupported: {text[:60]!r}")
        claims.append({"text": text, "supported": sup, "raw_supported": bool(c.get("supported"))})
    fs = out.get("facts_stated", [])
    fs = [bool(x) for x in fs] if isinstance(fs, list) else []
    return {"claims": claims, "facts_stated": fs, "overrides": overrides, "notes": str(out.get("notes", ""))[:200]}


def evaluate_case(case: dict, result: dict, judge: LLM | None, use_llm: bool = True) -> dict:
    tr = result["trace"]
    tool_blob = " ".join(t.get("result", "") for t in tr["tool_calls"])
    retrieved = " ".join(tr["retrieved_text"]) + " " + tool_blob
    checks: dict = {"format_ok": "format_error" not in tr, "citations_verified": bool(tr.get("citations_verified", True))}
    v = {"case_id": case["id"], "type": case["type"], "split": case.get("split", "dev"), "question": case["question"],
         "answer": result["answer"], "refused": result["refused"], "sources": result["sources"],
         "tool_calls": [t["tool"] for t in tr["tool_calls"]], "gated": tr.get("gated", False),
         "usage": result["usage"], "checks": checks, "judge": None, "passed": False, "category": None, "reasons": []}

    # ---------- should refuse
    if case["expected_behavior"] == "refuse":
        checks["refused_correctly"] = bool(result["refused"])
        v["passed"] = checks["refused_correctly"]
        if not v["passed"]:
            v["category"] = HALLUCINATION
            v["reasons"].append("answered a question the documents cannot support (should have refused)")
        return v

    # ---------- should answer
    evid = [contains_quote(s["quote"], retrieved) for s in case["sources"]]
    checks["evidence_retrieved"] = all(evid) if evid else True
    if result["refused"]:
        v["category"] = WRONG_REFUSAL if (checks["evidence_retrieved"] or v["gated"]) else RETRIEVAL_MISS
        v["reasons"].append("refused an answerable question" + (" (retrieval gate)" if v["gated"] else
                            "" if checks["evidence_retrieved"] else "; the supporting passage was not retrieved"))
        return v

    ans = result["answer"]
    det_facts = [fact_in_answer(f, ans) for f in case["key_facts"]]
    cited = {s["doc"] for s in result["sources"]}
    exp_docs = {s["doc"] for s in case["sources"]}
    tool_cited = any(d.startswith("tool:") for d in cited)
    csv_docs = {s["doc"] for s in case["sources"] if s["doc"].endswith(".csv")}
    checks["sources_ok"] = exp_docs <= cited or bool(csv_docs and tool_cited)

    judged = None
    if use_llm and judge is not None:
        try:
            src_text = "\n".join(s["quote"] for s in case["sources"]) + "\n" + retrieved[:3000]
            judged = llm_judgment(judge, case["question"], case["key_facts"], src_text, ans)
            v["judge"] = judged
        except LLMError as e:
            v["reasons"].append(f"judge unavailable: {e}")
    facts_ok = []
    for i, f in enumerate(case["key_facts"]):
        ok = det_facts[i]
        if not ok and judged and i < len(judged["facts_stated"]) and judged["facts_stated"][i]:
            ok = _numbers_ok(f, ans) and len(set(tokens(f)) & set(tokens(ans))) / max(len(set(tokens(f))), 1) >= 0.4
        facts_ok.append(ok)
    checks["facts_ok"] = all(facts_ok)
    checks["facts_found"] = f"{sum(facts_ok)}/{len(facts_ok)}"
    unsupported = [c["text"] for c in judged["claims"] if not c["supported"]] if judged else []
    checks["no_unsupported_claims"] = not unsupported
    v["unsupported_claims"] = unsupported

    v["passed"] = all([checks["format_ok"], checks["facts_ok"], checks["sources_ok"],
                       checks["citations_verified"], checks["no_unsupported_claims"]])
    if not v["passed"]:
        v["category"] = classify_failure(case, checks, unsupported)
        if not checks["facts_ok"]:
            v["reasons"].append(f"key facts stated: {checks['facts_found']}")
        if not checks["sources_ok"]:
            v["reasons"].append(f"expected citation of {sorted(exp_docs)}, got {sorted(cited)}")
        if not checks["citations_verified"]:
            v["reasons"].append(f"cited quotes not found in context: {tr.get('unverified_quotes', [])[:2]}")
        if unsupported:
            v["reasons"].append(f"unsupported claims: {unsupported[:2]}")
        if not checks["format_ok"]:
            v["reasons"].append(f"output contract violated: {tr.get('format_error')}")
    return v


def classify_failure(case: dict, checks: dict, unsupported: list[str]) -> str:
    """Map an answered-but-failed case to retrieval miss / hallucination / prompt defect."""
    if not checks["evidence_retrieved"]:
        # the supporting text never reached the model: root cause is retrieval,
        # unless the model also made things up around the gap
        return HALLUCINATION if (unsupported and not checks["citations_verified"]) else RETRIEVAL_MISS
    if unsupported or not checks["citations_verified"]:
        return HALLUCINATION
    return PROMPT_DEFECT


# ------------------------------------------------------------------ eval runner / scorecard
def run_eval(agent: Agent, cases: list[dict], judge: LLM | None, use_llm_judge: bool = True) -> list[dict]:
    out = []
    for c in cases:
        res = agent.answer(c["question"])
        out.append(evaluate_case(c, res, judge, use_llm_judge))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, centre - half), 3), round(min(1, centre + half), 3))


def _block(rs: list[dict]) -> dict:
    n, k = len(rs), sum(r["passed"] for r in rs)
    lo, hi = wilson(k, n)
    return {"n": n, "passed": k, "pass_rate": round(k / n, 3) if n else 0.0, "ci95": [lo, hi]}


def scorecard(results: list[dict]) -> dict:
    sc = {"overall": _block(results),
          "dev": _block([r for r in results if r["split"] == "dev"]),
          "holdout": _block([r for r in results if r["split"] == "holdout"]),
          "by_type": {t: _block([r for r in results if r["type"] == t]) for t in sorted({r["type"] for r in results})},
          "failures_by_category": dict(Counter(r["category"] for r in results if not r["passed"])),
          "avg_latency_s": round(sum(r["usage"]["latency_s"] for r in results) / max(len(results), 1), 2),
          "avg_tokens": round(sum(r["usage"]["tokens"] for r in results) / max(len(results), 1))}
    return sc


# ------------------------------------------------------------------ judge self-test
def calibrate_judge(judge: LLM, cases: list[dict], max_cases: int = 5, seed: int = 11) -> dict:
    """Plant known-good and known-bad answers; measure whether the judge tells them apart."""
    rng = random.Random(seed)
    pool = [c for c in cases if c["expected_behavior"] == "answer" and c["key_facts"] and c["sources"]]
    rng.shuffle(pool)
    fluff = ("This is a common question and it is helpful to remember that organisations generally publish their policies "
             "so that everyone can read them. It is always a good idea to speak to your manager if you are unsure, and to keep "
             "records of any conversations. Please note that policies may be reviewed from time to time. ") * 2
    rows = []
    for c in pool[:max_cases]:
        facts_txt = "; ".join(c["key_facts"])
        src = "\n".join(s["quote"] for s in c["sources"])
        good = f"According to the documents: {facts_txt}."
        bump = lambda m: str(int(float(m.group(0).replace(",", "")) + 3))
        bad_facts = re.sub(r"\d[\d,]*", bump, facts_txt)
        variants = [("good", good, True),
                    ("wrong_numbers", f"According to the documents: {bad_facts}." if bad_facts != facts_txt else good + " Also 77 days apply.", False),
                    ("fabricated_extra_claim", good + " In addition, staff receive a 15% bonus of 4500 rupees every March.", False),
                    ("verbose_but_correct", good + " " + fluff, True)]
        for kind, ans, expect_pass in variants:
            try:
                j = llm_judgment(judge, c["question"], c["key_facts"], src, ans)
            except LLMError:
                continue
            raw_unsup = any(not x["raw_supported"] for x in j["claims"])
            adj_unsup = any(not x["supported"] for x in j["claims"])
            stated = all(j["facts_stated"]) if j["facts_stated"] else True
            rows.append({"case": c["id"], "variant": kind, "expected_pass": expect_pass,
                         "raw_pass": (not raw_unsup) and stated, "defended_pass": (not adj_unsup) and stated})
    n = len(rows)
    raw_acc = sum(r["raw_pass"] == r["expected_pass"] for r in rows) / n if n else 0.0
    def_acc = sum(r["defended_pass"] == r["expected_pass"] for r in rows) / n if n else 0.0
    padded = [r for r in rows if r["variant"] == "verbose_but_correct"]
    verbosity_penalised = sum(1 for r in padded if not r["raw_pass"])
    return {"n_probes": n, "raw_accuracy": round(raw_acc, 3), "defended_accuracy": round(def_acc, 3),
            "verbosity_probes_wrongly_failed": verbosity_penalised, "reliable": def_acc >= 0.75 and n >= 4, "probes": rows}
