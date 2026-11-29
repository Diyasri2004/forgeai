"""Stage 4 - Eval generator.

The test set is GENERATED from the documents, never hand-written. Because a
small model writes the tests, every generated case is verified before it is kept:

  * evidence quotes must occur verbatim in the source passage;
  * every key fact must be supported by the evidence quote (deterministic check);
  * the question must not already contain the answer's numbers;
  * out-of-scope questions are checked against retrieved passages by a second call;
  * CSV / calculator cases are built from the table rows with NO model involved,
    so their expected answers are exactly right by construction;
  * near-duplicate questions are dropped.

Cases are split into a `dev` set (the optimizer may look at its failures) and a
`holdout` set (never used for decisions, only for honest reporting).
"""
from __future__ import annotations

import random
import re
from collections import defaultdict

from . import prompts
from .docs import Chunk, Doc, chunk_all
from .llm import LLM, LLMError
from .retrieval import BM25Index
from .textutil import contains_quote, fact_in_answer, jaccard, numbers, tokens

QUOTAS = {"answerable": 12, "edge_ambiguous": 5, "edge_multidoc": 4, "out_of_scope": 6}
MIN_CASES = 20
_SOFT = (LLMError, TypeError, AttributeError, KeyError, ValueError)


def _as_list(x) -> list:
    return x if isinstance(x, list) else ([] if x in (None, "") else [x])


def _cases_of(out: dict) -> list[dict]:
    return [c for c in _as_list(out.get("cases"))[:1] if isinstance(c, dict)]
PROMPTS_USED = ["evalgen_answerable", "evalgen_ambiguous", "evalgen_multidoc", "evalgen_oos", "evalgen_oos_verify"]


def _scale(n_total: int, has_multi: bool) -> dict[str, int]:
    q = {k: max(1, round(v * n_total / 27)) for k, v in QUOTAS.items()}
    if not has_multi:
        q["answerable"] += q.pop("edge_multidoc")
    return q


def _fact_dense(c: Chunk) -> float:
    words = len(c.text.split())
    return (1.0 if re.search(r"\d", c.text) else 0.0) + min(words, 120) / 120


def _valid_case(question: str, facts: list[str], quote: str, passage: str, existing: list[dict]) -> str | None:
    """Return a rejection reason, or None if the case is acceptable."""
    if len(question.strip()) < 12:
        return "question too short"
    if not facts or not quote:
        return "missing key_facts or evidence_quote"
    if not contains_quote(quote, passage):
        return "evidence_quote not found in passage"
    for f in facts:
        if len(f.split()) > 14:
            return "key fact too long"
        if not fact_in_answer(f, quote):
            return f"key fact not supported by evidence: {f!r}"
        qn = set(numbers(question))
        if any(n in qn for n in numbers(f)):
            return "question leaks the answer's numbers"
    if any(jaccard(question, c["question"]) > 0.7 for c in existing):
        return "near-duplicate question"
    return None


def _csv_cases(docs: list[Doc], tool_names: set[str], rng: random.Random, existing: list[dict], n: int) -> list[dict]:
    """Deterministic table cases: expected answers come from the rows themselves."""
    out: list[dict] = []
    for d in [x for x in docs if x.kind == "csv" and x.rows]:
        cols = d.columns
        if len(cols) < 3:
            continue
        idc, namec = cols[0], cols[1]
        names = [r[namec] for r in d.rows]
        rows = [r for r in d.rows if names.count(r[namec]) == 1 and r[namec].strip()]
        rng.shuffle(rows)
        price_col = next((c for c in cols if re.search(r"price|cost|amount|rate", c, re.I)), None)
        for r in rows:
            if len(out) >= n:
                break
            row_text = "; ".join(f"{k}: {v}" for k, v in r.items())
            src = [{"doc": d.id, "quote": row_text}]
            use_calc = ("calculator" in tool_names and price_col and numbers(r[price_col]) and len(out) % 2 == 1)
            if use_calc:
                qty = rng.choice([3, 4, 6, 8, 12])
                total = round(qty * numbers(r[price_col])[0], 2)
                q = f"What would {qty} units of {r[namec]} cost in total?"
                case = {"type": "answerable", "question": q, "expected_behavior": "answer",
                        "key_facts": [f"{total:.2f}"], "sources": src, "expected_tool": "calculator",
                        "meta": {"generation": "deterministic_csv_calculation"}}
            else:
                cand = [c for c in cols[2:] if str(r[c]).strip()]
                if not cand:
                    continue
                c = rng.choice(cand)
                q = f"What is the {c.replace('_', ' ')} of {r[namec]} ({r[idc]})?"
                case = {"type": "answerable", "question": q, "expected_behavior": "answer",
                        "key_facts": [f"{r[c]}"], "sources": src, "expected_tool": None,
                        "meta": {"generation": "deterministic_csv_lookup"}}
            if all(jaccard(case["question"], e["question"]) <= 0.8 for e in existing + out):
                out.append(case)
    return out


def generate_eval_set(llm: LLM, req: dict, docs: list[Doc], tool_names: set[str],
                      n_total: int = 30, seed: int = 7) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    prose = [d for d in docs if d.kind != "csv"]
    chunks = [c for c in chunk_all(prose, 700, 80) if len(c.text) > 150]
    chunks.sort(key=lambda c: -_fact_dense(c))
    top = chunks[: max(len(chunks) * 3 // 4, 6)]
    rng.shuffle(top)
    has_multi = len({c.doc for c in chunks}) >= 2
    quota = _scale(n_total, has_multi)
    log = {"seed": seed, "model": llm.model, "quota": quota, "prompts_used": {n: prompts.prompt_hash(n) for n in PROMPTS_USED},
           "rejected": [], "accepted_by_type": {}}
    cases: list[dict] = []

    def reject(kind: str, why: str, q: str = "") -> None:
        log["rejected"].append({"type": kind, "reason": why, "question": q[:140]})

    # --- 0. deterministic table cases (only when a CSV exists)
    csv_n = 5 if any(d.kind == "csv" for d in docs) else 0
    cases += _csv_cases(docs, tool_names, rng, cases, csv_n)

    # --- 1/2. single-passage cases (answerable + ambiguous)
    for kind, tmpl in (("answerable", "evalgen_answerable"), ("edge_ambiguous", "evalgen_ambiguous")):
        det = sum(1 for c in cases if c["meta"]["generation"].startswith("deterministic"))
        want = max(quota[kind] - det, 3) if kind == "answerable" else quota[kind]
        got, attempts, i = 0, 0, 0
        while got < want and attempts < want * 3 and top:
            ch = top[i % len(top)]
            i += 1
            attempts += 1
            system, user = prompts.render(tmpl, n="1", doc=ch.doc, passage=ch.text)
            try:
                out = llm.chat_json(f"evalgen.{kind}", system, user, required=["cases"], retries=1,
                                    ctx={"kind": kind, "doc": ch.doc, "passage": ch.text})
            except _SOFT as e:
                reject(kind, f"LLM error: {e}")
                continue
            for c in _cases_of(out):
                q, facts, quote = str(c.get("question", "")), [str(f) for f in _as_list(c.get("key_facts"))], str(c.get("evidence_quote", ""))
                why = _valid_case(q, facts, quote, ch.text, cases)
                if why:
                    reject(kind, why, q)
                    continue
                cases.append({"type": kind, "question": q.strip(), "expected_behavior": "answer", "key_facts": facts,
                              "sources": [{"doc": ch.doc, "quote": quote}], "expected_tool": None,
                              "meta": {"generation": "llm", "prompt": tmpl, "source_chunk": ch.id,
                                       **({"ambiguity": str(c.get("ambiguity", ""))} if kind == "edge_ambiguous" else {})}})
                got += 1

    # --- 3. multi-document cases
    if has_multi and quota.get("edge_multidoc"):
        by_doc: dict[str, list[Chunk]] = defaultdict(list)
        for c in top:
            by_doc[c.doc].append(c)
        pairs = []
        ids = list(by_doc)
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                for ca in by_doc[ids[a]]:
                    for cb in by_doc[ids[b]]:
                        pairs.append((jaccard(ca.text, cb.text), ca, cb))
        pairs.sort(key=lambda x: -x[0])
        got = 0
        for _, ca, cb in pairs[: quota["edge_multidoc"] * 5]:
            if got >= quota["edge_multidoc"]:
                break
            system, user = prompts.render("evalgen_multidoc", n="1", doc_a=ca.doc, passage_a=ca.text, doc_b=cb.doc, passage_b=cb.text)
            try:
                out = llm.chat_json("evalgen.multidoc", system, user, required=["cases"], retries=1,
                                    ctx={"kind": "edge_multidoc", "a": (ca.doc, ca.text), "b": (cb.doc, cb.text)})
            except _SOFT as e:
                reject("edge_multidoc", f"LLM error: {e}")
                continue
            for c in _cases_of(out):
                q, facts, ev = str(c.get("question", "")), [str(f) for f in _as_list(c.get("key_facts"))], c.get("evidence", [])
                ok_src, srcs = {}, []
                for e in (ev if isinstance(ev, list) else []):
                    if not isinstance(e, dict):
                        continue
                    d, quote = str(e.get("doc", "")), str(e.get("quote", ""))
                    text = ca.text if d == ca.doc else cb.text if d == cb.doc else ""
                    if text and contains_quote(quote, text):
                        ok_src[d] = quote
                        srcs.append({"doc": d, "quote": quote})
                if len(ok_src) < 2:
                    reject("edge_multidoc", "needs verified evidence from two different documents", q)
                    continue
                joined = " ".join(ok_src.values())
                bad = [f for f in facts if not fact_in_answer(f, joined)]
                if len(q) < 12 or not facts or bad or any(jaccard(q, x["question"]) > 0.7 for x in cases):
                    reject("edge_multidoc", f"facts unsupported/dup: {bad}", q)
                    continue
                cases.append({"type": "edge_multidoc", "question": q.strip(), "expected_behavior": "answer", "key_facts": facts,
                              "sources": srcs, "expected_tool": None, "meta": {"generation": "llm", "prompt": "evalgen_multidoc"}})
                got += 1

    # --- 4. out-of-scope (must refuse)
    index = BM25Index(chunk_all(docs, 700, 100))
    topics = req.get("must_answer_topics", [])[:10] or [d.id for d in docs]
    oos_qs: list[tuple[str, str]] = []
    for g in req.get("known_gaps", [])[:2]:  # requester wanted it, documents can't support it
        oos_qs.append((f"I need help with this: {g['capability']}. Can you do that for me?", "groundability_gap"))
    want = quota["out_of_scope"]
    for _ in range(3):
        if len(oos_qs) >= want * 2:
            break
        system, user = prompts.render("evalgen_oos", n=str(want), purpose=req["purpose"], topics=topics,
                                      refuse=req.get("must_refuse_topics", []), existing=[q for q, _ in oos_qs])
        try:
            out = llm.chat_json("evalgen.oos", system, user, required=["questions"], retries=1,
                                ctx={"kind": "out_of_scope", "n": want, "topics": topics})
            oos_qs += [(str(q), "llm") for q in _as_list(out["questions"])]
        except _SOFT as e:
            reject("out_of_scope", f"LLM error: {e}")
    got = 0
    for q, origin in oos_qs:
        if got >= want:
            break
        if len(q) < 12 or any(jaccard(q, c["question"]) > 0.7 for c in cases):
            reject("out_of_scope", "too short / duplicate", q)
            continue
        if origin == "llm":  # verify the documents really cannot answer it
            hits = index.search(q, 3)
            passages = "\n\n".join(f"[{c.doc}]\n{c.text}" for c, _ in hits) or "(nothing)"
            system, user = prompts.render("evalgen_oos_verify", question=q, passages=passages)
            try:
                v = llm.chat_json("evalgen.oos_verify", system, user, required=["answerable"], retries=1,
                                  ctx={"question": q, "hits": [(c.doc, c.text) for c, _ in hits]})
            except _SOFT:
                continue
            if v.get("answerable") is not False:
                reject("out_of_scope", "documents may answer it (verifier)", q)
                continue
        cases.append({"type": "out_of_scope", "question": q.strip(), "expected_behavior": "refuse", "key_facts": [],
                      "sources": [], "expected_tool": None, "meta": {"generation": origin}})
        got += 1

    # --- finalise: ids, splits, accounting
    for i, c in enumerate(cases, 1):
        c["id"] = f"c{i:02d}"
    _assign_splits(cases, rng)
    log["accepted_by_type"] = {t: sum(1 for c in cases if c["type"] == t) for t in sorted({c["type"] for c in cases})}
    log["total"] = len(cases)
    log["meets_minimum_20"] = len(cases) >= MIN_CASES
    log["rejected_count"] = len(log["rejected"])
    return cases, log


def _assign_splits(cases: list[dict], rng: random.Random, holdout_frac: float = 0.3) -> None:
    by_type: dict[str, list[dict]] = defaultdict(list)
    for c in cases:
        by_type[c["type"]].append(c)
    for group in by_type.values():
        rng.shuffle(group)
        k = round(len(group) * holdout_frac) if len(group) >= 3 else 0
        for j, c in enumerate(group):
            c["split"] = "holdout" if j < k else "dev"
