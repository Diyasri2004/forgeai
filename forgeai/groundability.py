"""Stage 2 - Groundability guard.

For every capability the brief asks for, decide: supported by the documents,
supported by a tool, partial, or unsupported. Unsupported/partial items are
written into the requirements as `known_gaps` / `caveats` and pushed into
`must_refuse_topics`, so the generated agent is told up-front what it cannot do
instead of hallucinating the gap away.

Distrust of the LLM auditor is built in:
  * "supported" requires a verbatim evidence quote that we verify in the passages;
  * "supported" with almost no lexical overlap to the passages is downgraded;
  * a "tool" verdict naming a tool that is not available is downgraded.
"""
from __future__ import annotations

from . import prompts
from .docs import Doc, chunk_all
from .llm import LLM, LLMError
from .retrieval import BM25Index
from .textutil import contains_quote, jaccard
from .tools import ToolSpec

MAX_ITEMS = 12


def _items(req: dict) -> list[str]:
    items = list(req["capabilities_requested"])
    for t in req["must_answer_topics"]:  # topics not already covered by a capability
        if all(jaccard(t, c) < 0.5 for c in items):
            items.append(t)
    return items[:MAX_ITEMS]


def audit(llm: LLM, req: dict, docs: list[Doc], tools: list[ToolSpec]) -> dict:
    index = BM25Index(chunk_all(docs, 700, 100))
    tool_names = {t.name for t in tools}
    tool_desc = [{"name": t.name, "description": t.description} for t in tools]
    results = []
    for item in _items(req):
        hits = index.search(item, 3)
        passages = "\n\n".join(f"[{c.doc}]\n{c.text}" for c, _ in hits) or "(nothing relevant found)"
        system, user = prompts.render("groundability", capability=item, passages=passages, tools=tool_desc)
        try:
            out = llm.chat_json("groundability.verdict", system, user, required=["verdict"],
                                ctx={"capability": item, "hits": [(c.doc, c.text) for c, _ in hits],
                                     "tools": sorted(tool_names)})
        except LLMError:  # cannot verify -> treat as NOT supported (fail safe, never optimistic)
            out = {"verdict": "unsupported", "reason": "auditor model failed to return a verdict; treated as unsupported"}
        verdict = str(out.get("verdict", "unsupported")).lower().strip()
        if verdict not in {"supported", "partial", "tool", "unsupported"}:
            verdict = "unsupported"
        evidence = str(out.get("evidence", "")).strip()
        notes = []
        coverage = max((BM25Index.coverage(item, c) for c, _ in hits), default=0.0)

        if verdict == "supported":
            if not any(contains_quote(evidence, c.text) for c, _ in hits):
                verdict, notes = "partial", ["evidence quote not found in documents (unverifiable)"]
            elif coverage < 0.2:
                verdict, notes = "partial", [f"low lexical overlap with documents ({coverage:.2f})"]
        if verdict == "tool" and str(out.get("tool", "")).strip() not in tool_names:
            verdict, notes = "unsupported", [f"claimed tool {out.get('tool')!r} is not available"]
        if verdict == "unsupported" and not hits:
            notes.append("no passages retrieved")
        results.append({"capability": item, "verdict": verdict, "evidence": evidence if verdict == "supported" else "",
                        "missing": str(out.get("missing", "")).strip(), "tool": str(out.get("tool", "")).strip() if verdict == "tool" else "",
                        "reason": str(out.get("reason", "")).strip(), "guard_notes": notes,
                        "doc_coverage": round(coverage, 2)})
    return {"items": results,
            "summary": {v: sum(1 for r in results if r["verdict"] == v) for v in ("supported", "tool", "partial", "unsupported")}}


def apply_to_requirements(req: dict, audit_result: dict) -> dict:
    """Write the guard's findings into the requirements (returns a new dict)."""
    req = dict(req)
    gaps, caveats = [], []
    must_refuse = list(req["must_refuse_topics"])
    must_answer = list(req["must_answer_topics"])
    for r in audit_result["items"]:
        if r["verdict"] == "unsupported":
            gaps.append({"capability": r["capability"], "reason": r["reason"] or "documents do not contain this information"})
            must_refuse.append(f"{r['capability']} (the documents do not support this)")
            must_answer = [t for t in must_answer if jaccard(t, r["capability"]) < 0.5]
        elif r["verdict"] == "partial":
            caveats.append({"capability": r["capability"],
                            "missing": r["missing"] or "; ".join(r["guard_notes"]) or "details not fully covered"})
    req["known_gaps"], req["caveats"] = gaps, caveats
    req["must_refuse_topics"] = must_refuse
    req["must_answer_topics"] = must_answer
    req["groundability"] = audit_result["summary"]
    return req
