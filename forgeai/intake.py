"""Stage 1 - Intake interviewer.

Reads the brief, inspects the document folder, asks at most 5 clarifying
questions and writes a structured requirements document.

Three ways questions get answered, so the factory also runs unattended:
  1. an --answers JSON file (list of strings, in order)
  2. interactive CLI dialogue when stdin is a terminal
  3. otherwise: each question is answered "assume the most reasonable default",
     and the assumption is recorded in requirements["qa"] with source="assumed".
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from . import prompts
from .docs import Doc, inventory
from .llm import LLM, LLMError

MAX_QUESTIONS = 5
LIST_KEYS = ["scope", "out_of_scope", "capabilities_requested", "must_answer_topics",
             "must_refuse_topics", "assumptions"]


def ask_questions(llm: LLM, brief: str, docs: list[Doc]) -> list[str]:
    inv = inventory(docs)
    system, user = prompts.render("intake_questions", brief=brief, inventory=inv, max_questions=str(MAX_QUESTIONS))
    try:
        out = llm.chat_json("intake.questions", system, user, required=["questions"],
                            ctx={"brief": brief, "inventory": inv})
    except LLMError:
        return []  # unattended run must not die because the interviewer model returned junk
    qs = [str(q).strip() for q in (out["questions"] if isinstance(out["questions"], list) else []) if str(q).strip()]
    return qs[:MAX_QUESTIONS]  # hard cap, whatever the model returned


def simulate_answers(llm: LLM, questions: list[str], profile: str) -> list[str]:
    """Unattended dialogue: a model answers FROM A PROFILE the requester wrote (labelled 'requester_simulated')."""
    if not questions:
        return []
    system, user = prompts.render("intake_requester_sim", profile=profile, questions=questions)
    out = llm.chat_json("intake.simulate", system, user, required=["answers"], ctx={"questions": questions, "profile": profile})
    ans = [str(a) for a in out["answers"]][: len(questions)]
    return ans + ["No preference - use your judgement."] * (len(questions) - len(ans))


def collect_answers(questions: list[str], answers_file: str | None, interactive: bool | None,
                    simulated: list[str] | None = None) -> list[dict]:
    given: list[str] = []
    if simulated:
        return [{"question": q, "answer": a, "source": "requester_simulated"} for q, a in zip(questions, simulated)]
    if answers_file:
        raw = json.loads(Path(answers_file).read_text(encoding="utf-8"))
        given = [str(a) for a in (raw if isinstance(raw, list) else raw.get("answers", []))]
    if interactive is None:
        interactive = sys.stdin.isatty() and not answers_file
    qa = []
    for i, q in enumerate(questions):
        if i < len(given) and given[i].strip():
            qa.append({"question": q, "answer": given[i].strip(), "source": "requester"})
        elif interactive:
            a = input(f"\n[intake {i + 1}/{len(questions)}] {q}\n> ").strip()
            if a:
                qa.append({"question": q, "answer": a, "source": "requester"})
            else:
                qa.append({"question": q, "answer": "(no answer - assume the most reasonable default)", "source": "assumed"})
        else:
            qa.append({"question": q, "answer": "(unattended - assume the most reasonable default)", "source": "assumed"})
    return qa


def build_requirements(llm: LLM, brief: str, docs: list[Doc], qa: list[dict]) -> dict:
    inv = inventory(docs)
    system, user = prompts.render("intake_requirements", brief=brief, inventory=inv, qa=qa)
    try:
        out = llm.chat_json("intake.requirements", system, user, required=["purpose", "capabilities_requested"],
                            max_tokens=1800, ctx={"brief": brief, "inventory": inv, "qa": qa})
    except LLMError:
        out = _fallback_requirements(brief, inv)
    req = {"agent_name": re.sub(r"[^a-z0-9_]+", "_", str(out.get("agent_name", "agent")).lower()).strip("_") or "agent",
           "brief": brief.strip(),
           "purpose": str(out.get("purpose", "")).strip(),
           "audience": str(out.get("audience", "")).strip() or "(unspecified - general staff)",
           "tone": str(out.get("tone", "")).strip() or "clear and professional"}
    for k in LIST_KEYS:
        v = out.get(k, [])
        req[k] = [str(x).strip() for x in (v if isinstance(v, list) else [v]) if str(x).strip()]
    req["qa"] = qa
    req["documents"] = [{"doc": d["doc"], "kind": d["kind"], "chars": d["chars"]} for d in inv]
    return req


def _fallback_requirements(brief: str, inv: list[dict]) -> dict:
    """Used only if the model cannot produce valid JSON after retries; keeps the run alive and says so."""
    clauses = [c.strip() for c in re.split(r"[,;:.]| and (?=[a-z])", brief) if len(c.split()) >= 3][:8]
    topics = [re.sub(r"^\d+(\.\d+)*[.)]?\s*", "", h) for d in inv for h in d["headings"][:4]]
    return {"agent_name": "agent", "purpose": brief[:200], "audience": "", "tone": "", "scope": clauses[:3],
            "out_of_scope": [], "capabilities_requested": clauses, "must_answer_topics": topics[:8],
            "must_refuse_topics": ["legal advice", "anything not stated in the documents"],
            "assumptions": ["FALLBACK: the model failed to produce requirements JSON; requirements were derived mechanically from the brief"]}


def requirements_markdown(req: dict) -> str:
    def bl(xs):
        return "\n".join(f"- {x}" for x in xs) or "- (none)"
    md = [f"# Requirements: {req['agent_name']}", "", f"**Purpose:** {req['purpose']}",
          f"**Audience:** {req['audience']}", f"**Tone:** {req['tone']}", "",
          "## Scope", bl(req["scope"]), "", "## Out of scope", bl(req["out_of_scope"]), "",
          "## Must answer", bl(req["must_answer_topics"]), "",
          "## Must refuse", bl(req["must_refuse_topics"])]
    if req.get("known_gaps"):
        md += ["", "## Known gaps (flagged by the groundability guard)"]
        md += [f"- **{g['capability']}**: {g['reason']}" for g in req["known_gaps"]]
    if req.get("caveats"):
        md += ["", "## Partially supported (caveats)"]
        md += [f"- **{c['capability']}**: missing - {c['missing']}" for c in req["caveats"]]
    md += ["", "## Assumptions", bl(req["assumptions"]), "", "## Clarifying Q&A"]
    md += [f"- Q: {x['question']}  \n  A ({x['source']}): {x['answer']}" for x in req["qa"]] or ["- (no questions asked)"]
    md += ["", "## Documents"] + [f"- {d['doc']} ({d['kind']}, {d['chars']} chars)" for d in req["documents"]]
    return "\n".join(md) + "\n"
