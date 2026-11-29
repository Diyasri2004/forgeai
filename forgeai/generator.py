"""Stage 3 - Agent generator.

requirements + documents  ->  complete declarative agent definition:
  * system prompt  (LLM-written persona/scope + DETERMINISTIC policy block, so a
                    weak model can never drop the grounding / refusal rules)
  * retrieval params (derived from corpus statistics, logged with a rationale)
  * tool selection  (only what the brief needs; every pick needs a verified quote)
  * output contract (JSON schema + refusal message)
"""
from __future__ import annotations

from . import prompts
from .definition import new_definition, validate_definition
from .docs import Doc
from .llm import LLM, LLMError
from .textutil import contains_quote
from .tools import ToolSpec, available_tools

STYLES = {
    "concise": "Style: lead with the direct answer in one or two sentences, then the key supporting detail.",
    "evidence_first": "Style: first identify the passage that applies, then answer using only what that passage states.",
    "stepwise": "Style: for scenario questions, work in steps - which topic applies, what the rule says, then the conclusion.",
}


def select_tools(llm: LLM, brief: str, req: dict, docs: list[Doc]) -> tuple[list[dict], list[dict]]:
    """Return (attached, rejected). Evidence must be a verbatim quote from brief/requirements."""
    offered = available_tools(docs)
    if not offered:
        return [], []
    desc = [{"name": t.name, "description": t.description} for t in offered]
    reqs_for_prompt = {k: req[k] for k in ("purpose", "capabilities_requested", "must_answer_topics", "scope") if k in req}
    system, user = prompts.render("tool_select", brief=brief, requirements=reqs_for_prompt, tools=desc)
    try:
        out = llm.chat_json("generator.tools", system, user, required=["tools"],
                            ctx={"brief": brief, "requirements": reqs_for_prompt, "tools": desc})
    except LLMError:
        return [], [{"name": t.name, "why": "tool selector failed; attached nothing (safe default)"} for t in offered]
    if not isinstance(out["tools"], list):
        out["tools"] = []
    haystack = brief + "\n" + "\n".join(str(v) for v in reqs_for_prompt.values())
    attached, rejected = [], []
    seen = set()
    offered_names = {t.name for t in offered}
    for t in out["tools"]:
        if not isinstance(t, dict):
            continue
        name = str(t.get("name", ""))
        if name not in offered_names or name in seen:
            continue
        seen.add(name)
        evidence = str(t.get("evidence", "")).strip()
        if t.get("needed") is True and evidence and contains_quote(evidence, haystack, min_ratio=0.95):
            attached.append({"name": name, "reason": str(t.get("reason", "")).strip(), "evidence": evidence})
        else:
            why = "not needed" if not t.get("needed") else "claimed need has no verbatim support in the brief/requirements"
            rejected.append({"name": name, "why": why})
    return attached, rejected


def choose_retrieval(docs: list[Doc]) -> tuple[dict, str]:
    total = sum(d.chars for d in docs if d.kind != "csv")
    has_csv = any(d.kind == "csv" for d in docs)
    size, overlap, k = 800, 120, 4
    why = []
    if total < 15_000:
        size, overlap = 600, 100
        why.append(f"small prose corpus ({total} chars) -> smaller chunks (600) for precise passages")
    elif total > 120_000:
        size, k = 1000, 5
        why.append(f"large corpus ({total} chars) -> bigger chunks and k=5")
    else:
        why.append(f"medium corpus ({total} chars) -> default 800-char chunks")
    if has_csv:
        k = max(k, 5)
        why.append("CSV present -> k>=5 so catalogue rows and supplier terms can co-occur")
    return {"method": "bm25", "chunk_size": size, "chunk_overlap": overlap, "top_k": k, "min_term_coverage": 0.0}, "; ".join(why)


def policy_block(req: dict) -> str:
    refuse = "\n".join(f"   - {t}" for t in req["must_refuse_topics"]) or "   - (nothing beyond the rules above)"
    gaps = "\n".join(f"   - {g['capability']}: {g['reason']}" for g in req.get("known_gaps", [])) or "   - (none identified)"
    cav = "\n".join(f"   - {c['capability']}: not covered - {c['missing']}" for c in req.get("caveats", [])) or "   - (none)"
    return (
        "## Non-negotiable rules\n"
        "1. Answer ONLY from the CONTEXT passages and TOOL RESULTS you are given. Never use outside knowledge and never guess a missing number, date or rule.\n"
        "2. If the CONTEXT does not contain the answer, refuse (refused=true). A confident wrong answer is worse than a refusal.\n"
        "3. Support every answer with verbatim quotes and the exact document id from the context header.\n"
        "4. If a question has a supported part and an unsupported part, answer the supported part and say plainly what you cannot answer.\n"
        "5. If a question is ambiguous, answer using the most likely reading and state that assumption; do not refuse just because it is vague.\n"
        "6. You must refuse these topics:\n" + refuse + "\n"
        "7. Known gaps - the requester wanted these but the documents do NOT support them; never improvise an answer:\n" + gaps + "\n"
        "8. Partially covered - answer only the covered part:\n" + cav)


def build_system_prompt(llm: LLM, req: dict, style: str = "concise") -> str:
    slim = {k: req[k] for k in ("agent_name", "purpose", "audience", "tone", "scope", "must_answer_topics", "known_gaps")
            if k in req}
    system, user = prompts.render("gen_system_prompt", requirements=slim, style=STYLES.get(style, STYLES["concise"]))
    try:
        out = llm.chat_json("generator.prompt", system, user, required=["system_prompt"], ctx={"requirements": slim, "style": style})
        persona = str(out["system_prompt"]).strip()
    except LLMError:
        persona = ""
    if len(persona) < 40:  # model failed or returned a stub
        persona = (f"You are {req['agent_name']}, an assistant for {req['audience']}. {req['purpose']} "
                   f"Tone: {req['tone']}. {STYLES.get(style, '')}")
    return persona + "\n\n" + policy_block(req)


def generate_agent(llm: LLM, brief: str, req: dict, docs: list[Doc], style: str = "concise") -> dict:
    tools, rejected = select_tools(llm, brief, req, docs)
    retrieval, why = choose_retrieval(docs)
    d = new_definition(
        name=req["agent_name"],
        description=req["purpose"],
        system_prompt=build_system_prompt(llm, req, style),
        retrieval=retrieval,
        tools=tools,
        provenance={"generator_model": llm.model, "prompt_style": style, "retrieval_rationale": why,
                    "tools_rejected": rejected,
                    "prompt_hashes": {n: prompts.prompt_hash(n) for n in
                                      ("gen_system_prompt", "tool_select", "intake_requirements", "intake_questions")}},
    )
    d["output_contract"]["refusal_message"] = (
        "I can't answer that from the documents I have been given. Please contact the relevant team for a definitive answer.")
    validate_definition(d)
    return d
