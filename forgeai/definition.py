"""The declarative agent definition: the single artifact the factory produces.

It is plain JSON on purpose: reviewable in a diff, loadable by the generic chat
runner, and editable by the optimizer one field at a time (targeted fixes, not
full regeneration). The system prompt is stored as `system_prompt` (base) +
`prompt_patches` (one entry per learned rule, each traceable to an iteration).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema

SCHEMA_VERSION = "1.0"

# What the generated agent must return on every turn.
OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["answer", "refused", "grounded", "sources", "confidence"],
    "properties": {
        "answer": {"type": "string", "minLength": 1},
        "refused": {"type": "boolean"},
        "grounded": {"type": "boolean"},
        "sources": {"type": "array", "items": {
            "type": "object", "required": ["doc", "quote"],
            "properties": {"doc": {"type": "string"}, "quote": {"type": "string"}}}},
        "confidence": {"enum": ["low", "medium", "high"]},
    },
}

FIELD_HELP = {
    "answer": "string: the reply to the user (plain, in the agreed tone)",
    "refused": "boolean: true if the documents/tools cannot support an answer and you are declining",
    "grounded": "boolean: true ONLY if every claim in the answer comes from the CONTEXT or TOOL RESULTS",
    "sources": "list of {\"doc\": <document id from the context header, or \"tool:<name>\">, \"quote\": <short verbatim text copied from the context or tool result, max 25 words>}. Empty list when refused.",
    "confidence": "\"low\" | \"medium\" | \"high\"",
}

DEFAULT_REFUSAL = ("I can't answer that from the documents I have been given. "
                   "Please contact the relevant team for a definitive answer.")

DEFAULT_RETRIEVAL = {"method": "bm25", "chunk_size": 800, "chunk_overlap": 120,
                     "top_k": 4, "min_term_coverage": 0.0}


def new_definition(**kw) -> dict:
    d = {
        "schema_version": SCHEMA_VERSION,
        "name": "agent",
        "description": "",
        "knowledge_base": "knowledge_base",      # folder, relative to this file
        "system_prompt": "",
        "prompt_patches": [],                   # [{id, category, rule, iteration}]
        "retrieval": dict(DEFAULT_RETRIEVAL),
        "tools": [],                            # [{name, reason, evidence}]
        "output_contract": {"json_schema": OUTPUT_SCHEMA, "field_help": FIELD_HELP,
                            "refusal_message": DEFAULT_REFUSAL},
        "limits": {"max_tool_steps": 3, "max_context_chars": 6000},
        "provenance": {},
    }
    d.update(kw)
    return d


def validate_definition(d: dict) -> None:
    """Raise ValueError if the definition is not runnable."""
    for k in ("name", "system_prompt", "retrieval", "tools", "output_contract", "limits", "knowledge_base"):
        if k not in d:
            raise ValueError(f"definition missing '{k}'")
    if not str(d["system_prompt"]).strip():
        raise ValueError("system_prompt is empty")
    r = d["retrieval"]
    if r.get("method") != "bm25":
        raise ValueError("only retrieval.method='bm25' is supported")
    if not (200 <= int(r["chunk_size"]) <= 4000):
        raise ValueError("retrieval.chunk_size out of range 200..4000")
    if not (0 <= int(r["chunk_overlap"]) < int(r["chunk_size"])):
        raise ValueError("retrieval.chunk_overlap must be < chunk_size")
    if not (1 <= int(r["top_k"]) <= 12):
        raise ValueError("retrieval.top_k out of range 1..12")
    if not (0.0 <= float(r.get("min_term_coverage", 0)) <= 1.0):
        raise ValueError("retrieval.min_term_coverage out of range 0..1")
    from .tools import REGISTRY
    for t in d["tools"]:
        if t["name"] not in REGISTRY:
            raise ValueError(f"unknown tool {t['name']!r}")
    jsonschema.Draft7Validator.check_schema(d["output_contract"]["json_schema"])


def render_system_prompt(d: dict) -> str:
    base = d["system_prompt"].strip()
    if d.get("prompt_patches"):
        base += "\n\n## Additional rules learned from testing\n" + "\n".join(
            f"- {p['rule'].strip()}" for p in d["prompt_patches"])
    return base


def save_definition(d: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")


def load_definition(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_definition(d)
    return d


def clone(d: dict) -> dict:
    return copy.deepcopy(d)
