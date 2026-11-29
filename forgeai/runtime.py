"""Agent runtime: executes ANY produced definition (also used by the eval loop).

Per question the loop is  retrieve -> (plan -> act (tool) -> observe)* -> answer
-> check.  Tool calling is done with plain JSON actions instead of a vendor
function-calling API, so it works on any small open model and every step is
visible in the trace.

The CHECK step is deterministic: every cited quote must really occur in the
retrieved context or a tool result. A failed check triggers one repair turn;
if it still fails the result is flagged `citations_verified=False` and the
judge treats the answer as ungrounded.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import jsonschema

from .definition import FIELD_HELP, load_definition, render_system_prompt
from .docs import Doc, chunk_all, load_docs
from .llm import LLM, LLMError
from .retrieval import BM25Index
from .textutil import contains_quote, jaccard
from .tools import REGISTRY, run_tool


class Agent:
    def __init__(self, definition: dict, docs: list[Doc], llm: LLM):
        self.d = definition
        self.docs = docs
        self.llm = llm
        r = definition["retrieval"]
        self.index = BM25Index(chunk_all(docs, int(r["chunk_size"]), int(r["chunk_overlap"])))
        self.doc_ids = {d.id for d in docs}

    @classmethod
    def from_file(cls, path: str | Path, llm: LLM) -> "Agent":
        path = Path(path)
        d = load_definition(path)
        return cls(d, load_docs(path.parent / d["knowledge_base"]), llm)

    # ------------------------------------------------------------ prompts
    def _protocol(self) -> str:
        fields = "\n".join(f'  "{k}": {v}' for k, v in FIELD_HELP.items())
        s = ("\n\n## Response protocol (strict)\n"
             "Reply with ONE JSON object and nothing else.\n"
             "To give your final reply, use exactly these keys:\n{\n" + fields + "\n}\n"
             "Quotes in `sources` must be copied word-for-word from the CONTEXT or from a TOOL RESULT.\n"
             f"If you refuse, set refused=true, grounded=true, sources=[] and write the answer as: "
             f"\"{self.d['output_contract']['refusal_message']}\" (you may add one short helpful pointer).")
        if self.d["tools"]:
            lines = []
            for t in self.d["tools"]:
                spec = REGISTRY[t["name"]]
                lines.append(f"- {spec.name}({json.dumps(spec.args)}): {spec.description}")
            s += ("\n\n## Tools\nBefore the final reply you may call ONE tool per turn by replying with\n"
                  '{"action": "call_tool", "tool": "<name>", "args": {...}}\n'
                  "Tools you may call:\n" + "\n".join(lines) +
                  "\nCall a tool only when the CONTEXT alone is not enough (exact lookups, arithmetic, today's date). "
                  "Then wait for the TOOL RESULT. Never invent a tool result.")
        return s

    def _context_block(self, hits) -> str:
        cap = int(self.d["limits"].get("max_context_chars", 6000))
        out, used = [], 0
        for ch, _score in hits:
            block = f"[doc: {ch.doc} | section: {ch.section or '-'}]\n{ch.text}"
            if used + len(block) > cap and out:
                break
            out.append(block)
            used += len(block)
        return "\n\n".join(out) if out else "(no relevant passages found)"

    # ------------------------------------------------------------ main entry
    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        t0 = time.time()
        calls_before = len(self.llm.tracker.calls)
        tok_before = self.llm.tracker.total_tokens
        r = self.d["retrieval"]
        query = question
        if history and len(question.split()) < 6:  # short follow-up: borrow the last user turn
            last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
            query = f"{last_user} {question}"
        hits = self.index.search(query, int(r["top_k"]))
        trace = {"retrieved": [{"doc": c.doc, "chunk": c.id, "score": round(s, 3)} for c, s in hits],
                 "retrieved_text": [c.text for c, _ in hits], "tool_calls": [], "gated": False,
                 "repairs": 0, "steps": 0}

        # Optional retrieval gate (an optimizer lever against hallucination): if the best
        # passage barely overlaps the question and there are no tools, refuse without a model call.
        gate = float(r.get("min_term_coverage", 0.0))
        if gate > 0 and not self.d["tools"]:
            best = max((BM25Index.coverage(query, c) for c, _ in hits), default=0.0)
            if best < gate:
                trace["gated"] = True
                res = self._refusal("gate")
                return self._finish(res, trace, t0, calls_before, tok_before)

        messages = [{"role": "system", "content": render_system_prompt(self.d) + self._protocol()}]
        messages += (history or [])[-6:]
        messages.append({"role": "user", "content":
                         f"CONTEXT (retrieved from the knowledge base):\n{self._context_block(hits)}\n\nQUESTION: {question}"})
        max_steps = int(self.d["limits"].get("max_tool_steps", 3)) if self.d["tools"] else 0
        tool_texts: list[tuple[str, str]] = []   # (tool name, serialised result)
        final = None
        try:
            for step in range(max_steps + 2):
                trace["steps"] = step + 1
                msg = self.llm.chat_json(f"agent.step", messages[0]["content"], messages[-1]["content"],
                                         history=messages[1:-1], retries=2, temperature=0.1,
                                         ctx={"question": question, "hits": [(c.doc, c.text, s) for c, s in hits],
                                              "tools": [t["name"] for t in self.d["tools"]],
                                              "tool_results": tool_texts,
                                              "refusal": self.d["output_contract"]["refusal_message"],
                                              "docs": self.doc_ids})
                if msg.get("action") == "call_tool" and self.d["tools"]:
                    name = msg.get("tool", "")
                    if step >= max_steps or name not in {t["name"] for t in self.d["tools"]}:
                        note = ("Tool budget used up." if step >= max_steps else f"Tool {name!r} is not available.")
                        messages += [{"role": "assistant", "content": json.dumps(msg)[:800]},
                                     {"role": "user", "content": f"{note} Give your final JSON reply now."}]
                        continue
                    res = run_tool(name, msg.get("args") or {}, self.docs)
                    txt = json.dumps(res, ensure_ascii=False)[:2500]
                    trace["tool_calls"].append({"tool": name, "args": msg.get("args"), "ok": res["ok"], "result": txt[:600]})
                    tool_texts.append((name, txt))
                    messages += [{"role": "assistant", "content": json.dumps(msg)[:800]},
                                 {"role": "user", "content": f"TOOL RESULT ({name}): {txt}\n"
                                  "Continue: call another tool or give the final JSON reply."}]
                    continue
                final = msg
                break
        except LLMError as e:
            res = {"answer": f"[agent error: {e}]", "refused": False, "grounded": False,
                   "sources": [], "confidence": "low"}
            trace["format_error"] = str(e)
            return self._finish(res, trace, t0, calls_before, tok_before)

        if final is None:
            final = {"answer": "[agent did not produce a final answer]", "refused": False,
                     "grounded": False, "sources": [], "confidence": "low"}
            trace["format_error"] = "no final answer within step limit"

        final = self._normalise(final, trace)
        # ---- CHECK step: deterministic citation verification, one repair attempt
        ok, bad = self._verify_citations(final, trace, tool_texts)
        if not ok and not final["refused"]:
            trace["repairs"] += 1
            try:
                messages += [{"role": "assistant", "content": json.dumps(final)[:1200]},
                             {"role": "user", "content":
                              "CHECK FAILED: these quotes do not appear verbatim in the CONTEXT/TOOL RESULTS: "
                              f"{bad}. Fix the quotes (copy exact text) or, if the context cannot support the answer, "
                              "refuse. Reply with the final JSON object only."}]
                fixed = self.llm.chat_json("agent.repair", messages[0]["content"], messages[-1]["content"],
                                           history=messages[1:-1], retries=1, temperature=0.0,
                                           ctx={"question": question, "hits": [(c.doc, c.text, s) for c, s in hits],
                                                "tools": [], "tool_results": tool_texts, "repair": True,
                                                "refusal": self.d["output_contract"]["refusal_message"],
                                                "docs": self.doc_ids})
                final = self._normalise(fixed, trace)
                ok, bad = self._verify_citations(final, trace, tool_texts)
            except LLMError:
                pass
        trace["citations_verified"] = bool(ok)
        trace["unverified_quotes"] = bad
        return self._finish(final, trace, t0, calls_before, tok_before)

    # ------------------------------------------------------------ helpers
    def _refusal(self, why: str) -> dict:
        return {"answer": self.d["output_contract"]["refusal_message"], "refused": True,
                "grounded": True, "sources": [], "confidence": "high"}

    def _normalise(self, msg: dict, trace: dict) -> dict:
        out = {"answer": str(msg.get("answer", "")).strip(),
               "refused": bool(msg.get("refused", False)),
               "grounded": bool(msg.get("grounded", False)),
               "sources": [], "confidence": msg.get("confidence", "low")}
        for s in msg.get("sources") or []:
            if isinstance(s, dict) and "doc" in s:
                out["sources"].append({"doc": str(s["doc"]), "quote": str(s.get("quote", ""))})
        if out["confidence"] not in ("low", "medium", "high"):
            out["confidence"] = "low"
        try:
            jsonschema.validate(out, self.d["output_contract"]["json_schema"])
        except jsonschema.ValidationError as e:
            trace["format_error"] = e.message
            if not out["answer"]:
                out["answer"] = "[empty answer]"
        return out

    def _verify_citations(self, res: dict, trace: dict, tool_texts) -> tuple[bool, list[str]]:
        if res["refused"]:
            return True, []
        bad = []
        if not res["sources"]:
            return False, ["(no sources cited)"]
        corpus = " ".join(trace["retrieved_text"])
        tool_blob = " ".join(t for _, t in tool_texts)
        called = {n for n, _ in tool_texts}
        for s in res["sources"]:
            if s["doc"].startswith("tool:"):
                if s["doc"][5:] not in called:
                    bad.append(s["quote"] or s["doc"])
                continue
            q = s["quote"]
            if s["doc"] not in self.doc_ids or not (contains_quote(q, corpus) or contains_quote(q, tool_blob)):
                bad.append(q or s["doc"])
        return (not bad), bad

    def _finish(self, res: dict, trace: dict, t0: float, calls_before: int, tok_before: int) -> dict:
        trace.setdefault("citations_verified", True)
        trace.setdefault("unverified_quotes", [])
        res = dict(res)
        res["trace"] = trace
        res["usage"] = {"calls": len(self.llm.tracker.calls) - calls_before,
                        "tokens": self.llm.tracker.total_tokens - tok_before,
                        "latency_s": round(time.time() - t0, 2)}
        return res
