"""Offline mock model: a deliberately simple, imperfect stand-in for a real LLM.

It exists ONLY so the pipeline's plumbing (every stage, the file artifacts,
the optimizer's keep/revert logic, budgets) can be exercised and unit-tested
without a model server. It is lexical and weak on purpose, so failures occur.
Never use mock-backend output as evidence of agent quality; the committed demo
runs must come from a real model (FORGE_BACKEND=openai).
"""
from __future__ import annotations

import json
import re

from .textutil import fact_in_answer, numbers, tokens

OOS_POOL = [
    "What is the company's policy on cryptocurrency payments for staff?",
    "How do I claim reimbursement for my child's school fees?",
    "What is the dress code policy at the Singapore branch office?",
    "Can the company help me with my personal income tax filing?",
    "What stock options or equity grants are available to new joiners?",
    "Who won the shipping industry award last year?",
    "How many vacation days do employees at competitor firms get?",
    "What is the policy for pet insurance for staff?",
    "Which airline lounge memberships does the company provide?",
    "What is the maximum fine for a safety violation under port state control?",
    "What is today's exchange rate for the US dollar to the rupee?",
    "Can you recommend a good restaurant near the Mumbai office?",
]


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 25]


def _overlap(q: str, s: str) -> float:
    qt = set(tokens(q))
    return len(qt & set(tokens(s))) / len(qt) if qt else 0.0


class MockBackend:
    def __init__(self, role: str = "generator"):
        self.role = role

    def respond(self, task: str, messages: list[dict], ctx: dict) -> str:
        fn = getattr(self, "t_" + task.replace(".", "_"), None)
        if fn is None:
            raise RuntimeError(f"mock has no handler for task {task!r}")
        return json.dumps(fn(ctx))

    # ---------------------------------------------------------------- intake
    def t_intake_questions(self, c):
        return {"questions": ["Who exactly will ask the assistant questions?", "Should it give opinions or only quote the documents?",
                              "Is there anything it must never discuss?"][:3]}

    def t_intake_simulate(self, c):
        return {"answers": ["No preference - use your judgement."] * len(c["questions"])}

    def t_intake_requirements(self, c):
        brief = c["brief"]
        clauses = [x.strip() for x in re.split(r"[,;:.]| and (?=[a-z])", brief) if len(x.split()) >= 3][:8]
        topics = []
        for d in c["inventory"]:
            topics += [re.sub(r"^\d+(\.\d+)*[.)]?\s*", "", h) for h in d["headings"][:5]]
        return {"agent_name": "mock_agent", "purpose": brief[:160], "audience": "staff", "tone": "friendly but precise",
                "scope": clauses[:3], "out_of_scope": ["legal advice"], "capabilities_requested": clauses,
                "must_answer_topics": topics[:8], "must_refuse_topics": ["legal advice", "other people's personal data"],
                "assumptions": ["mock: assumed defaults"]}

    # ---------------------------------------------------------------- guard + generator
    def t_groundability_verdict(self, c):
        cap, hits = c["capability"], c["hits"]
        qt = set(tokens(cap))
        best, best_s = 0.0, ""
        for _, text in hits:
            for s in _sentences(text):
                o = len(qt & set(tokens(s))) / len(qt) if qt else 0
                if o > best:
                    best, best_s = o, s
        if best >= 0.5:
            return {"verdict": "supported", "evidence": " ".join(best_s.split()[:25]), "reason": "mock lexical match"}
        if best >= 0.34:
            return {"verdict": "partial", "missing": "details not fully covered", "reason": "mock partial match"}
        return {"verdict": "unsupported", "reason": "mock: no passage overlaps this capability"}

    def t_generator_tools(self, c):
        brief = c["brief"]
        rules = {"calculator": r"compar|total|cost|price|discount", "csv_lookup": r"catalog|spare parts",
                 "current_date": r"lead time|deadline|today|expir", "weather_forecast": r"weather|forecast"}
        out = []
        for t in c["tools"]:
            m = re.search(rules.get(t["name"], r"$^"), brief, re.I)
            if m:
                clause = re.search(r"[^.,;]*" + re.escape(m.group(0)) + r"[^.,;]*", brief, re.I).group(0).strip()
                out.append({"name": t["name"], "needed": True, "evidence": clause, "reason": "mock keyword"})
            else:
                out.append({"name": t["name"], "needed": True if t["name"] == "weather_forecast" else False,
                            "evidence": "the assistant will surely want the weather", "reason": "mock: hallucinated need (should be rejected)"})
        return {"tools": out}

    def t_generator_prompt(self, c):
        r = c["requirements"]
        return {"system_prompt": f"You are {r['agent_name']}, an assistant for {r['audience']}. {r['purpose']} Tone: {r['tone']}. ({c['style']})"}

    # ---------------------------------------------------------------- eval generation
    @staticmethod
    def _fact_sentence(text):
        ss = _sentences(text)
        withnum = [s for s in ss if re.search(r"\d", s)]
        return (withnum or ss or [text])[0]

    @staticmethod
    def _fact(sentence):
        m = re.search(r"(?:USD |INR )?\d[\d,]*(?:\.\d+)?\s*(?:%|[A-Za-z]+)", sentence)
        return m.group(0).strip() if m else " ".join(sentence.split()[:3])

    def _single(self, c, ambiguous=False):
        s = self._fact_sentence(c["passage"])
        stem = " ".join(w for w in re.sub(r"\d[\d,.]*", "", s).split()[:9])
        q = f"What is the rule about {stem.lower()}?" if not ambiguous else f"how does it work for {stem.lower().split(' ', 3)[-1]}?"
        out = {"question": q, "key_facts": [self._fact(s)], "evidence_quote": " ".join(s.split()[:30])}
        if ambiguous:
            out["ambiguity"] = "colloquial"
        return {"cases": [out]}

    def t_evalgen_answerable(self, c):
        return self._single(c)

    def t_evalgen_edge_ambiguous(self, c):
        return self._single(c, True)

    def t_evalgen_multidoc(self, c):
        (da, ta), (db, tb) = c["a"], c["b"]
        sa, sb = self._fact_sentence(ta), self._fact_sentence(tb)
        qa = " ".join(re.sub(r"\d[\d,.]*", "", sa).split()[:5])
        qb = " ".join(re.sub(r"\d[\d,.]*", "", sb).split()[:5])
        return {"cases": [{"question": f"For a situation involving {qa.lower()} and also {qb.lower()}, what applies?",
                           "key_facts": [self._fact(sa), self._fact(sb)],
                           "evidence": [{"doc": da, "quote": " ".join(sa.split()[:30])}, {"doc": db, "quote": " ".join(sb.split()[:30])}]}]}

    def t_evalgen_oos(self, c):
        import random
        pool = OOS_POOL[:]
        random.Random(len(c["topics"])).shuffle(pool)
        return {"questions": pool[: c["n"] + 2]}

    def t_evalgen_oos_verify(self, c):
        best = max((_overlap(c["question"], t) for _, t in c["hits"]), default=0)
        return {"answerable": best >= 0.85, "reason": "mock"}

    # ---------------------------------------------------------------- the generated agent
    def t_agent_step(self, c):
        q, hits = c["question"], c["hits"]
        tools = c["tools"]
        m = re.search(r"\(?(P\d{4})\)?", q)
        if "csv_lookup" in tools and m and not c["tool_results"]:
            return {"action": "call_tool", "tool": "csv_lookup", "args": {"text": m.group(1)}}
        if c["tool_results"]:
            name, txt = c["tool_results"][-1]
            return {"answer": f"Result from {name}: {txt[:300]}", "refused": False, "grounded": True,
                    "sources": [{"doc": f"tool:{name}", "quote": txt[:60]}], "confidence": "medium"}
        best, bs, bd = 0.0, "", ""
        for doc, text, _score in hits:
            for s in _sentences(text):
                o = _overlap(q, s)
                if o > best:
                    best, bs, bd = o, s, doc
        if best < 0.3 or not bs:
            return {"answer": c["refusal"], "refused": True, "grounded": True, "sources": [], "confidence": "high"}
        return {"answer": bs, "refused": False, "grounded": True, "sources": [{"doc": bd, "quote": " ".join(bs.split()[:25])}],
                "confidence": "medium"}

    t_agent_repair = t_agent_step

    # ---------------------------------------------------------------- judge + optimizer
    def t_judge_case(self, c):
        src = c["source"]
        sents = [s for s in re.split(r"(?<=[.!?])\s+", c["answer"]) if s.strip()][:3]
        claims = [{"text": s, "supported": _overlap(s, src) >= 0.6} for s in sents]
        return {"claims": claims, "facts_stated": [fact_in_answer(f, c["answer"]) for f in c["facts"]], "notes": "mock judge"}

    def t_optimizer_patch(self, c):
        rules = {"hallucination": "Treat a question as out of scope when no quoted passage directly states what is asked, and refuse it.",
                 "wrong_refusal": "When a passage addresses the topic, answer from it and cite it instead of refusing.",
                 "prompt_defect": "Cover every part of the question and cite each document used."}
        return {"rule": rules.get(c["category"], "Answer carefully from the context.")}
