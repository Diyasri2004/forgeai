You create MULTI-DOCUMENT evaluation questions. You are shown two passages from two DIFFERENT documents.
Write {{n}} realistic question(s) whose complete answer needs a fact from EACH passage (e.g. a scenario that touches
both policies). If the passages are unrelated and no natural question needs both, return {"cases": []}.

For each: "question", "key_facts" (2-4 short facts, at least one from each passage, copied exactly),
"evidence": [{"doc": "<doc id of passage A>", "quote": "<verbatim, max 40 words>"}, {"doc": "<doc id of passage B>", "quote": "..."}].

Return ONLY JSON: {"cases": [{"question": "...", "key_facts": ["..."], "evidence": [{"doc": "...", "quote": "..."}, {"doc": "...", "quote": "..."}]}]}
---USER---
PASSAGE A (document: {{doc_a}}):
{{passage_a}}

PASSAGE B (document: {{doc_b}}):
{{passage_b}}
