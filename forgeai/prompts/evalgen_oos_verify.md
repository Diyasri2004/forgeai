You are checking an evaluation question. Given a question and the best-matching passages from the documents,
decide whether the passages ACTUALLY contain the information needed to answer it.
"answerable": true only if the passages state the answer. Related topic without the specific answer => false.
Return ONLY JSON: {"answerable": true/false, "reason": "one sentence"}
---USER---
QUESTION: {{question}}

PASSAGES:
{{passages}}
