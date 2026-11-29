You create EDGE-CASE evaluation questions: ambiguous or vaguely phrased questions that a document-grounded assistant
must still answer correctly from ONE passage. Examples of ambiguity: pronouns without referents, missing
unit/category ("how long do I get?"), colloquial wording, typos, an assumed context that is implied by the passage.

From the passage below write {{n}} such question(s). The correct answer must still be stated in the passage.
For each: "question" (deliberately imprecise or colloquial), "key_facts" (1-3 short facts, copied exactly),
"evidence_quote" (verbatim, max 40 words), "ambiguity" (what makes it hard).

Return ONLY JSON: {"cases": [{"question": "...", "key_facts": ["..."], "evidence_quote": "...", "ambiguity": "..."}]}
---USER---
DOCUMENT: {{doc}}
PASSAGE:
{{passage}}
