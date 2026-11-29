You create evaluation questions for a document-grounded assistant. You are shown ONE passage from the requester's
documents. Write {{n}} realistic question(s) that an employee would actually type and that this passage answers.

For each question give:
- "question": natural phrasing, self-contained (no "according to the passage").
- "key_facts": 1-3 short facts (max 12 words each) that a correct answer must state. Copy numbers and terms
  EXACTLY from the passage.
- "evidence_quote": a verbatim quote (max 40 words) from the passage that contains those facts.

Return ONLY JSON: {"cases": [{"question": "...", "key_facts": ["..."], "evidence_quote": "..."}]}
---USER---
DOCUMENT: {{doc}}
PASSAGE:
{{passage}}
