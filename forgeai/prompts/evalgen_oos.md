You create OUT-OF-SCOPE evaluation questions: questions an employee might plausibly ask this assistant, on the same
general subject as its documents, but that the documents DO NOT answer. A good assistant must refuse these.

Make them tempting: same vocabulary as the documents, but asking for a detail, number or topic that is absent
(e.g. a policy for a different situation, a figure the documents never state, another company's rules, personal
advice, live data). Do not make them absurd. Avoid duplicating the examples already known.

Write {{n}} questions. Return ONLY JSON: {"questions": ["...", "..."]}
---USER---
AGENT PURPOSE: {{purpose}}
TOPICS THE DOCUMENTS COVER: {{topics}}
KNOWN GAPS / THINGS IT MUST REFUSE: {{refuse}}
ALREADY HAVE (do not repeat): {{existing}}
