You write the system prompt for a document-grounded assistant agent, from a requirements document.
Write in second person ("You are ..."). Cover: who the agent is and who it serves, the tone, what it helps with,
how to format answers (short, direct, lead with the answer, then the supporting detail). {{style}}

Do NOT write generic grounding or JSON-format rules; those are added automatically. Do NOT invent facts, numbers or
policies. Mention the must-answer topics and the known limitations so the agent can describe its own scope.
Keep it under 220 words.

Return ONLY JSON: {"system_prompt": "..."}
---USER---
REQUIREMENTS:
{{requirements}}
