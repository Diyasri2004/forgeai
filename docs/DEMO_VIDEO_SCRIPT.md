# Demo video script (target 6-7 minutes; limit is 3-8)

Record the screen with your terminal and VS Code open. Do the real runs BEFORE recording (they take a while) and
show the committed artifacts; only run the short commands live.

**0:00-0:45 Problem and idea**
- "This is ForgeAI: it takes a brief and a document folder and builds, tests, repairs and reports on an agent, unattended."
- Show the README diagram. Say: "Every stage runs on a small open model, so I built checks that distrust it."

**0:45-2:30 Demo 1 (HR) from the committed run** (`runs/hr_policy/`)
- `requirements.md`: scope/audience/tone, and the **known gaps**: "The brief asked for salary band and pension. The
  documents can't support that, so the guard flagged it and the agent was told to refuse."
- `groundability.json` verdicts. `agent_definition.json`: no tools attached, retrieval params with rationale.
- `eval_set.json`: types, dev/holdout split. `eval_generation_log.json`: rejected cases and why (verification at work).

**2:30-4:15 The loop and the honesty** (`REPORT.md`)
- Scorecard per iteration; one concrete change from `iteration_log.json` (what, why, which failures it fixed, reverted or kept).
- "Held-out score is the number to trust"; show the CI and the "what still fails" table.
- Judge self-test in section 7. Mention tournament winner.

**4:15-5:30 Demo 2 (ship spares)**
- Tools attached: csv_lookup, calculator, current_date; weather **rejected** because the brief gives no evidence for it.
- Brief asked for live port congestion and placing POs: both flagged unsupported.

**5:30-6:30 Live: the unseen-brief path**
- `python -m forgeai chat runs\ship_spares\agent_definition.json`: ask a lookup question, a calculation, a cross-document
  question (approval limit + supplier terms) and an out-of-scope question (shows refusal + sources + tool trace).
- If you have time: `python -m forgeai build ... --cases 20 --max-tokens 300000` on a tiny new folder to show it runs unattended.

**6:30-7:00 Limits and next steps**
- Regression mode: `runs/hr_policy_regression/REGRESSION.md`. Honest limits: lexical retrieval, ~30-case confidence
  intervals, no human-baseline or UI yet. Next: hybrid retrieval and concurrency.
