# Walkthrough: how ForgeAI works and why (read before the interview)

The interviewers will ask you to explain and change this code. This file is the 20-minute version.

## The one-sentence idea
Build the loop a good GenAI engineer runs by hand (interview, draft, test, diagnose, fix, report) as code, and put
mechanical checks around every step where a small model could fool you.

## Data flow in 8 steps
1. `intake.py`: model proposes up to 5 questions (hard-capped by `qs[:5]`). Answers: file / CLI / simulated-from-profile /
   "assume default". Output `requirements.json`.
2. `groundability.py`: for each requested capability, BM25 pulls the 3 best passages and the model gives a verdict.
   **Key trick**: "supported" is only believed if its evidence quote is found in those passages (`contains_quote`).
3. `generator.py`: tools (each needs a verbatim quote from the brief), retrieval params from corpus size, system prompt =
   model-written persona + code-written policy block. Result: `agent_definition.json`.
4. `evalgen.py`: sample fact-dense chunks, ask the model for question + key facts + evidence quote, then **verify**
   (`_valid_case`). Out-of-scope questions are double-checked by a second model call. CSV cases need no model.
5. `judge.py`: `evaluate_case` runs deterministic checks first, then the LLM judge, which can only add failures.
   `calibrate_judge` plants known-good/bad answers to measure the judge.
6. `optimizer.py`: classify failures, apply one targeted fix per category, re-run, keep only if dev passes increase.
7. `report.py`: renders REPORT.md; holdout score first, with Wilson confidence intervals.
8. `runtime.py` + `chat.py`: the generic agent: retrieve, (tool call)*, answer, deterministic citation check, one repair turn.

## Questions you should be able to answer
- **Why a holdout split?** The optimizer reads dev failures and writes rules from them. Without a split, the score after
  optimising partly measures memorisation. Holdout is scored but never consulted.
- **How can the judge be wrong, and what did you do?** Position bias (pointwise scoring), self-preference (separate judge
  model, warning if equal), verbosity bias (claim-level scoring + padded-answer probe), plus number cross-checks and a
  self-test with planted wrong answers. If it fails the self-test, it is turned off.
- **Why BM25?** Deterministic and dependency-free; lets you tell "retrieval never found it" from "model ignored it".
  Weakness: synonyms. Next step: hybrid BM25 + embeddings, evaluated with the same eval set.
- **Why does an optimizer iteration get reverted?** Targeted fixes can hurt (a stricter prompt causes wrong refusals). The
  rule is: keep only if dev passes strictly increase.
- **What does the groundability guard prevent?** Building an agent that "answers" salary or live-data questions it has no
  source for. Gaps are written into the prompt, the must-refuse list and the eval set.
- **What would you do with another week?** Hybrid retrieval, OCR, concurrency in the eval loop, a web UI, and a hand-written
  baseline agent to measure where the factory beats or loses to a human.

## Places to make it your own (change at least a few, and be able to say why)
- Thresholds: judge reliability 0.75, coverage gate 0.25/0.35, dev/holdout 70/30, retrieval ladder in `_retrieval_fix`.
- `STYLES` in `generator.py` (prompt tournament candidates) and `FALLBACK_RULES` in `optimizer.py`.
- Eval quotas in `evalgen.QUOTAS`; additional failure categories (e.g. `format_error` separate from `prompt_defect`).
- New tool in `tools.py` (add a `ToolSpec` and a precondition).
- Read each `prompts/*.md` aloud; rewrite them in your own words and re-run to see what changes.

## Gotchas when running with a real model
- First run on a laptop model can take 30-60 minutes; use `--max-tokens` while experimenting.
- If JSON keeps failing, try a larger model for the generator role; `LLMError` fallbacks exist, but quality drops.
- Use a **different model** for `FORGE_JUDGE_MODEL`, otherwise REPORT.md will warn about self-preference.
- Read `REPORT.md` before the video. Do not hide failures: the assignment rewards an honest 78% over a suspicious 100%.
