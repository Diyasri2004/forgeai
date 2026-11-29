# ForgeAI: the agent that builds agents

ForgeAI takes a **one-paragraph brief** and a **folder of documents** and, unattended, produces a **working,
tested, document-grounded agent** together with the evidence for how good it is: a generated evaluation set,
per-iteration scorecards, a change log and an honest report that says what still fails and why.

It is not a chatbot. It is the machine that builds the chatbot, tests it like a QA engineer, repairs it, and
refuses to over-claim. Every stage runs on a small, imperfect open model, so the design assumes the model will
sometimes be wrong and builds mechanical checks around it.

```mermaid
flowchart LR
  B[brief + docs] --> I[1 Intake interviewer<br/>max 5 questions]
  I --> G[2 Groundability guard<br/>flags what docs can't support]
  G --> H{{human checkpoint<br/>optional}}
  H --> A[3 Agent generator<br/>prompt, retrieval, tools, contract]
  A --> E[4 Eval generator<br/>verified, dev/holdout split]
  E --> J[5 Judge<br/>deterministic + defended LLM]
  J --> O[6 Critic-optimizer<br/>classify, targeted fix, re-run, max 3x]
  O --> R[7 Honest report]
  O --> D[(agent_definition.json)]
  D --> C[8 Generic chat runner]
```

## Requirement coverage

| # | Requirement | Where | How it is met |
|---|---|---|---|
| 1 | Intake interviewer | `forgeai/intake.py`, `prompts/intake_*.md` | Reads brief + document inventory, asks **at most 5** questions (hard-capped in code), answers come from a file, a live CLI dialogue, a clearly-labelled simulated requester (`--requester-profile`), or recorded assumptions when unattended. Writes `requirements.json/.md` (scope, audience, tone, must-answer, must-refuse). |
| 2 | Groundability guard | `forgeai/groundability.py` | Every capability the brief asks for gets a verdict: supported / tool / partial / unsupported. "Supported" needs a **verbatim evidence quote that is mechanically verified** in the documents, low lexical overlap is downgraded, tool claims must name a real tool. Gaps go into the requirements, the agent's must-refuse list and the eval set. |
| 3 | Agent generator | `forgeai/generator.py`, `definition.py` | Declarative JSON: system prompt, retrieval parameters (derived from corpus statistics, with a logged rationale), tools, output contract. Persona text is model-written; **grounding/refusal rules are a deterministic block**, so a weak model cannot omit them. Tools need a **verbatim quote from the brief** or they are rejected. |
| 4 | Eval generator | `forgeai/evalgen.py`, `prompts/evalgen_*.md` | >= 20 generated cases: answerable (key facts + source doc + quote), out-of-scope (must refuse), edge (ambiguous phrasing, multi-document). Every LLM-written case is verified (quote in source, key facts supported by the quote, no answer leakage, out-of-scope confirmed unanswerable by a second call, near-duplicates dropped). CSV/calculator cases are built from table rows with no model. Prompts are committed (and copied into each run's `prompts_used/`). |
| 5 | Judge | `forgeai/judge.py`, `prompts/judge.md` | Deterministic checks (refusal, key facts with strict number matching, expected citations, citation quotes verified in context) + an LLM judge that can only **add** failures. Defences for position, self-preference and verbosity bias are listed in the module docstring, and a **self-test with planted good/bad answers** measures the judge's own accuracy; if it is below 75% the LLM part is switched off. |
| 6 | Critic-optimizer | `forgeai/optimizer.py` | Run evals, classify every failure (`retrieval_miss` / `prompt_defect` / `hallucination` / `wrong_refusal`), apply one **targeted** fix per category, re-run. Max 3 iterations. Every change is logged with what/why/which failures it targeted/fixed/broke and score before/after. Kept only if dev passes strictly increase, otherwise reverted. |
| 7 | Honest reporting | `forgeai/report.py` | `REPORT.md`: held-out score first with 95% confidence intervals, baseline vs final, per-iteration scorecard, remaining failures with reasons, judge reliability, eval-set verification stats, cost. It warns when dev beats holdout by > 15 points. |
| 8 | Runnable product | `forgeai/chat.py`, `runtime.py` | `python -m forgeai chat <agent_definition.json>` loads **any** produced definition (CLI chat with sources and tool trace). |
| 9 | Two full demonstrations | `demos/`, `runs/`, `scripts/run_demos.*` | HR policy (3 PDFs) and ship-spares procurement (CSV + 2 supplier PDFs + guidelines). Both briefs deliberately ask for something the documents cannot support. Complete artifacts are committed in `runs/`. |

**Tool registry** (`forgeai/tools.py`): `csv_lookup`, `calculator` (AST-whitelisted, no `eval`), `current_date`,
`weather_forecast` (keyless Open-Meteo). The factory attaches only what the brief needs: the HR agent gets none, the
procurement agent gets `csv_lookup`, `calculator`, `current_date`, never weather.

**Stretch goals implemented**: prompt tournament (`--tournament 3`), budget enforcement with early stopping
(`--max-tokens/--max-calls/--max-seconds`), human checkpoint (`--review`), regression mode (`python -m forgeai regress`).
Not implemented: factory-vs-human baseline, web UI / hosting.

## Quick start (Windows PowerShell)

```powershell
git clone <this repo>; cd forgeai
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env        # then edit .env (see below)
python -m pytest -q                # offline tests, no model needed
```

Pick a model (any OpenAI-compatible endpoint). Local and free:

```powershell
ollama pull llama3.1:8b
ollama pull qwen2.5:7b             # judge: different model family on purpose
```

or Groq's free tier: put the key in `.env` (the commented block in `.env.example`). ForgeAI backs off on rate limits.

Run everything the assignment asks for:

```powershell
.\scripts\run_demos.ps1
```

Or one build, on any brief and folder (this is the command for an unseen brief at the review):

```powershell
python -m forgeai build --brief my_brief.txt --docs my_docs_folder --out runs\my_run
python -m forgeai chat runs\my_run\agent_definition.json
```

Useful flags: `--requester-profile file.txt` (unattended intake), `--answers answers.json`, `--review` (human
approval of the requirements), `--tournament 3`, `--max-tokens 1500000`, `--cases 30`, `--max-iter 3`, `--target 0.9`.

## What a run contains

```
runs/<name>/
  brief.txt, knowledge_base/          the inputs, copied so the run is self-contained
  requirements.json / .md             stage 1 + 2 output (with known_gaps / caveats)
  groundability.json                  per-capability verdicts and evidence
  agent_definition.v0.json            as generated
  agent_definition.json               after optimisation  <- load this in the chat runner
  eval_set.json                       generated cases (dev/holdout split)
  eval_generation_log.json            prompt hashes, seed, every rejected case and why
  judge_calibration.json              the judge's self-test on planted answers
  iterations/iter_NN_scorecard.json   scorecard + changes per iteration;  final_results.json = every case verdict
  iteration_log.json                  full change log (what, why, targeted/fixed/regressed, kept/reverted)
  scorecard.json, usage.json          numbers, tokens, latency per stage
  prompts_used/                       the exact prompt files used
  REPORT.md                           the honest quality report
```

## Design decisions and trade-offs

- **Distrust the pipeline.** Anything a small model asserts is checked by code where possible: quotes are looked up in the
  source text, numbers are compared numerically, tool needs must quote the brief, generated tests must pass verification.
- **Dev/holdout split.** The optimizer may only look at dev failures; the holdout is scored every iteration but never used to
  decide anything, so the headline number is not tuned on. Patch rules may not contain numbers/facts from the eval set.
- **Conservative judge.** Deterministic checks decide; the LLM judge can only add failures. If it fails its own self-test it is
  turned off and the report says so.
- **BM25, not embeddings.** No downloads, deterministic, and retrieval misses are separable from model errors. Cost: no
  synonym matching (shows up as `retrieval_miss`).
- **Plain-JSON tool calling** instead of a vendor function-calling API: works on any small model and every step is traceable.
- **Targeted fixes, not regeneration.** Retrieval params for retrieval misses, one prompt rule per other category, a
  deterministic retrieval gate for out-of-scope hallucination. Reverted when they do not help.

## Known limitations (also stated in every REPORT.md)

- Generated tests are verified mechanically but a few can still be flawed; with ~30 cases the confidence intervals are wide.
- Fact matching is lexical, so a correct paraphrase can occasionally be marked wrong.
- Retrieval is lexical (BM25). Scanned PDFs without a text layer are not supported (no OCR).
- The `mock` backend (`FORGE_BACKEND=mock`) exists only to test the plumbing offline; never commit its output as a demo.

## Tests

`python -m pytest -q` (34 tests, no model required): text/quote/number matching, BM25, the real HTTP client against a fake OpenAI-compatible server (retries, JSON-mode fallback), CSV and calculator tools
(including injection attempts), definition validation, judge verdict categories, budget enforcement, and offline
end-to-end runs of both briefs including malformed-model-output resilience, regression mode, tournament and a check
that no prompt is rendered with an unfilled placeholder.

## Repository map

`forgeai/` library · `forgeai/prompts/` every prompt the factory uses · `demos/` briefs, requester profiles, documents ·
`data_synthesis/` how the fictional documents were produced · `runs/` committed evidence · `tests/` · `scripts/` · `docs/`
