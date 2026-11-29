# ForgeAI

ForgeAI builds document-grounded agents. You give it a short brief and a folder of documents. It interviews you, checks what the documents can actually support, generates an agent, writes its own tests, scores the agent, fixes the weak spots and writes an honest report. Everything runs on a small open model.

Built for the OceanAI Jr. Gen AI Engineer assignment. The assignment PDF is in `docs/assignment/`.

## Run it

```powershell
git clone https://github.com/Diyasri2004/forgeai.git
cd forgeai
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

Copy `.env.example` to `.env` and put in a model endpoint and key (any OpenAI-compatible API; I used Groq).

Build an agent from any brief and folder:

```powershell
python -m forgeai build --brief my_brief.txt --docs my_docs --out runs/my_run
python -m forgeai chat runs/my_run/agent_definition.json
```

Useful flags: `--requester-profile` (answers the intake questions unattended), `--cases`, `--max-iter`, `--tournament 3`, `--max-tokens`, `--review`. There is also `python -m forgeai regress` for when the documents change.

## What happens in a build

1. **Intake** asks at most 5 questions and writes the requirements.
2. **Groundability guard** checks every capability in the brief against the documents. Anything unsupported (e.g. salary band, live port data) goes into the agent's refuse list.
3. **Generator** writes the agent definition: prompt, retrieval settings and only the tools the brief needs.
4. **Eval generator** makes 20+ test cases from the documents and rejects bad ones (quote not in source, answer leaked in the question).
5. **Judge** scores each answer with deterministic checks plus an LLM judge, and first tests itself on planted good and bad answers.
6. **Optimizer** classifies failures, applies one targeted fix per category, re-runs, and keeps a change only if the dev score goes up. Max 3 iterations.
7. **Report** writes `REPORT.md` with the held-out score first.

The code for each step is in `forgeai/`; every prompt is a file in `forgeai/prompts/`. More detail is in `docs/DETAILED_NOTES.md`.

## My results

Both runs are committed in `runs/`.

- HR policy assistant: **[FILL IN: held-out pass rate, dev pass rate, what the optimizer changed]**
- Ship-spares assistant: **[FILL IN]**
- What still fails and why: **[FILL IN from the "What still fails" table in each REPORT.md, in your words]**

## Decisions I made

- **[FILL IN: why the optimizer uses a dev/holdout split]**
- **[FILL IN: why the judge is a different model, and what happened in its self-test]**
- **[FILL IN: one thing you changed yourself, and why]**

## Limits

Retrieval is BM25, so it misses synonyms. Generated tests are checked mechanically but a few can still be wrong. With about 24 cases the scores are noisy, so differences of one or two cases mean little. Scanned PDFs are not supported.

## AI assistance

I used Claude to help design and write parts of this code and to debug it. I ran the tests and both demo builds myself and reviewed the results. **[FILL IN: what you modified or wrote yourself]**
