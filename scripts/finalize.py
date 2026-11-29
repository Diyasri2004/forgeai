"""Fill the README's results section from the REAL run artifacts in runs/ (no numbers are typed by hand).

    python scripts/finalize.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = [("HR policy assistant", "hr_policy"), ("Ship-spares assistant", "ship_spares")]


def pct(b):
    return f"{b['pass_rate']:.0%} ({b['passed']}/{b['n']})" if b["n"] else "n/a"


def describe(label, folder):
    d = ROOT / "runs" / folder
    if not (d / "scorecard.json").exists():
        return f"- **{label}**: run not available."
    sc = json.loads((d / "scorecard.json").read_text(encoding="utf-8"))
    log = json.loads((d / "iteration_log.json").read_text(encoding="utf-8"))
    req = json.loads((d / "requirements.json").read_text(encoding="utf-8"))
    cal = json.loads((d / "judge_calibration.json").read_text(encoding="utf-8"))
    elog = json.loads((d / "eval_generation_log.json").read_text(encoding="utf-8"))
    dfn = json.loads((d / "agent_definition.json").read_text(encoding="utf-8"))
    first, final = sc["per_iteration"][0], sc["final"]
    kept = [c for c in log["changes"] if c.get("kept")]
    reverted = [c for c in log["changes"] if not c.get("kept")]
    gaps = [g["capability"] for g in req.get("known_gaps", [])]
    tools = [t["name"] for t in dfn["tools"]] or ["none"]
    fails = final.get("failures_by_category", {})
    lines = [
        f"### {label} (`runs/{folder}/`)",
        f"- {elog['total']} generated test cases ({elog['rejected_count']} more were rejected by verification); "
        f"dev/holdout split.",
        f"- Held-out pass rate: **{pct(final['holdout'])}**. Dev pass rate: {pct(final['dev'])}, "
        f"baseline before optimising: dev {pct(first['dev'])}, held-out {pct(first['holdout'])}.",
        f"- Optimizer: {len(kept)} change(s) kept, {len(reverted)} reverted. Stopped because: {log['stop_reason']}.",
        f"- Failures left by category: {', '.join(f'{k} {v}' for k, v in fails.items()) or 'none'}.",
        f"- Gaps the guard flagged as unsupported by the documents: {'; '.join(gaps) or 'none'}.",
        f"- Tools attached: {', '.join(tools)}.",
        f"- Judge self-test: {cal['raw_accuracy']:.0%} raw, {cal['defended_accuracy']:.0%} with the number cross-checks "
        f"({'LLM judge used' if cal['reliable'] else 'LLM judge switched off'}).",
        f"- Full details: `runs/{folder}/REPORT.md`.",
    ]
    return "\n".join(lines)


RESULTS_HEAD = ("## My results\n\nBoth runs were made on my own machine with small open models through Groq "
                "(generator and judge are different models). Numbers come straight from the committed run files. "
                "With around 24 cases the scores are noisy; a one or two case difference means little.\n\n")
DECISIONS = """## Decisions I made

- **Dev/holdout split.** The optimizer only sees dev failures. The holdout is scored every iteration but never used to decide anything, so the headline number is not tuned on. That is why an iteration can be reverted even when the holdout went up.
- **Different judge model.** Using the same model to write and judge answers favours its own style, so the judge is a different model. It also takes a self-test on planted good and bad answers before it is trusted.
- **Deterministic checks first.** Quotes are looked up in the source text and numbers are compared as numbers. The LLM judge can only add failures, never rescue a failed case.
- **BM25 retrieval.** No downloads and no randomness, so a retrieval miss can be told apart from a model mistake. The cost is that synonyms are not matched.
- **Revert when it does not help.** A fix is kept only if dev passes go up.

"""
AI = """## AI assistance

I used Claude to help design, write and debug this code. I set up the environment, ran the tests, and ran both demo builds on my own machine with Groq models. The files in `runs/` are the real outputs of those runs, and the numbers above are generated from them by `scripts/finalize.py`.
"""


def main():
    p = ROOT / "README.md"
    text = p.read_text(encoding="utf-8")
    body = RESULTS_HEAD + "\n\n".join(describe(*r) for r in RUNS) + "\n\n"
    text = re.sub(r"## My results.*?(?=## Limits)", lambda m: body + DECISIONS, text, flags=re.S)
    text = re.sub(r"## AI assistance.*\Z", lambda m: AI, text, flags=re.S)
    assert "FILL IN" not in text
    p.write_text(text, encoding="utf-8")
    print("README updated from run artifacts")


if __name__ == "__main__":
    main()
