"""CLI:  python -m forgeai build | chat | regress"""
from __future__ import annotations

import argparse
import sys

from .config import Settings
from .llm import Budget


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="forgeai", description="ForgeAI: the agent that builds agents")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="brief + documents -> tested agent + report (runs unattended)")
    b.add_argument("--brief", required=True, help="text file with the one-paragraph brief")
    b.add_argument("--docs", required=True, help="folder of documents (.pdf .txt .md .csv .docx)")
    b.add_argument("--out", required=True, help="run folder to write all artifacts into")
    b.add_argument("--answers", help="JSON list of answers to the intake questions (else interactive / assumed)")
    b.add_argument("--requester-profile", help="text file describing the requester; a model answers intake questions from it (unattended)")
    b.add_argument("--review", action="store_true", help="human checkpoint: approve/edit requirements before generation")
    b.add_argument("--cases", type=int, default=30, help="eval set size (min 20)")
    b.add_argument("--max-iter", type=int, default=3, help="max optimizer iterations (hard cap 3)")
    b.add_argument("--target", type=float, default=0.9, help="stop when dev pass rate reaches this")
    b.add_argument("--tournament", type=int, default=0, help="stretch: compare N candidate prompts (2-3)")
    b.add_argument("--max-tokens", type=int, help="budget: total tokens")
    b.add_argument("--max-seconds", type=float, help="budget: wall-clock seconds")
    b.add_argument("--max-calls", type=int, help="budget: LLM calls")
    b.add_argument("--seed", type=int, default=7)

    c = sub.add_parser("chat", help="chat with any produced agent_definition.json")
    c.add_argument("definition")
    c.add_argument("--ask", help="ask one question and exit")
    c.add_argument("--trace", action="store_true")

    r = sub.add_parser("regress", help="documents changed: regenerate and re-run the OLD eval set")
    r.add_argument("--run", required=True, help="existing run folder")
    r.add_argument("--docs", required=True, help="the changed document folder")
    r.add_argument("--out", required=True)

    a = p.parse_args(argv)
    if a.cmd == "build":
        from .factory import run_factory
        if a.cases < 20:
            p.error("--cases must be at least 20")
        run_factory(a.brief, a.docs, a.out, Settings.from_env(), answers_file=a.answers, requester_profile=a.requester_profile, review=a.review, n_cases=a.cases,
                    max_iter=a.max_iter, target=a.target, tournament=a.tournament, seed=a.seed,
                    budget=Budget(a.max_tokens, a.max_calls, a.max_seconds))
    elif a.cmd == "chat":
        from .chat import run_chat
        return run_chat(a.definition, a.ask, a.trace)
    elif a.cmd == "regress":
        from .factory import run_regression
        run_regression(a.run, a.docs, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
