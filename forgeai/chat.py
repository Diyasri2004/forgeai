"""Minimal generic chat runner: loads ANY produced agent_definition.json.

    python -m forgeai chat runs/hr_policy/agent_definition.json
    python -m forgeai chat runs/hr_policy/agent_definition.json --ask "How many sick days do I get?"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import Settings
from .llm import LLM
from .runtime import Agent


def run_chat(definition_path: str, ask: str | None = None, show_trace: bool = False) -> int:
    settings = Settings.from_env()
    agent = Agent.from_file(definition_path, LLM(settings))
    name = agent.d["name"]

    def show(res: dict) -> None:
        print(f"\n{name}> {res['answer']}")
        if res["sources"]:
            for s in res["sources"]:
                print(f"   [source] {s['doc']}: \"{s['quote'][:110]}\"")
        flags = []
        if res["refused"]:
            flags.append("refused")
        if not res["trace"].get("citations_verified", True):
            flags.append("citations NOT verified")
        if res["trace"]["tool_calls"]:
            flags.append("tools: " + ", ".join(t["tool"] for t in res["trace"]["tool_calls"]))
        print(f"   ({res['confidence']} confidence{'; ' + '; '.join(flags) if flags else ''})")
        if show_trace:
            print(json.dumps(res["trace"], indent=2)[:3000])

    if ask:
        show(agent.answer(ask))
        return 0
    print(f"{name} - {agent.d.get('description', '')}\n(type 'quit' to exit)")
    history: list[dict] = []
    while True:
        try:
            q = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q.lower() in {"quit", "exit", "q"}:
            return 0
        if not q:
            continue
        res = agent.answer(q, history)
        show(res)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": res["answer"]}]
