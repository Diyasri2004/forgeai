"""Prompt loader. All prompts that the factory uses live in forgeai/prompts/*.md.

Each file is `<system text>` + a line `---USER---` + `<user template>`; `{{name}}`
placeholders are filled by `render`. Keeping prompts as files (not string
literals) means they are committed, diffable, and copied into every run's
`prompts_used/` folder with a hash, which is the provenance the assignment asks
for ("commit the generation prompts").
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROMPT_DIR = Path(__file__).parent / "prompts"


def raw(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8")


def render(name: str, **vars) -> tuple[str, str]:
    text = raw(name)
    system, _, user = text.partition("---USER---")
    for k, v in vars.items():
        val = v if isinstance(v, str) else json.dumps(v, indent=1, ensure_ascii=False)
        system = system.replace("{{" + k + "}}", val)
        user = user.replace("{{" + k + "}}", val)
    return system.strip(), user.strip()


def prompt_hash(name: str) -> str:
    return hashlib.sha256(raw(name).encode()).hexdigest()[:12]


def all_prompt_names() -> list[str]:
    return sorted(p.stem for p in PROMPT_DIR.glob("*.md"))
