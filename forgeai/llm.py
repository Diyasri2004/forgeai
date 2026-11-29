"""LLM access: an OpenAI-compatible client, usage/budget tracking, robust JSON.

Design notes
- Small open models are unreliable at JSON. `chat_json` therefore (1) asks for
  JSON mode, (2) extracts the first balanced JSON object from whatever came
  back, (3) validates required keys, (4) re-prompts with the exact error.
- Every call is labelled with a `task` so usage can be reported per stage.
- A shared `Tracker` enforces a token / call / wall-clock budget (stretch goal).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from .config import Settings


class BudgetExceeded(Exception):
    """Raised when the run's token / call / time budget is used up."""


class LLMError(Exception):
    pass


@dataclass
class Budget:
    max_tokens: int | None = None
    max_calls: int | None = None
    max_seconds: float | None = None


@dataclass
class Tracker:
    """Shared by every LLM object in a run; records usage and enforces Budget."""
    budget: Budget = field(default_factory=Budget)
    calls: list[dict] = field(default_factory=list)
    started: float = field(default_factory=time.time)

    @property
    def total_tokens(self) -> int:
        return sum(c["prompt_tokens"] + c["completion_tokens"] for c in self.calls)

    @property
    def elapsed(self) -> float:
        return time.time() - self.started

    def check(self) -> None:
        b = self.budget
        if b.max_tokens is not None and self.total_tokens >= b.max_tokens:
            raise BudgetExceeded(f"token budget {b.max_tokens} used up")
        if b.max_calls is not None and len(self.calls) >= b.max_calls:
            raise BudgetExceeded(f"call budget {b.max_calls} used up")
        if b.max_seconds is not None and self.elapsed >= b.max_seconds:
            raise BudgetExceeded(f"time budget {b.max_seconds}s used up")

    def record(self, **row: Any) -> None:
        self.calls.append(row)

    def snapshot(self) -> dict:
        return {"calls": len(self.calls), "tokens": self.total_tokens, "seconds": round(self.elapsed, 1)}

    def summary(self) -> dict:
        by_task: dict[str, dict] = {}
        for c in self.calls:
            t = by_task.setdefault(c["task"].split(".")[0], {"calls": 0, "tokens": 0, "latency_s": 0.0})
            t["calls"] += 1
            t["tokens"] += c["prompt_tokens"] + c["completion_tokens"]
            t["latency_s"] = round(t["latency_s"] + c["latency_s"], 2)
        return {"total": self.snapshot(), "by_stage": by_task}


def extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of model text (fences, chatter, etc.)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(text)):
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
            start = text.find(opener, start + 1)
    raise ValueError("no valid JSON found in model output")


class LLM:
    """One model role (generator or judge) talking to an OpenAI-compatible API."""

    def __init__(self, settings: Settings, tracker: Tracker | None = None, role: str = "generator"):
        self.settings = settings
        self.tracker = tracker or Tracker()
        self.role = role
        self.model = settings.judge_model if role == "judge" else settings.model
        self._mock = None
        if settings.backend == "mock":
            from .mock_llm import MockBackend
            self._mock = MockBackend(role=role)

    # ---- raw chat -------------------------------------------------------
    def chat(self, messages: list[dict], task: str, temperature: float = 0.2,
             json_mode: bool = False, max_tokens: int = 1200, ctx: dict | None = None) -> str:
        self.tracker.check()
        t0 = time.time()
        if self._mock is not None:
            text = self._mock.respond(task, messages, ctx or {})
            usage = {"prompt_tokens": sum(len(m["content"]) for m in messages) // 4,
                     "completion_tokens": len(text) // 4}
        else:
            text, usage = self._http_chat(messages, temperature, json_mode, max_tokens)
        self.tracker.record(task=task, role=self.role, model=self.model,
                            prompt_tokens=usage["prompt_tokens"],
                            completion_tokens=usage["completion_tokens"],
                            latency_s=round(time.time() - t0, 3))
        return text

    def _http_chat(self, messages, temperature, json_mode, max_tokens):
        s = self.settings
        body: dict[str, Any] = {"model": self.model, "messages": messages,
                                "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"  # reasoning models think for a long time by default; low = much faster
        headers = {"Authorization": f"Bearer {s.api_key}", "Content-Type": "application/json"}
        last = ""
        for attempt in range(s.max_retries):
            try:
                r = requests.post(f"{s.base_url}/chat/completions", json=body,
                                  headers=headers, timeout=s.timeout_s)
            except requests.RequestException as e:  # network hiccup
                last = str(e)
                time.sleep(min(2 ** attempt, 20))
                continue
            if r.status_code == 400 and json_mode and "response_format" in body:
                body.pop("response_format")  # server doesn't support JSON mode; fall back
                continue
            if r.status_code == 400 and "reasoning_effort" in body:
                body.pop("reasoning_effort")  # server does not accept it; retry without
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                wait = float(r.headers.get("retry-after", min(2 ** attempt * 2, 30)))
                last = f"HTTP {r.status_code}"
                time.sleep(min(wait, 60))
                continue
            if r.status_code != 200:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            data = r.json()
            text = data["choices"][0]["message"]["content"] or ""
            u = data.get("usage") or {}
            pt = u.get("prompt_tokens") or sum(len(m["content"]) for m in messages) // 4
            ct = u.get("completion_tokens") or len(text) // 4
            return text, {"prompt_tokens": pt, "completion_tokens": ct}
        raise LLMError(f"LLM unreachable after {s.max_retries} attempts: {last}")

    # ---- JSON chat ------------------------------------------------------
    def chat_json(self, task: str, system: str, user: str, required: list[str] | None = None,
                  retries: int = 2, temperature: float = 0.2, max_tokens: int = 1500,
                  ctx: dict | None = None, history: list[dict] | None = None) -> dict:
        """Ask for a JSON object; validate keys; re-prompt on failure."""
        messages = [{"role": "system", "content": system}] + (history or []) + [{"role": "user", "content": user}]
        last_err = ""
        for attempt in range(retries + 1):
            text = self.chat(messages, task, temperature=temperature, json_mode=True,
                             max_tokens=max_tokens, ctx=ctx)
            try:
                obj = extract_json(text)
                if not isinstance(obj, dict):
                    raise ValueError("top-level JSON must be an object")
                missing = [k for k in (required or []) if k not in obj]
                if missing:
                    raise ValueError(f"missing keys: {missing}")
                return obj
            except ValueError as e:
                last_err = str(e)
                messages = messages + [
                    {"role": "assistant", "content": text[:1500]},
                    {"role": "user", "content": f"That was not acceptable ({last_err}). "
                                                 "Reply again with ONLY one valid JSON object, no prose."}]
        raise LLMError(f"[{task}] could not get valid JSON: {last_err}")
