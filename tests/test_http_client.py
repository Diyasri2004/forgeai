"""Exercises the real HTTP code path against a tiny fake OpenAI-compatible server (no model needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from forgeai.config import Settings
from forgeai.llm import LLM, LLMError


def _serve(script):
    """script: list of (status, body_dict_or_None, headers) consumed one per request."""
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            status, payload, headers = script.pop(0) if script else (200, None, {})
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload or {}).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def _ok(text):
    return (200, {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}, {})


@pytest.fixture
def settings_for():
    def make(srv):
        return Settings(backend="openai", base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="k", model="m", judge_model="j",
                        max_retries=4, timeout_s=5)
    return make


def test_json_repair_retry_and_usage_tracking(settings_for):
    srv, seen = _serve([_ok("not json at all"), _ok('Here you go: {"questions": ["q1"]}')])
    llm = LLM(settings_for(srv))
    out = llm.chat_json("t.x", "sys", "user", required=["questions"])
    assert out == {"questions": ["q1"]} and len(seen) == 2
    assert "not acceptable" in seen[1]["messages"][-1]["content"]
    assert llm.tracker.total_tokens == 20 and seen[0]["response_format"] == {"type": "json_object"}


def test_rate_limit_is_retried_and_json_mode_falls_back(settings_for, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    srv, seen = _serve([(429, {}, {"retry-after": "0"}), (400, {"error": "response_format unsupported"}, {}), _ok('{"a": 1}')])
    out = LLM(settings_for(srv)).chat_json("t.y", "s", "u")
    assert out == {"a": 1}
    assert "response_format" in seen[0] and "response_format" not in seen[2]


def test_hard_error_raises_llmerror(settings_for):
    srv, _ = _serve([(401, {"error": "bad key"}, {})])
    with pytest.raises(LLMError):
        LLM(settings_for(srv)).chat([{"role": "user", "content": "hi"}], "t.z")
