"""The real OpenAI-compatible backend, against a local fake server (no internet, no keys)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dsagent.llm import FatalError, OpenAICompatBackend, ProviderConfig, RateLimited


class Handler(BaseHTTPRequestHandler):
    script: list = []
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        status, payload, headers = Handler.script.pop(0)
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _completion(text):
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}}


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Handler.script, Handler.seen = [], []
    cfg = ProviderConfig("fake", f"http://127.0.0.1:{srv.server_port}/v1", "FAKE_KEY", "m", 0.0,
                         {"reasoning_effort": "low"})
    yield cfg
    srv.shutdown()


def test_success_request_and_usage(server):
    Handler.script = [(200, _completion("OK"), {})]
    c = OpenAICompatBackend(server, api_key="sk-test").complete("model-x", [{"role": "user", "content": "hi"}], 0.2, 50)
    assert (c.text, c.input_tokens, c.output_tokens) == ("OK", 11, 3)
    req = Handler.seen[0]
    assert req["path"] == "/v1/chat/completions" and req["auth"] == "Bearer sk-test"
    assert req["body"]["model"] == "model-x" and req["body"]["max_tokens"] == 50
    assert req["body"]["reasoning_effort"] == "low"  # provider-specific extra parameter is sent


def test_429_maps_to_rate_limited_with_retry_after(server):
    Handler.script = [(429, {"error": {"message": "slow down"}}, {"Retry-After": "7"})]
    with pytest.raises(RateLimited) as e:
        OpenAICompatBackend(server, api_key="k").complete("m", [{"role": "user", "content": "hi"}], 0.2, 50)
    assert e.value.retry_after == 7.0


def test_401_is_fatal(server):
    Handler.script = [(401, {"error": {"message": "invalid key"}}, {})]
    with pytest.raises(FatalError, match="invalid key"):
        OpenAICompatBackend(server, api_key="bad").complete("m", [{"role": "user", "content": "hi"}], 0.2, 50)


def test_missing_key_is_fatal(monkeypatch, server):
    monkeypatch.delenv("FAKE_KEY", raising=False)
    with pytest.raises(FatalError, match="FAKE_KEY"):
        OpenAICompatBackend(server)
