import pytest

from dsagent.env import load_env
from dsagent.llm import (LLMCache, LLMClient, LLMUnavailable, ModelSpec, ReplayMiss, TransientError,
                         parse_chain)

from .fakes import ExplodingBackend, FatalError, RateLimited, ScriptedBackend

MSG = [{"role": "user", "content": "hi"}]


class FakeClock:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def client(backends, chain=("mistral", "gemini"), clock=None, **kw):
    clock = clock or FakeClock()
    return LLMClient([ModelSpec(p, "m") for p in chain], backends=backends, sleep=clock.sleep, clock=clock, **kw)


def test_parse_chain(monkeypatch):
    monkeypatch.delenv("DSAGENT_GEMINI_MODEL", raising=False)
    specs = parse_chain("mistral:mistral-large-latest, gemini")
    assert [str(s) for s in specs] == ["mistral:mistral-large-latest", "gemini:gemini-3.8-flash"]
    monkeypatch.setenv("DSAGENT_GEMINI_MODEL", "gemini-x")
    assert parse_chain("gemini")[0].model == "gemini-x"
    with pytest.raises(ValueError):
        parse_chain("openai")


def test_rate_limit_retries_then_succeeds():
    clock = FakeClock()
    b = ScriptedBackend([RateLimited("429", retry_after=7), "hello"])
    r = client({"mistral": b}, chain=("mistral",), clock=clock).chat(MSG)
    assert r.text == "hello" and r.provider == "mistral"
    assert 7 in clock.sleeps


def test_falls_back_to_next_provider_after_retries():
    a = ScriptedBackend([RateLimited("429")] * 4)
    b = ScriptedBackend(["from gemini"])
    r = client({"mistral": a, "gemini": b}, max_retries=3).chat(MSG)
    assert r.provider == "gemini" and r.text == "from gemini"
    assert len(a.calls) == 4  # 1 try + 3 retries
    assert r.errors and "mistral" in r.errors[0]


def test_fatal_error_skips_retries():
    a = ScriptedBackend([FatalError("bad key")])
    b = ScriptedBackend(["ok"])
    r = client({"mistral": a, "gemini": b}).chat(MSG)
    assert len(a.calls) == 1 and r.provider == "gemini"


def test_all_fail_raises():
    a = ScriptedBackend([TransientError("down")] * 10)
    with pytest.raises(LLMUnavailable, match="down"):
        client({"mistral": a}, chain=("mistral",), max_retries=2).chat(MSG)


def test_missing_key_falls_back(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    b = ScriptedBackend(["ok"])
    c = LLMClient([ModelSpec("mistral", "m"), ModelSpec("gemini", "m")], backends={"gemini": b})
    r = c.chat(MSG)
    assert r.provider == "gemini" and "MISTRAL_API_KEY" in r.errors[0]


def test_pacing_respects_min_interval():
    clock = FakeClock()
    c = client({"gemini": ScriptedBackend(["a", "b"])}, chain=("gemini",), clock=clock)
    c.chat(MSG)
    c.chat([{"role": "user", "content": "other"}])
    assert any(s == pytest.approx(12.5) for s in clock.sleeps)


def test_cache_auto_and_replay(tmp_path):
    cache = LLMCache(tmp_path / "c.sqlite")
    live = client({"mistral": ScriptedBackend(["recorded"])}, chain=("mistral",), cache=cache)
    assert live.chat(MSG).cached is False
    assert live.chat(MSG).cached is True  # same request -> cache hit, no second call
    assert live.live_calls == 1 and len(cache) == 1

    replay = client({"mistral": ExplodingBackend()}, chain=("mistral",), cache=cache, mode="replay")
    r = replay.chat(MSG)
    assert r.text == "recorded" and r.cached and replay.live_calls == 0
    with pytest.raises(ReplayMiss):
        replay.chat([{"role": "user", "content": "never seen"}])


def test_cache_key_depends_on_settings(tmp_path):
    cache = LLMCache(tmp_path / "c.sqlite")
    b = ScriptedBackend(["one", "two"])
    c = client({"mistral": b}, chain=("mistral",), cache=cache)
    c.chat(MSG, temperature=0.2)
    c.chat(MSG, temperature=0.7)
    assert len(b.calls) == 2


def test_load_env(tmp_path, monkeypatch):
    monkeypatch.delenv("DSA_TEST_A", raising=False)
    monkeypatch.setenv("DSA_TEST_B", "kept")
    (tmp_path / ".env").write_text('# comment\nDSA_TEST_A="quoted value"\nDSA_TEST_B=override\n\nnot a line\n')
    loaded = load_env(tmp_path / ".env")
    import os
    assert os.environ["DSA_TEST_A"] == "quoted value"
    assert os.environ["DSA_TEST_B"] == "kept"  # existing variables win
    assert loaded == ["DSA_TEST_A"]
    monkeypatch.delenv("DSA_TEST_A")


def test_provider_output_cap_applies_only_to_that_provider():
    seen = {}

    class Rec:
        def __init__(self, name):
            self.name = name

        def complete(self, model, messages, temperature, max_tokens):
            from dsagent.llm import Completion, RateLimited
            seen[self.name] = max_tokens
            if self.name == "groq":
                raise RateLimited("429")
            return Completion("ok", 1, 1)

    c = client({"groq": Rec("groq"), "mistral": Rec("mistral")}, chain=("groq", "mistral"), max_retries=0)
    c.chat(MSG, max_tokens=8000)
    assert seen == {"groq": 4000, "mistral": 8000}
