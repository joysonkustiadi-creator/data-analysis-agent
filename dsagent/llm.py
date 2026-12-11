"""LLM access for the agent: free-tier providers, fallback, rate limits, cache.

All three providers speak the OpenAI chat-completions format, so one small
client covers them; only the base URL, key and model differ.

    chain = parse_chain("mistral,gemini")      # try Mistral, fall back to Gemini
    llm = LLMClient(chain, cache=LLMCache("cache/llm_cache.sqlite"))
    reply = llm.chat(messages, purpose="propose")

Cache modes
  auto    use a cached reply when the exact same request was seen, else call
  replay  never call a provider; a cache miss is an error (free, deterministic)
  live    always call, but still record the reply

The cache key covers provider, model, messages and sampling settings, so a
replay reproduces a run exactly while costing zero quota.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

# ----------------------------------------------------------------------------- providers


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    base_url: str
    key_env: str
    default_model: str
    min_interval_s: float  # client-side pacing to stay under free-tier rate limits
    extra_params: dict = field(default_factory=dict)
    max_output_tokens: Optional[int] = None  # cap per request (Groq counts it against tokens/minute)

    @property
    def model_env(self) -> str:
        return f"DSAGENT_{self.name.upper()}_MODEL"

    def model(self) -> str:
        return os.environ.get(self.model_env) or self.default_model

    def api_key(self) -> Optional[str]:
        return os.environ.get(self.key_env) or None


PROVIDERS: dict[str, ProviderConfig] = {
    # Free "Experiment" plan: 1 request/second.
    "mistral": ProviderConfig("mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY",
                              "mistral-medium-latest", 1.2),
    # Free tier: 5 requests/minute on Flash. Low thinking keeps token use down.
    "gemini": ProviderConfig("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/",
                             "GEMINI_API_KEY", "gemini-3.8-flash", 12.5, {"reasoning_effort": "low"}),
    # Free plan: 30 requests/minute but only 8K tokens/minute on gpt-oss-120b.
    "groq": ProviderConfig("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY",
                           "openai/gpt-oss-120b", 2.1, max_output_tokens=4000),
}


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_chain(text: str) -> list[ModelSpec]:
    """``"mistral,gemini:gemini-3.8-flash"`` -> [ModelSpec, ModelSpec]."""
    specs = []
    for part in (p.strip() for p in text.split(",") if p.strip()):
        name, _, model = part.partition(":")
        if name not in PROVIDERS:
            raise ValueError(f"unknown provider {name!r}; choose from {sorted(PROVIDERS)}")
        specs.append(ModelSpec(name, model or PROVIDERS[name].model()))
    if not specs:
        raise ValueError("empty provider chain")
    return specs


# ----------------------------------------------------------------------------- errors


class LLMError(RuntimeError):
    pass


class RateLimited(LLMError):
    def __init__(self, msg: str, retry_after: Optional[float] = None):
        super().__init__(msg)
        self.retry_after = retry_after


class TransientError(LLMError):
    """Timeouts, connection problems, 5xx: worth retrying."""


class FatalError(LLMError):
    """Bad key, unknown model, bad request: retrying will not help."""


class ReplayMiss(LLMError):
    """Replay mode found no recorded reply for this request."""


class LLMUnavailable(LLMError):
    """Every provider in the chain failed."""


# ----------------------------------------------------------------------------- backends


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0


class Backend(Protocol):
    def complete(self, model: str, messages: list[dict], temperature: float, max_tokens: int) -> Completion: ...


class OpenAICompatBackend:
    """Calls one provider through the official ``openai`` package."""

    def __init__(self, cfg: ProviderConfig, api_key: Optional[str] = None, timeout_s: float = 180):
        key = api_key or cfg.api_key()
        if not key:
            raise FatalError(f"{cfg.key_env} is not set (add it to your .env file)")
        from openai import OpenAI  # imported lazily: only needed for live calls

        self.cfg = cfg
        self.client = OpenAI(api_key=key, base_url=cfg.base_url, max_retries=0, timeout=timeout_s)

    def complete(self, model, messages, temperature, max_tokens) -> Completion:
        import openai

        try:
            r = self.client.chat.completions.create(
                model=model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                extra_body=self.cfg.extra_params or None,  # provider-specific fields, any SDK version
            )
        except openai.RateLimitError as e:
            raise RateLimited(_err(e), _retry_after(e)) from e
        except (openai.APITimeoutError, openai.APIConnectionError, openai.InternalServerError) as e:
            raise TransientError(_err(e)) from e
        except openai.APIStatusError as e:
            if e.status_code in (408, 409, 425, 500, 502, 503, 504, 529):
                raise TransientError(_err(e)) from e
            raise FatalError(_err(e)) from e
        if not r.choices:
            raise TransientError("provider returned no choices")
        text = r.choices[0].message.content or ""
        if not text.strip():
            raise TransientError("provider returned an empty reply")
        u = r.usage
        return Completion(text, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0)

    def list_models(self) -> list[str]:
        return sorted(m.id for m in self.client.models.list())


def _err(e: Exception) -> str:
    return f"{type(e).__name__}: {str(e)[:400]}"


def _retry_after(e: Any) -> Optional[float]:
    try:
        v = e.response.headers.get("retry-after")
        return float(v) if v else None
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------- cache


class LLMCache:
    """SQLite store of request -> reply. Shared across runs."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, provider TEXT, model TEXT, "
                "request TEXT, response TEXT, input_tokens INT, output_tokens INT, created TEXT)"
            )

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=30)

    def get(self, key: str) -> Optional[Completion]:
        with self._conn() as c:
            row = c.execute("SELECT response, input_tokens, output_tokens FROM cache WHERE key=?", (key,)).fetchone()
        return Completion(*row) if row else None

    def put(self, key: str, spec: ModelSpec, request: dict, comp: Completion) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO cache VALUES (?,?,?,?,?,?,?,datetime('now'))",
                (key, spec.provider, spec.model, json.dumps(request), comp.text, comp.input_tokens, comp.output_tokens),
            )

    def __len__(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM cache").fetchone()[0]


def cache_key(spec: ModelSpec, messages: list[dict], temperature: float, max_tokens: int) -> str:
    payload = {"provider": spec.provider, "model": spec.model, "messages": messages,
               "temperature": temperature, "max_tokens": max_tokens}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


# ----------------------------------------------------------------------------- client


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    cached: bool
    input_tokens: int
    output_tokens: int
    latency_s: float
    key: str
    errors: list[str] = field(default_factory=list)  # failures before this reply


class LLMClient:
    def __init__(
        self,
        chain: list[ModelSpec],
        cache: Optional[LLMCache] = None,
        mode: str = "auto",
        backends: Optional[dict[str, Backend]] = None,
        max_retries: int = 3,
        max_wait_s: float = 65.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        on_call: Optional[Callable[[str, LLMResponse | None, Optional[str]], None]] = None,
    ):
        if mode not in ("auto", "replay", "live"):
            raise ValueError("mode must be auto, replay or live")
        if mode == "replay" and cache is None:
            raise ValueError("replay mode needs a cache")
        self.chain = chain
        self.cache = cache
        self.mode = mode
        self._backends: dict[str, Backend] = dict(backends or {})
        self.max_retries = max_retries
        self.max_wait_s = max_wait_s
        self.sleep = sleep
        self.clock = clock
        self.on_call = on_call
        self._last_call: dict[str, float] = {}
        self.live_calls = 0
        self.tokens_used = 0  # tokens of live (non-cached) calls

    def _backend(self, provider: str) -> Backend:
        if provider not in self._backends:
            self._backends[provider] = OpenAICompatBackend(PROVIDERS[provider])
        return self._backends[provider]

    def _pace(self, provider: str) -> None:
        cfg = PROVIDERS.get(provider)
        interval = cfg.min_interval_s if cfg else 0.0
        last = self._last_call.get(provider)
        if last is not None:
            wait = interval - (self.clock() - last)
            if wait > 0:
                self.sleep(wait)
        self._last_call[provider] = self.clock()

    def chat(
        self, messages: list[dict], purpose: str = "", temperature: float = 0.2, max_tokens: int = 8000
    ) -> LLMResponse:
        errors: list[str] = []
        requested = max_tokens
        for spec in self.chain:
            cfg = PROVIDERS.get(spec.provider)
            max_tokens = min(requested, cfg.max_output_tokens) if cfg and cfg.max_output_tokens else requested
            key = cache_key(spec, messages, temperature, max_tokens)
            if self.cache is not None and self.mode in ("auto", "replay"):
                hit = self.cache.get(key)
                if hit is not None:
                    resp = LLMResponse(hit.text, spec.provider, spec.model, True, hit.input_tokens,
                                       hit.output_tokens, 0.0, key, errors)
                    self._notify(purpose, resp, None)
                    return resp
            if self.mode == "replay":
                errors.append(f"{spec}: not in cache")
                continue
            try:
                comp, latency = self._call_with_retries(spec, messages, temperature, max_tokens)
            except LLMError as e:
                errors.append(f"{spec}: {e}")
                self._notify(purpose, None, f"{spec}: {e}")
                continue
            if self.cache is not None:
                self.cache.put(key, spec, {"messages": messages, "temperature": temperature,
                                           "max_tokens": max_tokens}, comp)
            self.live_calls += 1
            self.tokens_used += comp.input_tokens + comp.output_tokens
            resp = LLMResponse(comp.text, spec.provider, spec.model, False, comp.input_tokens,
                               comp.output_tokens, latency, key, errors)
            self._notify(purpose, resp, None)
            return resp
        if self.mode == "replay":
            raise ReplayMiss("no recorded reply for this request: " + "; ".join(errors))
        raise LLMUnavailable("all providers failed: " + " | ".join(errors))

    def _call_with_retries(self, spec, messages, temperature, max_tokens) -> tuple[Completion, float]:
        backend = self._backend(spec.provider)
        attempt = 0
        while True:
            self._pace(spec.provider)
            t0 = self.clock()
            try:
                return backend.complete(spec.model, messages, temperature, max_tokens), self.clock() - t0
            except FatalError:
                raise
            except (RateLimited, TransientError) as e:
                attempt += 1
                if attempt > self.max_retries:
                    raise
                wait = getattr(e, "retry_after", None) or min(2 ** attempt * 2.0, self.max_wait_s)
                self.sleep(min(wait, self.max_wait_s))

    def _notify(self, purpose: str, resp: Optional[LLMResponse], error: Optional[str]) -> None:
        if self.on_call:
            self.on_call(purpose, resp, error)
