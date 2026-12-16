"""The improve loop: the LLM proposes, the harness judges.

    idea -> static check -> sandboxed CV -> paired comparison -> keep or revert

Budgets (all hard limits):
  max_evals     sandbox evaluations of LLM code (repairs count too)
  max_repairs   fix attempts per idea after a crash or a rejected answer
  patience      stop after this many ideas in a row without improvement
  time_limit_s  wall-clock limit for the whole loop
  max_tokens    live (non-cached) LLM tokens for the whole loop

LLM-written code only ever runs in the Docker sandbox, unless a test
explicitly opts in to the local executor.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

from .baselines import run_baselines
from .compare import decide
from .config import DEFAULT_ALPHA
from .evaluate import EvalResult, evaluate_cv
from .executors import Executor
from .llm import LLMClient, LLMError, LLMResponse, ReplayMiss
from .metrics import get_metric
from .profile import describe
from .eda import load_eda, run_eda
from .prompts import (PLAN_SYSTEM, analysis_section, duplicate_message, plan_directive, plan_message,
                      propose_message,
                      rejection_message, repair_message, system_prompt)
from .proposal import Proposal, ensure_non_tree_early, parse_plan, parse_reply
from .store import RunStore


@dataclass
class AgentConfig:
    max_evals: int = 10
    max_repairs: int = 2
    patience: int = 3
    time_limit_s: float = 1800
    max_tokens: int = 400_000
    eval_timeout_s: int = 300
    alpha: float = DEFAULT_ALPHA  # keep only if the corrected paired t-test gives p < alpha
    temperature: float = 0.2
    max_output_tokens: int = 8000
    eda: bool = True    # run the automatic data checks before the loop
    plan: bool = True   # one LLM call that reads the checks and ranks ideas
    follow_plan: bool = True   # work through the plan's ideas in order before free choice


@dataclass
class AgentSummary:
    stop_reason: str
    ideas: int = 0
    evals_used: int = 0
    kept: int = 0
    start_label: str = ""
    start_mean: Optional[float] = None
    best_label: str = ""
    best_mean: Optional[float] = None
    llm_live_calls: int = 0
    llm_tokens: int = 0
    elapsed_s: float = 0.0
    log: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class _Stop(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Agent:
    def __init__(
        self,
        store: RunStore,
        llm: LLMClient,
        executor: Executor,
        config: Optional[AgentConfig] = None,
        log: Callable[[str], None] = print,
        allow_unsafe_local: bool = False,
    ):
        if not getattr(executor, "is_sandbox", False) and not allow_unsafe_local:
            raise ValueError("LLM-written code must run in the Docker sandbox (executor='docker')")
        self.store = store
        self.llm = llm
        self.executor = executor
        self.cfg = config or AgentConfig()
        self._log = log
        self.metric = get_metric(store.spec.metric)
        self.t0 = time.monotonic()
        # the client may be shared across runs (the benchmark does this): count this run only
        self._calls0, self._tokens0 = llm.live_calls, llm.tokens_used
        self.evals_used = 0
        self.iteration = 0
        self.summary = AgentSummary(stop_reason="")
        self.plan_idx: Optional[int] = None
        self.tried_hashes: set[str] = set()

    # -- small helpers ---------------------------------------------------------------
    def log(self, msg: str) -> None:
        self.summary.log.append(msg)
        self._log(msg)

    def _check_limits(self) -> None:
        if time.monotonic() - self.t0 > self.cfg.time_limit_s:
            raise _Stop("time_limit")
        if self.llm.tokens_used - self._tokens0 > self.cfg.max_tokens:
            raise _Stop("token_budget")

    def _chat(self, messages: list[dict], purpose: str) -> LLMResponse:
        self._check_limits()
        try:
            resp = self.llm.chat(messages, purpose=purpose, temperature=self.cfg.temperature,
                                 max_tokens=self.cfg.max_output_tokens)
        except ReplayMiss as e:
            self.store.insert("llm_calls", purpose=purpose, iteration=self.iteration, error=str(e)[:1000])
            raise _Stop("replay_miss") from e
        except LLMError as e:
            self.store.insert("llm_calls", purpose=purpose, iteration=self.iteration, error=str(e)[:1000])
            raise _Stop("llm_unavailable") from e
        for err in resp.errors:
            self.store.insert("llm_calls", purpose=purpose, iteration=self.iteration, error=err[:1000])
        self.store.insert("llm_calls", purpose=purpose, iteration=self.iteration, provider=resp.provider,
                          model=resp.model, cache_key=resp.key, cached=int(resp.cached),
                          input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
                          latency_s=round(resp.latency_s, 2))
        return resp

    def _record(self, attempt: int, kind: str, p: Proposal, resp: LLMResponse,
                result: Optional[EvalResult] = None, decision: str = "", reason: str = "",
                mean_delta: Optional[float] = None, p_value: Optional[float] = None) -> None:
        self.store.insert(
            "iterations", iteration=self.iteration, attempt=attempt, kind=kind,
            hypothesis=p.hypothesis, rationale=p.rationale, code=p.code,
            eval_id=result.eval_id if result else None,
            status=result.status if result else "rejected",
            mean=result.mean if result else None, std=result.std if result else None,
            fold_scores=result.fold_scores if result else None,
            decision=decision, reason=reason[:2000], mean_delta=mean_delta, p_value=p_value,
            provider=resp.provider, model=resp.model,
        )

    # -- prompt context ------------------------------------------------------------------
    def _baselines_text(self) -> str:
        lines = []
        for e in self.store.read_log():
            if e["event"] == "eval_cv" and str(e.get("label", "")).startswith("baseline_") and e["status"] == "ok":
                lines.append(f"- {e['label'].removeprefix('baseline_')}: {e['mean']:.4f} ± {e['std']:.4f}")
        return "\n".join(dict.fromkeys(lines)) or "- (none)"

    def _history_text(self, limit: int = 15) -> str:
        last: dict[int, dict] = {}
        for row in self.store.rows("iterations"):
            last[row["iteration"]] = row  # the final attempt of each idea
        lines = []
        for it, row in sorted(last.items())[-limit:]:
            hyp = (row["hypothesis"] or "(no hypothesis)")[:180]
            if row["decision"] in ("keep", "revert"):
                outcome = f"{row['decision'].upper()} - {row['mean']:.4f}; {row['reason']}"
            elif row["status"] == "rejected":
                outcome = f"NOT RUN - {row['reason'][:150]}"
            else:
                outcome = f"FAILED ({row['status']}) - {row['reason'][:150]}"
            lines.append(f"{it}. {hyp}\n   -> {outcome}")
        return "\n".join(lines)

    def _messages(self) -> list[dict]:
        best, path = self.store.get_best()
        spec = self.store.spec
        n_rows = len(self.store.plan.dev_idx)
        system = system_prompt(spec.task_type, self.metric.needs_proba, self.store.plan.n_fits,
                               n_rows, self.cfg.eval_timeout_s, self.store.state.get("sandbox_versions"))
        keep_rule = (f"Every candidate is scored on the same {self.store.plan.describe()}. A change is kept "
                     f"only if it improves the mean {self.metric.name} AND a corrected paired t-test across the "
                     f"folds gives p < {self.cfg.alpha:g}; small, noise-level gains are reverted, so prefer "
                     f"changes with a clear expected effect.")
        eda = load_eda(self.store) if self.cfg.eda else None
        plan = self.store.state.get("plan") or {}
        analysis = analysis_section(eda.prompt_text() if eda else None, plan.get("ideas"))
        directive = "Propose the next experiment."
        if self.plan_idx is not None:
            directive = plan_directive(self.plan_idx + 1, plan["ideas"][self.plan_idx])
        user = propose_message(
            describe(self.store), analysis, best.label,
            best.summary() + "\nfold scores: " + "  ".join(f"{x:.4f}" for x in best.fold_scores), path.read_text(encoding="utf-8"),
            self._baselines_text(), self._history_text(),
            self.cfg.max_evals - self.evals_used, keep_rule, directive,
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    # -- one idea ---------------------------------------------------------------------------
    def _one_idea(self) -> bool:
        """Run one idea (with repairs). Returns True if it improved the best."""
        self.iteration += 1
        ideas = (self.store.state.get("plan") or {}).get("ideas") or []
        nxt = self.store.state.get("plan_next", self.iteration - 1)
        self.plan_idx = nxt if self.cfg.follow_plan and nxt < len(ideas) else None
        if self.plan_idx is not None:
            self.store.update_state(plan_next=nxt + 1)  # an idea is used once, whatever its outcome
        messages = self._messages()
        resp = self._chat(messages, "propose")
        attempt, kind = 0, "propose"
        while True:
            p = parse_reply(resp.text)
            if p.ok and p.code_hash in self.tried_hashes:
                p.problems.append("identical to an experiment that was already evaluated")
            if not p.ok:
                self._record(attempt, kind, p, resp, reason="; ".join(p.problems))
                self.log(f"  [{self.iteration}.{attempt}] answer rejected: {'; '.join(p.problems)[:200]}")
                if attempt >= self.cfg.max_repairs:
                    return False
                follow_up = (duplicate_message() if "identical" in p.problems[-1]
                             else rejection_message(p.problems))
            else:
                if self.evals_used >= self.cfg.max_evals:
                    raise _Stop("max_evals")
                self._check_limits()
                self.tried_hashes.add(p.code_hash)
                tag = f"(plan {self.plan_idx + 1}) " if self.plan_idx is not None else ""
                self.log(f"  [{self.iteration}.{attempt}] {tag}{p.hypothesis[:160]}")
                result = evaluate_cv(self.store, p.code, self.executor, timeout_s=self.cfg.eval_timeout_s,
                                     label=f"iter{self.iteration}" + (f"_fix{attempt}" if attempt else ""))
                self.evals_used += 1
                if result.ok:
                    best, _ = self.store.get_best()
                    d = decide(result, best, alpha=self.cfg.alpha,
                               test_train_ratio=self.store.plan.test_train_ratio())
                    self._record(attempt, kind, p, resp, result, "keep" if d.keep else "revert",
                                 d.reason, d.mean_delta, d.p_value)
                    self.log(f"      {result.summary()}  ->  {'KEEP' if d.keep else 'revert'} ({d.reason})")
                    if d.keep:
                        self.store.set_best(result, self.store.save_pipeline(f"iter{self.iteration}", p.code))
                        self.summary.kept += 1
                    return d.keep
                self._record(attempt, kind, p, resp, result, "failed", result.error or result.status)
                self.log(f"      {result.summary()[:240]}")
                if attempt >= self.cfg.max_repairs:
                    return False
                follow_up = repair_message(result.status, result.stage, result.error or "",
                                           result.traceback_tail)
            messages = messages + [{"role": "assistant", "content": resp.text},
                                   {"role": "user", "content": follow_up}]
            attempt += 1
            kind = "repair"
            resp = self._chat(messages, "repair")

    # -- analysis before the loop ------------------------------------------------------------
    def _ensure_analysis(self) -> None:
        if self.cfg.eda and load_eda(self.store) is None:
            report = run_eda(self.store)
            self.log(f"EDA: {len(report.findings)} findings"
                     + (f", train/test adversarial AUC {report.drift_auc:.2f}" if report.drift_auc else ""))
        if not self.cfg.plan or self.store.state.get("plan"):
            return
        eda = load_eda(self.store)
        messages = [{"role": "system", "content": PLAN_SYSTEM},
                    {"role": "user", "content": plan_message(describe(self.store),
                                                             eda.prompt_text() if eda else "",
                                                             self._baselines_text())}]
        resp = self._chat(messages, "plan")
        findings, ideas = parse_plan(resp.text)
        if not ideas:
            self.log("Plan: the model did not return a usable plan; continuing without one.")
            return
        ideas, note = ensure_non_tree_early(ideas)
        self.store.update_state(plan={"findings": findings, "ideas": ideas, "adjusted": note,
                                      "provider": resp.provider, "model": resp.model},
                                plan_next=0)
        self.log(f"Plan ({resp.provider}:{resp.model}): {len(ideas)} ranked ideas"
                 + (f"; harness {note}" if note else ""))
        for i, idea in enumerate(ideas, 1):
            self.log(f"  {i}. {idea[:150]}")

    # -- main loop -------------------------------------------------------------------------
    def run(self) -> AgentSummary:
        s = self.summary
        if self.store.state.get("holdout_scored"):
            s.stop_reason = "holdout_already_scored"
            self.log("The holdout of this run was already scored. Searching further and scoring again would "
                     "make the holdout dishonest; start a new run (python -m dsagent init ...) instead.")
            return s
        if self.store.get_best() is None:
            self.log("No baseline yet; evaluating baselines first.")
            run_baselines(self.store, self.executor, log=self.log)
            if self.store.get_best() is None:
                s.stop_reason = "baselines_failed"
                return s
        prior = self.store.rows("iterations")
        self.iteration = max((r["iteration"] for r in prior), default=0)
        self.tried_hashes = {Proposal("", "", r["code"] or "").code_hash for r in prior if r["eval_id"]}
        start, _ = self.store.get_best()
        s.start_label, s.start_mean = start.label, start.mean
        self.log(f"Start: {start.label} {start.metric} {start.mean:.4f}  "
                 f"(budget {self.cfg.max_evals} evals, patience {self.cfg.patience})")

        no_gain = 0
        try:
            self._ensure_analysis()
            while True:
                if self.evals_used >= self.cfg.max_evals:
                    raise _Stop("max_evals")
                if no_gain >= self.cfg.patience:
                    raise _Stop("patience")
                s.ideas += 1
                if self._one_idea():
                    no_gain = 0
                else:
                    no_gain += 1
        except _Stop as stop:
            s.stop_reason = stop.reason

        best, _ = self.store.get_best()
        s.best_label, s.best_mean = best.label, best.mean
        s.evals_used = self.evals_used
        s.llm_live_calls = self.llm.live_calls - self._calls0
        s.llm_tokens = self.llm.tokens_used - self._tokens0
        s.elapsed_s = round(time.monotonic() - self.t0, 1)
        self.store.log({"event": "agent_run", **{k: v for k, v in s.to_dict().items() if k != "log"}})
        return s
