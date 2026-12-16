"""Command line interface for the week-1 harness.

    python -m dsagent init      --train data/train.csv --target churn [--test data/test.csv]
    python -m dsagent baseline  --run runs/<id> [--executor docker|local]
    python -m dsagent eval      --run runs/<id> --pipeline my_pipeline.py
    python -m dsagent holdout   --run runs/<id>            (once per run)
    python -m dsagent predict   --run runs/<id>            (writes submission.csv)
    python -m dsagent agent     --run runs/<id> [--llm groq,gemini] [--max-evals 10]
    python -m dsagent eda       --run runs/<id>
    python -m dsagent finalize  --run runs/<id>            (holdout once + submission + report)
    python -m dsagent report    --run runs/<id>            (rebuild report.html)
    python -m dsagent run       --train data/train.csv --target churn [--test ...]   (everything)
    python -m dsagent bench prepare|baselines|agent|report|all   (benchmark, see README)
    python -m dsagent export --bench bench | --run runs/<id> [--name churn-demo]   (bundles for the replay app)
    python -m dsagent llm-check [--llm groq,gemini]
    python -m dsagent show      --run runs/<id>
    python -m dsagent check-docker
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .baselines import run_baselines
from .compare import decide
from .env import load_env
from .config import DEFAULT_ALPHA, DEFAULT_HOLDOUT_FRAC, DEFAULT_N_FOLDS, DEFAULT_N_REPEATS, DEFAULT_SEED
from .evaluate import EvalResult, evaluate_cv, predict_test, score_holdout
from .executors import DockerExecutor, Executor, get_executor
from .intake import IntakeError, run_intake
from .splits import SplitError, make_split
from .store import HoldoutAlreadyScored, RunStore


def _executor(a) -> Executor:
    name = a.executor
    ex = DockerExecutor(cpus=a.cpus, memory=a.memory) if name == "docker" else get_executor(name)
    if isinstance(ex, DockerExecutor):
        ok, msg = ex.check()
        if not ok:
            sys.exit(f"Docker sandbox not available: {msg}\n"
                     "For trusted code only (baselines), you can pass --executor local.")
    else:
        print("note: the local executor is NOT a sandbox; use it only for code you trust.\n")
    return ex


def _read_code(path: str) -> str:
    p = Path(path)
    if not p.is_file():
        sys.exit(f"error: pipeline file not found: {p}")
    return p.read_text(encoding="utf-8")


def _fmt_scores(r: EvalResult) -> str:
    return "  ".join(f"{s:.4f}" for s in r.fold_scores)


# ----------------------------------------------------------------------------- commands


def cmd_init(a) -> None:
    try:
        intake = run_intake(
            a.train, a.target, test_path=a.test, sample_submission_path=a.sample_submission,
            task_type=a.task, metric=a.metric, id_col=a.id_col, time_col=a.time_col,
            group_col=a.group_col, holdout_frac=a.holdout_frac, n_folds=a.folds, seed=a.seed,
            n_repeats=a.repeats,
        )
        plan = make_split(intake.train, intake.spec)
    except (IntakeError, SplitError) as e:
        sys.exit(f"error: {e}")
    store = RunStore.create(a.runs_dir, intake, plan)
    s, r = intake.spec, intake.spec.roles
    print(f"Run created: {store.root}")
    print(f"  task        {s.task_type}   metric {s.metric}   split {s.split_strategy}")
    if s.class_labels:
        print(f"  classes     {s.class_labels}")
    print(f"  rows        {intake.n_rows_raw} raw -> {len(plan.dev_idx)} dev + {len(plan.holdout_idx)} holdout"
          f" (locked), CV {plan.describe()}")
    print(f"  features    {len(r.numeric)} numeric, {len(r.categorical)} categorical, "
          f"{len(r.datetime)} date, {len(r.text)} text   (ignored: {len(r.id)} id, {len(r.constant)} constant)")
    if intake.test is not None:
        print(f"  test        {len(intake.test)} rows, submission id: {intake.submission_id_col or 'row number'}")
    for w in intake.warnings + plan.notes:
        print(f"  ! {w}")


def cmd_baseline(a) -> None:
    store = RunStore(a.run)
    run_baselines(store, _executor(a))
    best = store.get_best()
    if best:
        print(f"\ncurrent best: {best[0].label} ({best[0].metric} {best[0].mean:.4f})")


def cmd_eval(a) -> None:
    store = RunStore(a.run)
    ex = _executor(a)
    code = _read_code(a.pipeline)
    label = a.label or Path(a.pipeline).stem
    r = evaluate_cv(store, code, ex, label=label)
    print(r.summary())
    if not r.ok:
        if r.traceback_tail:
            print(r.traceback_tail)
        sys.exit(1)
    print(f"folds: {_fmt_scores(r)}   ({r.duration_s:.1f}s)")
    current = store.get_best()
    if current is None:
        store.set_best(r, store.save_pipeline(label, code))
        print("no previous best; this is now the best pipeline")
        return
    best, _ = current
    d = decide(r, best, test_train_ratio=store.plan.test_train_ratio())
    print(f"vs best ({best.label}, {best.mean:.4f}): {'KEEP' if d.keep else 'REVERT'} - {d.reason}")
    store.log({"event": "decision", "candidate": r.eval_id, "best": best.eval_id, **d.to_dict()})
    if d.keep and not a.no_update:
        store.set_best(r, store.save_pipeline(label, code))
        print("best pipeline updated")


def cmd_holdout(a) -> None:
    store = RunStore(a.run)
    ex = _executor(a)
    current = store.get_best()
    if a.pipeline:
        code, cv_mean = _read_code(a.pipeline), None
    elif current:
        best, path = current
        code, cv_mean = path.read_text(encoding="utf-8"), best.mean
    else:
        sys.exit("no best pipeline yet; run `baseline` or `eval` first, or pass --pipeline")
    label = Path(a.pipeline).stem if a.pipeline else best.label
    try:
        h = score_holdout(store, code, ex, cv_mean=cv_mean, label=label)
    except HoldoutAlreadyScored as e:
        sys.exit(f"refused: {e}")
    if not h.ok:
        sys.exit(f"holdout scoring failed: {h.error}")
    ci = f"  95% CI [{h.ci95[0]:.4f}, {h.ci95[1]:.4f}]" if h.ci95 else ""
    print(f"holdout {h.metric} = {h.score:.4f}{ci}  ({h.n_rows} rows)")
    if h.gap is not None:
        print(f"CV mean {h.cv_mean:.4f}; holdout is {'worse' if h.gap > 0 else 'better'} by {abs(h.gap):.4f}")
        if h.ci95 and h.cv_mean is not None:
            lo, hi = h.ci95
            if not lo <= h.cv_mean <= hi:
                print("! CV mean lies outside the holdout's 95% interval: possible overfitting to CV or leakage")


def cmd_predict(a) -> None:
    store = RunStore(a.run)
    ex = _executor(a)
    current = store.get_best()
    if a.pipeline:
        code = _read_code(a.pipeline)
    elif current:
        code = current[1].read_text(encoding="utf-8")
    else:
        sys.exit("no best pipeline yet")
    try:
        path = predict_test(store, code, ex, out_path=a.out)
    except RuntimeError as e:
        sys.exit(f"error: {e}")
    print(f"submission written: {path}")


def cmd_show(a) -> None:
    store = RunStore(a.run)
    s = store.state
    print(f"run {store.run_id}: {store.spec.task_type}, metric {store.spec.metric}")
    for rec in store.read_log():
        if rec["event"] == "eval_cv" and str(rec.get("label", "")).startswith("baseline_"):
            res = f"{rec['mean']:.4f} ± {rec['std']:.4f}" if rec["status"] == "ok" else rec["status"]
            print(f"  baseline  {rec['label'][9:]:12s} {res}")
        elif rec["event"] == "eval_cv" and not str(rec.get("label", "")).startswith("iter"):
            res = f"{rec['mean']:.4f} ± {rec['std']:.4f}" if rec["status"] == "ok" else rec["status"]
            print(f"  eval      {rec['label'] or rec['eval_id']:12s} {res}")
    rows = store.rows("iterations")
    if rows:
        print("  agent experiments:")
    for r in rows:
        tag = f"{r['iteration']}.{r['attempt']}"
        if r["decision"] in ("keep", "revert"):
            res = f"{r['mean']:.4f} {r['decision'].upper()}"
        else:
            res = (r["status"] or "").upper()
        print(f"   {tag:>5} {res:14s} {(r['hypothesis'] or '')[:90]}")
    calls = store.rows("llm_calls")
    if calls:
        live = [c for c in calls if c["provider"] and not c["cached"]]
        cached = [c for c in calls if c["cached"]]
        toks = sum((c["input_tokens"] or 0) + (c["output_tokens"] or 0) for c in live)
        errs = [c for c in calls if c["error"]]
        print(f"  LLM: {len(live)} live calls ({toks:,} tokens), {len(cached)} from cache, {len(errs)} errors")
    for rec in store.read_log():
        if rec["event"] == "holdout" and rec["status"] == "ok":
            print(f"  holdout   {rec['score']:.4f}")
    if s.get("best"):
        print(f"best: {s['best']['result']['label']} ({s['best']['result']['mean']:.4f}) -> {s['best']['pipeline']}")
    print(f"holdout scored: {s['holdout_scored']}")


def cmd_agent(a) -> None:
    from .agent import Agent, AgentConfig
    from .llm import LLMCache, LLMClient, parse_chain

    store = RunStore(a.run)
    if a.executor == "local" and not a.unsafe_local:
        sys.exit("error: LLM-written code must run in the Docker sandbox. "
                 "Use --executor docker (or --unsafe-local for testing only).")
    ex = _executor(a)
    try:
        chain = parse_chain(a.llm)
    except ValueError as e:
        sys.exit(f"error: {e}")
    llm = LLMClient(chain, cache=LLMCache(a.cache), mode=a.cache_mode)
    cfg = AgentConfig(max_evals=a.max_evals, patience=a.patience, time_limit_s=a.time_limit * 60,
                      max_tokens=a.max_tokens, eval_timeout_s=a.eval_timeout, alpha=a.alpha)
    print(f"LLM chain: {', '.join(map(str, chain))}   cache: {a.cache} ({a.cache_mode})")
    try:
        agent = Agent(store, llm, ex, cfg, allow_unsafe_local=a.unsafe_local)
    except ValueError as e:
        sys.exit(f"error: {e}. Use --executor docker (or --unsafe-local for testing only).")
    summary = agent.run()
    print()
    print(f"stopped: {summary.stop_reason}   ideas: {summary.ideas}   evaluations: {summary.evals_used}   "
          f"kept: {summary.kept}")
    if summary.best_mean is not None and summary.start_mean is not None:
        print(f"best: {summary.best_label} {summary.best_mean:.4f}   (started at {summary.start_label} "
              f"{summary.start_mean:.4f})")
    print(f"LLM: {summary.llm_live_calls} live calls, {summary.llm_tokens:,} tokens; {summary.elapsed_s:.0f}s")
    if summary.stop_reason == "llm_unavailable":
        print("! every provider failed; run `python -m dsagent llm-check` to see why")
    print(f"next: python -m dsagent holdout --run {store.root}")


def cmd_llm_check(a) -> None:
    from .llm import LLMClient, OpenAICompatBackend, PROVIDERS, LLMError, parse_chain

    try:
        chain = parse_chain(a.llm)
    except ValueError as e:
        sys.exit(f"error: {e}")
    ok_any = False
    for spec in chain:
        cfg = PROVIDERS[spec.provider]
        print(f"{spec}")
        if not cfg.api_key():
            print(f"   no key: add {cfg.key_env}=... to .env")
            continue
        try:
            backend = OpenAICompatBackend(cfg)
            if a.list_models:
                models = backend.list_models()
                print(f"   models: {', '.join(models[:40])}{' ...' if len(models) > 40 else ''}")
            client = LLMClient([spec], backends={spec.provider: backend}, mode="live", max_retries=1)
            r = client.chat([{"role": "user", "content": "Reply with exactly: OK"}], max_tokens=200)
            print(f"   ok: replied {r.text.strip()[:40]!r} in {r.latency_s:.1f}s "
                  f"({r.input_tokens} in / {r.output_tokens} out tokens)")
            ok_any = True
        except LLMError as e:
            print(f"   FAILED: {str(e)[:300]}")
    sys.exit(0 if ok_any else 1)


def _llm_for_reports(a):
    from .llm import LLMCache, LLMClient, parse_chain

    if getattr(a, "no_llm", False):
        return None
    try:
        return LLMClient(parse_chain(a.llm), cache=LLMCache(a.cache), mode=a.cache_mode)
    except ValueError as e:
        sys.exit(f"error: {e}")


def cmd_eda(a) -> None:
    from .eda import run_eda

    report = run_eda(RunStore(a.run))
    print(report.prompt_text())


def cmd_finalize(a) -> None:
    from .finalize import finalize

    store = RunStore(a.run)
    try:
        finalize(store, _executor(a), _llm_for_reports(a))
    except RuntimeError as e:
        sys.exit(f"error: {e}")


def cmd_report(a) -> None:
    from .report import write_report

    path, note = write_report(RunStore(a.run), _llm_for_reports(a))
    print(f"report written: {path}" + (f"  ({note})" if note else ""))


def cmd_run(a) -> None:
    """init -> baselines -> EDA -> plan -> improve loop -> finalize, in one command."""
    from .agent import Agent, AgentConfig
    from .finalize import finalize
    from .llm import LLMCache, LLMClient, parse_chain

    if a.executor == "local" and not a.unsafe_local:
        sys.exit("error: LLM-written code must run in the Docker sandbox. "
                 "Use --executor docker (or --unsafe-local for testing only).")
    try:
        intake = run_intake(
            a.train, a.target, test_path=a.test, sample_submission_path=a.sample_submission,
            task_type=a.task, metric=a.metric, id_col=a.id_col, time_col=a.time_col,
            group_col=a.group_col, holdout_frac=a.holdout_frac, n_folds=a.folds, seed=a.seed,
            n_repeats=a.repeats,
        )
        plan = make_split(intake.train, intake.spec)
        chain = parse_chain(a.llm)
    except (IntakeError, SplitError, ValueError) as e:
        sys.exit(f"error: {e}")
    ex = _executor(a)
    store = RunStore.create(a.runs_dir, intake, plan)
    print(f"Run created: {store.root}")
    for w in intake.warnings + plan.notes:
        print(f"  ! {w}")
    llm = LLMClient(chain, cache=LLMCache(a.cache), mode=a.cache_mode)
    cfg = AgentConfig(max_evals=a.max_evals, patience=a.patience, time_limit_s=a.time_limit * 60,
                      max_tokens=a.max_tokens, eval_timeout_s=a.eval_timeout, alpha=a.alpha)
    summary = Agent(store, llm, ex, cfg, allow_unsafe_local=a.unsafe_local).run()
    print(f"\nstopped: {summary.stop_reason}   evaluations: {summary.evals_used}   kept: {summary.kept}")
    if store.get_best() is None:
        sys.exit("no pipeline could be evaluated")
    print()
    try:
        finalize(store, ex, None if a.no_llm else llm)
    except RuntimeError as e:
        sys.exit(f"error: {e}")
    print(f"\nopen the report: {store.root / 'report.html'}")


def cmd_export(a) -> None:
    from pathlib import Path as _P

    from . import export

    if not a.bench and not a.run:
        sys.exit("error: give --bench DIR and/or --run DIR")
    if a.bench:
        if not export.export_bench(_P(a.bench), _P(a.out)):
            sys.exit(f"error: no finished benchmark runs found in {a.bench}")
    if a.run:
        export.export_run(_P(a.run), _P(a.out), name=a.name)
    print(f"bundles: {a.out} (view them with: streamlit run app/streamlit_app.py)")


def cmd_bench(a) -> None:
    from pathlib import Path as _P

    from . import bench

    d = _P(a.dir)
    names = a.datasets.split(",") if a.datasets else None
    if a.action in ("prepare", "all"):
        if not bench.prepare(d, names) and a.action == "prepare":
            sys.exit("no dataset could be prepared")
    if a.action in ("baselines", "all"):
        ex = _executor(a)
        for name in names or bench.prepared(d):
            bench.run_baselines(d, name, ex, flaml_budget_s=a.flaml_budget)
    if a.action in ("agent", "all"):
        from .llm import LLMCache, LLMClient, parse_chain

        if a.executor == "local" and not a.unsafe_local:
            sys.exit("error: LLM-written code must run in the Docker sandbox (or --unsafe-local for testing)")
        ex = _executor(a)
        llm = LLMClient(parse_chain(a.llm), cache=LLMCache(a.cache), mode=a.cache_mode)
        cfg = bench.AgentBenchConfig(max_evals=a.max_evals, patience=a.patience, alpha=a.alpha)
        complete = bench.run_all(d, llm, ex, a.runs, cfg, names)
        if not complete:
            print(bench.write_results(d))
            sys.exit(2)
    if a.action in ("report", "agent", "all"):
        print(f"results: {bench.write_results(d)}")


def cmd_check_docker(a) -> None:
    ok, msg = DockerExecutor().check()
    print(msg)
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dsagent", description="Data Analysis Agent")
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("init", help="validate data, carve holdout, fix folds")
    i.add_argument("--train", required=True)
    i.add_argument("--target", required=True)
    i.add_argument("--test")
    i.add_argument("--sample-submission")
    i.add_argument("--task", choices=["binary", "multiclass", "regression"])
    i.add_argument("--metric")
    i.add_argument("--id-col")
    i.add_argument("--time-col")
    i.add_argument("--group-col")
    i.add_argument("--holdout-frac", type=float, default=DEFAULT_HOLDOUT_FRAC)
    i.add_argument("--folds", type=int, default=DEFAULT_N_FOLDS)
    i.add_argument("--repeats", type=int, default=DEFAULT_N_REPEATS, help="CV repeats (random/group splits)")
    i.add_argument("--seed", type=int, default=DEFAULT_SEED)
    i.add_argument("--runs-dir", default="runs")
    i.set_defaults(func=cmd_init)

    def with_run(sp, name, help_, func, pipeline=False):
        q = sp.add_parser(name, help=help_)
        q.add_argument("--run", required=True)
        q.add_argument("--executor", default="docker", choices=["docker", "local"])
        q.add_argument("--cpus", type=float, default=2.0, help="CPU limit for the Docker sandbox")
        q.add_argument("--memory", default="4g", help="RAM limit for the Docker sandbox, e.g. 2g")
        if pipeline:
            q.add_argument("--pipeline")
        q.set_defaults(func=func)
        return q

    with_run(sub, "baseline", "evaluate the dummy and LightGBM baselines", cmd_baseline)
    e = with_run(sub, "eval", "evaluate a pipeline file and compare it with the best", cmd_eval)
    e.add_argument("--pipeline", required=True)
    e.add_argument("--label")
    e.add_argument("--no-update", action="store_true", help="do not replace the best pipeline")
    with_run(sub, "holdout", "score the best pipeline on the locked holdout (once)", cmd_holdout, pipeline=True)
    pr = with_run(sub, "predict", "refit on all rows and write submission.csv", cmd_predict, pipeline=True)
    pr.add_argument("--out")

    ag = with_run(sub, "agent", "run the LLM improve loop", cmd_agent)
    ag.add_argument("--llm", default="groq,gemini", help="provider chain, e.g. groq,gemini:gemini-3.5-flash")
    ag.add_argument("--max-evals", type=int, default=10)
    ag.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="keep threshold for the corrected t-test")
    ag.add_argument("--patience", type=int, default=3)
    ag.add_argument("--time-limit", type=float, default=30, help="minutes")
    ag.add_argument("--max-tokens", type=int, default=400_000, help="live LLM token budget")
    ag.add_argument("--eval-timeout", type=int, default=300, help="seconds per evaluation")
    ag.add_argument("--cache", default="cache/llm_cache.sqlite")
    ag.add_argument("--cache-mode", default="auto", choices=["auto", "replay", "live"])
    ag.add_argument("--unsafe-local", action="store_true", help="allow the local executor (testing only)")

    def llm_opts(q, summary=True):
        q.add_argument("--llm", default="groq,gemini")
        q.add_argument("--cache", default="cache/llm_cache.sqlite")
        q.add_argument("--cache-mode", default="auto", choices=["auto", "replay", "live"])
        if summary:
            q.add_argument("--no-llm", action="store_true", help="write the summary without an LLM")

    ed = sub.add_parser("eda", help="run the automatic data checks")
    ed.add_argument("--run", required=True)
    ed.set_defaults(func=cmd_eda)

    fi = with_run(sub, "finalize", "score the holdout once, write submission.csv and report.html", cmd_finalize)
    llm_opts(fi)

    rp = sub.add_parser("report", help="rebuild report.html (never scores the holdout)")
    rp.add_argument("--run", required=True)
    llm_opts(rp)
    rp.set_defaults(func=cmd_report)

    rn = sub.add_parser("run", help="everything: init, agent, finalize")
    for flag in ("--train", "--target"):
        rn.add_argument(flag, required=True)
    for flag in ("--test", "--sample-submission", "--metric", "--id-col", "--time-col", "--group-col"):
        rn.add_argument(flag)
    rn.add_argument("--task", choices=["binary", "multiclass", "regression"])
    rn.add_argument("--holdout-frac", type=float, default=DEFAULT_HOLDOUT_FRAC)
    rn.add_argument("--folds", type=int, default=DEFAULT_N_FOLDS)
    rn.add_argument("--repeats", type=int, default=DEFAULT_N_REPEATS)
    rn.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="keep threshold for the corrected t-test")
    rn.add_argument("--seed", type=int, default=DEFAULT_SEED)
    rn.add_argument("--runs-dir", default="runs")
    rn.add_argument("--executor", default="docker", choices=["docker", "local"])
    rn.add_argument("--cpus", type=float, default=2.0)
    rn.add_argument("--memory", default="4g")
    rn.add_argument("--max-evals", type=int, default=10)
    rn.add_argument("--patience", type=int, default=3)
    rn.add_argument("--time-limit", type=float, default=30, help="minutes")
    rn.add_argument("--max-tokens", type=int, default=400_000)
    rn.add_argument("--eval-timeout", type=int, default=300)
    rn.add_argument("--unsafe-local", action="store_true")
    llm_opts(rn)
    rn.set_defaults(func=cmd_run)

    ex = sub.add_parser("export", help="bundle finished runs for the replay app (no data rows)")
    ex.add_argument("--bench", help="benchmark folder: export every finished agent run in it")
    ex.add_argument("--run", help="one run folder to export")
    ex.add_argument("--name", help="name for --run in the app (default: the run id)")
    ex.add_argument("--out", default="demo_runs")
    ex.set_defaults(func=cmd_export)

    bn = sub.add_parser("bench", help="benchmark on public OpenML datasets")
    bn.add_argument("action", choices=["prepare", "baselines", "agent", "report", "all"])
    bn.add_argument("--dir", default="bench")
    bn.add_argument("--datasets", help="comma-separated subset, e.g. credit-g,kc1")
    bn.add_argument("--runs", type=int, default=2, help="agent runs per dataset (different seeds)")
    bn.add_argument("--max-evals", type=int, default=8)
    bn.add_argument("--patience", type=int, default=4)
    bn.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    bn.add_argument("--flaml-budget", type=int, default=120, help="seconds per dataset")
    bn.add_argument("--executor", default="docker", choices=["docker", "local"])
    bn.add_argument("--cpus", type=float, default=2.0)
    bn.add_argument("--memory", default="4g")
    bn.add_argument("--unsafe-local", action="store_true")
    llm_opts(bn, summary=False)
    bn.set_defaults(func=cmd_bench)

    lc = sub.add_parser("llm-check", help="check API keys and models with a tiny request")
    lc.add_argument("--llm", default="mistral,gemini,groq")
    lc.add_argument("--list-models", action="store_true")
    lc.set_defaults(func=cmd_llm_check)

    s = sub.add_parser("show", help="print the experiment log of a run")
    s.add_argument("--run", required=True)
    s.set_defaults(func=cmd_show)

    c = sub.add_parser("check-docker", help="check that the Docker sandbox is ready")
    c.set_defaults(func=cmd_check_docker)
    return p


def main(argv=None) -> None:
    load_env(".env")
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
