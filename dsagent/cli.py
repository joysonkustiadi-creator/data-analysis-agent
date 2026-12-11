"""Command line interface for the week-1 harness.

    python -m dsagent init      --train data/train.csv --target churn [--test data/test.csv]
    python -m dsagent baseline  --run runs/<id> [--executor docker|local]
    python -m dsagent eval      --run runs/<id> --pipeline my_pipeline.py
    python -m dsagent holdout   --run runs/<id>            (once per run)
    python -m dsagent predict   --run runs/<id>            (writes submission.csv)
    python -m dsagent show      --run runs/<id>
    python -m dsagent check-docker
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .baselines import BASELINES
from .compare import decide
from .config import DEFAULT_HOLDOUT_FRAC, DEFAULT_N_FOLDS, DEFAULT_SEED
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


def _save_pipeline(store: RunStore, name: str, code: str) -> Path:
    d = store.root / "pipelines"
    d.mkdir(exist_ok=True)
    p = d / f"{name}.py"
    p.write_text(code, encoding="utf-8")
    return p


def _set_best(store: RunStore, result: EvalResult, pipeline_path: Path) -> None:
    store.update_state(best={"result": result.to_dict(), "pipeline": str(pipeline_path.relative_to(store.root))})


def _best(store: RunStore) -> tuple[EvalResult, Path] | None:
    b = store.state.get("best")
    if not b:
        return None
    return EvalResult(**b["result"]), store.root / b["pipeline"]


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
          f" (locked), {plan.n_folds} CV folds")
    print(f"  features    {len(r.numeric)} numeric, {len(r.categorical)} categorical, "
          f"{len(r.datetime)} date, {len(r.text)} text   (ignored: {len(r.id)} id, {len(r.constant)} constant)")
    if intake.test is not None:
        print(f"  test        {len(intake.test)} rows, submission id: {intake.submission_id_col or 'row number'}")
    for w in intake.warnings + plan.notes:
        print(f"  ! {w}")


def cmd_baseline(a) -> None:
    store = RunStore(a.run)
    ex = _executor(a)
    results = {}
    for name, code in BASELINES.items():
        path = _save_pipeline(store, f"baseline_{name}", code)
        r = evaluate_cv(store, code, ex, label=f"baseline_{name}")
        results[name] = (r, path)
        print(f"{name:10s} {r.summary()}")
        if r.ok:
            print(f"{'':10s} folds: {_fmt_scores(r)}   ({r.duration_s:.1f}s)")
        elif r.traceback_tail:
            print(r.traceback_tail)
    ok = [(r, p) for r, p in results.values() if r.ok]
    if ok:
        better = (lambda r: r.mean) if ok[0][0].greater_is_better else (lambda r: -r.mean)
        r, p = max(ok, key=lambda rp: better(rp[0]))
        _set_best(store, r, p)
        print(f"\ncurrent best: {r.label} ({r.metric} {r.mean:.4f})")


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
    current = _best(store)
    if current is None:
        _set_best(store, r, _save_pipeline(store, label, code))
        print("no previous best; this is now the best pipeline")
        return
    best, _ = current
    d = decide(r, best)
    print(f"vs best ({best.label}, {best.mean:.4f}): {'KEEP' if d.keep else 'REVERT'} - {d.reason}")
    store.log({"event": "decision", "candidate": r.eval_id, "best": best.eval_id, **d.to_dict()})
    if d.keep and not a.no_update:
        _set_best(store, r, _save_pipeline(store, label, code))
        print("best pipeline updated")


def cmd_holdout(a) -> None:
    store = RunStore(a.run)
    ex = _executor(a)
    current = _best(store)
    if a.pipeline:
        code, cv_mean = _read_code(a.pipeline), None
    elif current:
        best, path = current
        code, cv_mean = path.read_text(encoding="utf-8"), best.mean
    else:
        sys.exit("no best pipeline yet; run `baseline` or `eval` first, or pass --pipeline")
    try:
        h = score_holdout(store, code, ex, cv_mean=cv_mean)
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
    current = _best(store)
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
        if rec["event"] == "eval_cv":
            res = f"{rec['mean']:.4f} ± {rec['std']:.4f}" if rec["status"] == "ok" else rec["status"]
            print(f"  {rec['time']}  cv       {rec['label'] or rec['eval_id']:28s} {res}")
        elif rec["event"] == "decision":
            print(f"  {rec['time']}  decision {'KEEP' if rec['keep'] else 'REVERT':28s} {rec['reason']}")
        elif rec["event"] == "holdout" and rec["status"] == "ok":
            print(f"  {rec['time']}  holdout  {'':28s} {rec['score']:.4f}")
    if s.get("best"):
        print(f"best: {s['best']['result']['label']} -> {s['best']['pipeline']}")
    print(f"holdout scored: {s['holdout_scored']}")


def cmd_check_docker(a) -> None:
    ok, msg = DockerExecutor().check()
    print(msg)
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dsagent", description="Data Analysis Agent harness (week 1)")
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

    s = sub.add_parser("show", help="print the experiment log of a run")
    s.add_argument("--run", required=True)
    s.set_defaults(func=cmd_show)

    c = sub.add_parser("check-docker", help="check that the Docker sandbox is ready")
    c.set_defaults(func=cmd_check_docker)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
