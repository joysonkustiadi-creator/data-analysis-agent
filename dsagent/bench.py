"""Benchmark: how good is the agent, compared with simple and strong baselines?

    bench/
      data/<name>/train.csv, test.csv      what the agent and the baselines see
      data/<name>/answers.csv              hidden test labels, used only for scoring
      data/<name>/meta.json
      results/<name>/baselines.json        dummy, default LightGBM, FLAML on the hidden test set
      results/<name>/agent_<i>.json        one agent run (seed 42 + i)
      runs/<name>/...                      the agent's run folders (reports, logs)
      RESULTS.md                           the summary table

Every number is a score on the hidden test set, computed the same way for the
baselines and the agent. Agent runs are resumable: if the free LLM quota runs
out, the run stops cleanly, and the next attempt replays every cached LLM
reply for free up to the point where it stopped.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from .baselines import DUMMY, LIGHTGBM
from .config import AGENT_VERSION, TARGET_COL
from .intake import guess_task_type, run_intake
from .metrics import Predictions, get_metric, score
from .splits import make_split
from .store import RunStore

# Public OpenML datasets: mixed sizes, binary / multiclass / regression, numeric and categorical.
DATASETS: list[dict[str, Any]] = [
    {"name": "credit-g", "openml_id": 31},    # binary, 1000 rows, mostly categorical
    {"name": "kc1", "openml_id": 1067},       # binary, 2109 rows, numeric, imbalanced
    {"name": "phoneme", "openml_id": 1489},   # binary, 5404 rows, numeric
    {"name": "cmc", "openml_id": 23},         # multiclass (3), 1473 rows, mixed
    {"name": "vehicle", "openml_id": 54},     # multiclass (4), 846 rows, numeric
    {"name": "abalone", "openml_id": 183, "task": "regression"},  # 4177 rows, mixed; target = ring count
]
ID_COL = "row_id"
INCOMPLETE = ("llm_unavailable", "replay_miss")

Log = Callable[[str], None]


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- prepare


def prepare_frame(bench_dir: Path, name: str, df: pd.DataFrame, target: str, test_frac: float = 0.25,
                  seed: int = 0, source: str = "", task: Optional[str] = None) -> Path:
    """Split one labelled table into train.csv / test.csv / answers.csv.

    `task` fixes the task type when guessing could go wrong (a count target read as text)."""
    from sklearn.model_selection import train_test_split

    out = Path(bench_dir) / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    for c in df.columns:  # OpenML categoricals -> plain strings so the CSV is unambiguous
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(object).where(df[c].notna(), None)
    if task == "regression":
        df[target] = pd.to_numeric(df[target], errors="coerce")
    df = df[df[target].notna()].reset_index(drop=True)
    df.insert(0, ID_COL, np.arange(len(df)))
    task = task or guess_task_type(df[target])
    strat = df[target].astype(str) if task != "regression" else None
    train, test = train_test_split(df, test_size=test_frac, random_state=seed, stratify=strat)
    train.to_csv(out / "train.csv", index=False)
    test.drop(columns=[target]).to_csv(out / "test.csv", index=False)
    test[[ID_COL, target]].to_csv(out / "answers.csv", index=False)
    _write_json(out / "meta.json", {"name": name, "target": target, "task_type": task, "rows": len(df),
                                    "train_rows": len(train), "test_rows": len(test), "source": source})
    return out


def prepare(bench_dir: Path, datasets: Optional[list[str]] = None, log: Log = print) -> list[str]:
    """Download the OpenML datasets (needs internet) and split them. Skips existing ones."""
    from sklearn.datasets import fetch_openml

    done = []
    for d in DATASETS:
        if datasets and d["name"] not in datasets:
            continue
        if (Path(bench_dir) / "data" / d["name"] / "meta.json").exists():
            log(f"{d['name']:10s} already prepared")
            done.append(d["name"])
            continue
        b, errors = _fetch(fetch_openml, d["openml_id"])
        if b is None:
            log(f"{d['name']:10s} SKIPPED: could not load OpenML {d['openml_id']}")
            for parser, tb in errors:
                log(f"   with parser={parser}:\n" + "\n".join("     " + ln for ln in tb.strip().splitlines()[-8:]))
            continue
        target = b.target_names[0] if isinstance(b.target_names, (list, tuple)) else b.target_names
        prepare_frame(bench_dir, d["name"], b.frame, target, source=f"OpenML {d['openml_id']}",
                      task=d.get("task"))
        meta = _read_json(Path(bench_dir) / "data" / d["name"] / "meta.json")
        log(f"{d['name']:10s} {meta['task_type']:10s} {meta['rows']:6d} rows, target {target!r}")
        done.append(d["name"])
    return done


def _fetch(fetch_openml, data_id: int, sleep: Callable[[float], None] = time.sleep):
    """Load one OpenML dataset. The default (pandas) ARFF reader fails on some files on some library
    versions, so fall back to the pure-Python liac-arff reader. Returns (bunch or None, [(parser, traceback)])."""
    import traceback

    errors = []
    for parser in ("auto", "liac-arff"):
        for attempt in range(2):  # OpenML is sometimes briefly unavailable
            try:
                return fetch_openml(data_id=data_id, as_frame=True, parser=parser), errors
            except Exception:  # noqa: BLE001 - network, parse errors, ...
                tb = traceback.format_exc()
                if attempt == 1 or not any(w in tb for w in ("URLError", "HTTPError", "Timeout", "ConnectionError")):
                    errors.append((parser, tb))
                    break
                sleep(5)
    return None, errors


def prepared(bench_dir: Path) -> list[str]:
    base = Path(bench_dir) / "data"
    return sorted(p.name for p in base.iterdir() if (p / "meta.json").exists()) if base.exists() else []


# ----------------------------------------------------------------------------- shared helpers


def _new_store(bench_dir: Path, name: str, label: str, seed: int) -> RunStore:
    data = Path(bench_dir) / "data" / name
    meta = _read_json(data / "meta.json")
    intake = run_intake(data / "train.csv", meta["target"], test_path=data / "test.csv",
                        id_col=ID_COL, seed=seed, task_type=meta["task_type"])
    run_id = f"{label}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    return RunStore.create(Path(bench_dir) / "runs" / name, intake, make_split(intake.train, intake.spec), run_id)


def _answers(bench_dir: Path, name: str, store: RunStore) -> np.ndarray:
    """Hidden test labels, encoded like the run's target, in the run's test-row order."""
    data = Path(bench_dir) / "data" / name
    target = _read_json(data / "meta.json")["target"]
    ans = pd.read_csv(data / "answers.csv").set_index(ID_COL)[target]
    y = ans.loc[store.load_test()[ID_COL].to_numpy()]
    spec = store.spec
    if spec.task_type == "regression":
        return y.to_numpy(dtype=float)
    mapping = {str(lab): i for i, lab in enumerate(spec.class_labels)}
    return y.astype(str).map(mapping).to_numpy()


def _score(store: RunStore, y: np.ndarray, preds: Predictions) -> float:
    spec = store.spec
    known = ~pd.isna(y)  # a test class never seen in training cannot be scored
    y = y[known].astype(float if spec.task_type == "regression" else int)
    return score(spec.metric, y, preds.subset(np.where(known)[0]), spec.n_classes)


# ----------------------------------------------------------------------------- baselines


def _flaml_predict(store: RunStore, budget_s: int, seed: int) -> Predictions:
    from flaml import AutoML

    spec = store.spec
    roles = spec.roles
    dev = pd.read_parquet(store.shared_dir / "dev.parquet")
    hold = pd.read_parquet(store.host_dir / "holdout.parquet")
    full = pd.concat([dev, hold], ignore_index=True)
    test = store.load_test()

    def prep(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for c in roles.numeric:
            X[c] = df[c].astype(float)
        for c in roles.datetime:
            X[c] = (pd.to_datetime(df[c]) - pd.to_datetime(ref[c]).min()).dt.days.astype(float)
        cats = roles.categorical + roles.text
        for c in cats:
            levels = sorted(ref[c].dropna().astype(str).unique())
            X[c] = pd.Categorical(df[c].astype(object).where(df[c].notna(), None), categories=levels)
        return X

    X, Xt = prep(full, full), prep(test, full)
    y = full[TARGET_COL].to_numpy()
    metric = {"roc_auc": "roc_auc", "roc_auc_ovr": "roc_auc_ovr", "log_loss": "log_loss", "rmse": "rmse",
              "mae": "mae", "r2": "r2", "accuracy": "accuracy", "f1": "f1", "f1_macro": "macro_f1"}.get(spec.metric)
    automl = AutoML()
    automl.fit(X, y, task="regression" if spec.task_type == "regression" else "classification",
               metric=metric or "auto", time_budget=budget_s, seed=seed, n_jobs=2, verbose=0)
    if spec.task_type == "regression":
        return Predictions(value=np.asarray(automl.predict(Xt), dtype=float))
    raw = automl.predict_proba(Xt)
    proba = np.zeros((len(Xt), spec.n_classes))
    for j, c in enumerate(automl.classes_):
        proba[:, int(c)] = raw[:, j]
    return Predictions(label=proba.argmax(1), proba=proba)


def run_baselines(bench_dir: Path, name: str, executor, flaml_budget_s: int = 120, force: bool = False,
                  log: Log = print) -> dict:
    """Dummy, default LightGBM and FLAML, each fitted on all of train.csv, scored on the hidden test set."""
    from .evaluate import fit_all_predict_test

    path = Path(bench_dir) / "results" / name / "baselines.json"
    if path.exists() and not force:
        return _read_json(path)
    store = _new_store(bench_dir, name, "baselines", seed=42)
    y = _answers(bench_dir, name, store)
    out: dict[str, Any] = {"metric": store.spec.metric, "task_type": store.spec.task_type,
                           "test_rows": int(len(y)), "flaml_budget_s": flaml_budget_s}
    for label, code in (("dummy", DUMMY), ("lightgbm", LIGHTGBM)):
        _, preds = fit_all_predict_test(store, code, executor)
        out[label] = round(_score(store, y, preds), 6)
        log(f"{name:10s} {label:9s} {out[label]:.4f}")
    try:
        t0 = time.perf_counter()
        out["flaml"] = round(_score(store, y, _flaml_predict(store, flaml_budget_s, seed=42)), 6)
        out["flaml_seconds"] = round(time.perf_counter() - t0, 1)
        log(f"{name:10s} {'flaml':9s} {out['flaml']:.4f}  ({out['flaml_seconds']:.0f}s)")
    except ImportError:
        out["flaml"] = None
        log(f"{name:10s} flaml     skipped: install it with  pip install \"flaml[automl]\"")
    _write_json(path, out)
    return out


# ----------------------------------------------------------------------------- agent runs


@dataclass
class AgentBenchConfig:
    max_evals: int = 8
    patience: int = 4
    time_limit_min: float = 60
    alpha: float = 0.10


def run_agent(bench_dir: Path, name: str, run_index: int, llm, executor, cfg: AgentBenchConfig,
              force: bool = False, log: Log = print) -> dict:
    """One full agent run on one dataset, scored on the hidden test set."""
    from .agent import Agent, AgentConfig
    from .evaluate import load_test_predictions
    from .finalize import finalize

    path = Path(bench_dir) / "results" / name / f"agent_{run_index}.json"
    if path.exists() and not force:
        return _read_json(path)
    seed = 42 + run_index
    store = _new_store(bench_dir, name, f"agent{run_index}", seed=seed)
    t0 = time.perf_counter()
    summary = Agent(store, llm, executor,
                    AgentConfig(max_evals=cfg.max_evals, patience=cfg.patience, time_limit_s=cfg.time_limit_min * 60,
                                alpha=cfg.alpha),
                    log=lambda m: log(f"   {m}"), allow_unsafe_local=not getattr(executor, "is_sandbox", True)).run()
    result: dict[str, Any] = {
        "dataset": name, "run": run_index, "seed": seed, "agent_version": AGENT_VERSION, "run_dir": str(store.root),
        "stop_reason": summary.stop_reason, "evals": summary.evals_used, "kept": summary.kept,
        "start_label": summary.start_label, "start_cv": summary.start_mean,
        "best_label": summary.best_label, "best_cv": summary.best_mean,
        "llm_live_calls": summary.llm_live_calls, "llm_tokens": summary.llm_tokens,
    }
    if summary.stop_reason in INCOMPLETE or store.get_best() is None:
        result["status"] = "incomplete"
        _write_json(path.with_suffix(".incomplete.json"), result)
        return result
    fin = finalize(store, executor, None, log=lambda m: log(f"   {m}"))
    preds = load_test_predictions(store)
    result.update({
        "status": "done",
        "holdout": fin.holdout.get("score"),
        "test": round(_score(store, _answers(bench_dir, name, store), preds), 6),
        "minutes": round((time.perf_counter() - t0) / 60, 1),
        "report": str(fin.report),
    })
    _write_json(path, result)
    path.with_suffix(".incomplete.json").unlink(missing_ok=True)
    return result


def run_all(bench_dir: Path, llm, executor, runs: int, cfg: AgentBenchConfig, datasets: Optional[list[str]] = None,
            log: Log = print) -> bool:
    """Every (dataset, run) that has no result yet. Returns False if it stopped early (LLM quota)."""
    for name in datasets or prepared(bench_dir):
        for i in range(runs):
            if (Path(bench_dir) / "results" / name / f"agent_{i}.json").exists():
                continue
            log(f"== {name} run {i}")
            r = run_agent(bench_dir, name, i, llm, executor, cfg, log=log)
            if r["status"] == "incomplete":
                log(f"!! stopped: {r['stop_reason']}. The free LLM quota is probably used up for now. Run the same "
                    "command again later: cached LLM replies replay for free and the run continues where it stopped.")
                return False
            log(f"== {name} run {i}: test {r['test']:.4f} (holdout {r['holdout']:.4f}, CV {r['best_cv']:.4f}), "
                f"{r['kept']} kept of {r['evals']} evaluations, {r['minutes']} min")
    return True


# ----------------------------------------------------------------------------- results


def _fmt(v: Optional[float]) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"


def _run_usage(bench_dir: Path, result: dict) -> Optional[dict]:
    """Live LLM calls and tokens of one run, from its own run.db. Result files written before this
    fix stored a running total across the runs of one `bench agent` session, so run.db is used."""
    import re
    import sqlite3

    parts = re.split(r"[\\/]+", result.get("run_dir", ""))
    db = Path(bench_dir) / "runs" / parts[-2] / parts[-1] / "run.db" if len(parts) >= 2 else None
    if not db or not db.exists():
        return None
    con = sqlite3.connect(db)
    try:
        calls, tokens = con.execute(
            "SELECT COUNT(*), COALESCE(SUM(input_tokens + output_tokens), 0) FROM llm_calls "
            "WHERE (error IS NULL OR error = '') AND COALESCE(cached, 0) = 0").fetchone()
    finally:
        con.close()
    return {"llm_live_calls": int(calls), "llm_tokens": int(tokens)}


def collect(bench_dir: Path) -> list[dict]:
    rows = []
    for name in prepared(bench_dir):
        res = Path(bench_dir) / "results" / name
        base = _read_json(res / "baselines.json") if (res / "baselines.json").exists() else {}
        agents = [_read_json(p) for p in sorted(res.glob("agent_*.json")) if not p.name.endswith(".incomplete.json")]
        for a in agents:
            a.update(_run_usage(bench_dir, a) or {})
        rows.append({"dataset": name, "meta": _read_json(Path(bench_dir) / "data" / name / "meta.json"),
                     "base": base, "agents": agents})
    return rows


def write_results(bench_dir: Path) -> Path:
    rows = collect(bench_dir)
    lines = ["# Benchmark results", "",
             "Scores on a hidden test set (25% of each dataset) that neither the agent nor the baselines saw. "
             "Baselines are fitted on all training rows; the agent runs its full loop (baselines, data checks, "
             "plan, experiments with the corrected t-test keep rule) and refits its final pipeline on all "
             "training rows. Higher is better for AUC, lower for RMSE.", "",
             "| Dataset | Task | Metric | Dummy | LightGBM | FLAML | Agent (mean ± sd) | Runs | Agent vs LightGBM | Agent vs FLAML |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    tally = {"lgbm": [0, 0, 0], "flaml": [0, 0, 0]}
    tokens, minutes = [], []
    for r in rows:
        b, ag, meta = r["base"], r["agents"], r["meta"]
        metric = b.get("metric", "")
        sign = 1 if not metric or get_metric(metric).greater_is_better else -1
        tests = [a["test"] for a in ag]
        mean = float(np.mean(tests)) if tests else None
        sd = float(np.std(tests, ddof=1)) if len(tests) > 1 else 0.0

        def vs(base_val, key):
            if mean is None or base_val is None:
                return "-"
            d = sign * (mean - base_val)
            tally[key][0 if d > 0.002 else 2 if d < -0.002 else 1] += 1
            return f"{d:+.4f}" if abs(d) >= 5e-5 else "0.0000"

        tokens += [a["llm_tokens"] for a in ag]
        minutes += [a["minutes"] for a in ag]
        agent_txt = f"{mean:.4f} ± {sd:.4f}" if mean is not None else "-"
        lines.append(f"| {r['dataset']} | {meta['task_type']} | {metric} | {_fmt(b.get('dummy'))} | "
                     f"{_fmt(b.get('lightgbm'))} | {_fmt(b.get('flaml'))} | {agent_txt} | {len(tests)} | "
                     f"{vs(b.get('lightgbm'), 'lgbm')} | {vs(b.get('flaml'), 'flaml')} |")
    versions = sorted({a.get("agent_version", 1) for r in rows for a in r["agents"]})
    if versions:
        lines.insert(4, f"Agent version: {', '.join(map(str, versions))}"
                     + (" - WARNING: mixed versions; move older agent_*.json files out of bench/results before "
                        "comparing." if len(versions) > 1 else "") + "\n")
    lines += ["", "Positive differences mean the agent is better (sign flipped for RMSE). "
              "Differences within ±0.002 count as ties.", "",
              f"- Agent vs default LightGBM: {tally['lgbm'][0]} better, {tally['lgbm'][1]} tied, {tally['lgbm'][2]} worse",
              f"- Agent vs FLAML: {tally['flaml'][0]} better, {tally['flaml'][1]} tied, {tally['flaml'][2]} worse"]
    if tokens:
        lines.append(f"- Per agent run: {np.mean(tokens):,.0f} LLM tokens on average ({sum(tokens):,} in total) and "
                     f"a median of {np.median(minutes):.1f} minutes (free tiers, laptop CPU)")
    lines += ["", "## Per run", "",
              "| Dataset | Run | Start CV | Best CV | Holdout | Test | Kept / evals | Stop | Final pipeline |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for a in r["agents"]:
            lines.append(f"| {r['dataset']} | {a['run']} | {_fmt(a['start_cv'])} | {_fmt(a['best_cv'])} | "
                         f"{_fmt(a.get('holdout'))} | {_fmt(a['test'])} | {a['kept']} / {a['evals']} | "
                         f"{a['stop_reason']} | {a['best_label']} |")
    lines += ["", "## Caveats", "",
              "- Test sets have a few hundred to about 1,400 rows, so differences below roughly 0.01 are within noise.",
              "- These OpenML datasets are public and well known; the LLM may have seen them during training. "
              "The agent only sees column names and aggregate statistics, never rows.",
              "- FLAML gets a fixed time budget; the agent gets a fixed number of evaluations. "
              "They are compared on outcome, not on equal compute.", ""]
    out = Path(bench_dir) / "RESULTS.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
