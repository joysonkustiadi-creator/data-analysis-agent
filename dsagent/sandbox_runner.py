"""Harness-owned runner that executes INSIDE the sandbox.

This file is standalone on purpose (stdlib + numpy + pandas only, plus
whatever the candidate pipeline imports). In Docker it is mounted read-only,
so candidate code cannot change it before it runs.

It never computes a score. It only writes predictions; the host scores them
with labels the sandbox does not control.

Modes
  cv           fit on each fold's train rows, predict its validation rows
  fit_predict  fit on all of train.parquet, predict predict.parquet

Inputs (in-dir):  task.json, pipeline.py, train.parquet, folds.json | predict.parquet
Outputs (out-dir): result.json, plus oof.parquet (cv) or preds.parquet (fit_predict)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "__target__"
VERSIONED = ["numpy", "pandas", "scikit-learn", "scipy", "lightgbm", "xgboost", "catboost"]


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in VERSIONED:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def _features(df: pd.DataFrame, task: dict) -> pd.DataFrame:
    """Only the feature columns reach the pipeline: never IDs, group keys or constants."""
    missing = [c for c in task["features"] if c not in df.columns]
    if missing:
        raise KeyError(f"input is missing feature columns {missing}")
    X = df[task["features"]].copy()
    # Same dtypes on every pandas version: text-like columns as plain object (str + NaN).
    for c in task["columns"]["categorical"] + task["columns"]["text"]:
        X[c] = X[c].astype(object)
    return X


def _load_pipeline_module(path: Path):
    spec = importlib.util.spec_from_file_location("candidate_pipeline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_pipeline"):
        raise AttributeError("pipeline.py must define build_pipeline(task)")
    return module


def _predict(est, X: pd.DataFrame, task: dict) -> dict[str, np.ndarray]:
    n = len(X)
    if task["task_type"] == "regression":
        value = np.asarray(est.predict(X), dtype=float).reshape(-1)
        if len(value) != n:
            raise ValueError(f"predict returned {len(value)} values for {n} rows")
        return {"value": value}

    k = int(task["n_classes"])
    if hasattr(est, "predict_proba"):
        raw = np.asarray(est.predict_proba(X), dtype=float)
        if raw.ndim != 2 or raw.shape[0] != n:
            raise ValueError(f"predict_proba returned shape {raw.shape} for {n} rows")
        classes = getattr(est, "classes_", np.arange(raw.shape[1]))
        proba = np.zeros((n, k))
        for j, c in enumerate(classes):
            proba[:, int(c)] = raw[:, j]
        out = {f"p_{c}": proba[:, c] for c in range(k)}
        out["pred"] = proba.argmax(axis=1)
        return out
    if task["needs_proba"]:
        raise TypeError(f"metric {task['metric']!r} needs predict_proba, but the pipeline has none")
    label = np.asarray(est.predict(X)).reshape(-1).astype(int)
    if len(label) != n:
        raise ValueError(f"predict returned {len(label)} labels for {n} rows")
    return {"pred": label}


def run(in_dir: Path, out_dir: Path, mode: str) -> dict:
    result: dict = {"status": "error", "mode": mode, "stage": "start", "timings": {}, "versions": _versions()}
    t0 = time.perf_counter()
    # Libraries such as CatBoost write log folders into the working directory. Give them a
    # private, writable scratch folder (the sandbox's own folders are read-only).
    os.chdir(tempfile.mkdtemp(prefix="dsagent-work-"))
    try:
        result["stage"] = "load_task"
        task = json.loads((in_dir / "task.json").read_text(encoding="utf-8"))

        result["stage"] = "import_pipeline"
        module = _load_pipeline_module(in_dir / "pipeline.py")

        result["stage"] = "load_data"
        train = pd.read_parquet(in_dir / "train.parquet")
        y = train.pop(TARGET).to_numpy()
        X = _features(train, task)

        if mode == "cv":
            folds = json.loads((in_dir / "folds.json").read_text(encoding="utf-8"))
            parts = []
            for i, (tr, va) in enumerate(folds):
                tr, va = np.asarray(tr, dtype=int), np.asarray(va, dtype=int)
                result["stage"] = f"build_pipeline:fold{i}"
                est = module.build_pipeline(dict(task))
                result["stage"] = f"fit:fold{i}"
                t = time.perf_counter()
                est.fit(X.iloc[tr], y[tr])
                result["timings"][f"fit_fold{i}"] = round(time.perf_counter() - t, 3)
                result["stage"] = f"predict:fold{i}"
                preds = _predict(est, X.iloc[va], task)
                part = pd.DataFrame(preds)
                part.insert(0, "row", va)
                part.insert(1, "fold", i)
                parts.append(part)
            result["stage"] = "write_output"
            pd.concat(parts, ignore_index=True).to_parquet(out_dir / "oof.parquet", index=False)

        elif mode == "fit_predict":
            result["stage"] = "build_pipeline"
            est = module.build_pipeline(dict(task))
            result["stage"] = "fit"
            t = time.perf_counter()
            est.fit(X, y)
            result["timings"]["fit"] = round(time.perf_counter() - t, 3)
            result["stage"] = "predict"
            Xp = _features(pd.read_parquet(in_dir / "predict.parquet"), task)
            part = pd.DataFrame(_predict(est, Xp, task))
            part.insert(0, "row", np.arange(len(Xp)))
            result["stage"] = "write_output"
            part.to_parquet(out_dir / "preds.parquet", index=False)
        else:
            raise ValueError(f"unknown mode {mode!r}")

        result["status"] = "ok"
        result["stage"] = "done"
    except BaseException as e:  # noqa: BLE001 - report every failure, incl. SystemExit
        result["error"] = f"{type(e).__name__}: {e}"[:2000]
        result["traceback"] = traceback.format_exc()[-6000:]
    result["timings"]["total"] = round(time.perf_counter() - t0, 3)
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mode", required=True, choices=["cv", "fit_predict"])
    a = p.parse_args(argv)
    res = run(Path(a.in_dir), Path(a.out_dir), a.mode)
    return 0 if res["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
