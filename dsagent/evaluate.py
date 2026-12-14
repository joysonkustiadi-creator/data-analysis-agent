"""Host-side evaluation: stage inputs, run the sandbox, score its predictions.

The sandbox only ever returns predictions. Every score is computed here,
from label copies that the sandbox never controls.

Three entry points:
  evaluate_cv     - candidate pipeline on the fixed CV folds (the loop's signal)
  score_holdout   - best pipeline on the locked holdout, ONCE per run
  predict_test    - refit on all labelled rows, predict test.csv -> submission
"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from .config import DEFAULT_LIMITS, TARGET_COL
from .executors import ExecResult, Executor
from .metrics import Predictions, bootstrap_ci, get_metric, score
from .store import HoldoutAlreadyScored, RunStore


@dataclass
class EvalResult:
    eval_id: str
    kind: str
    status: str  # ok | error | timeout | invalid
    metric: str
    greater_is_better: bool
    fold_scores: list[float] = field(default_factory=list)
    mean: Optional[float] = None
    std: Optional[float] = None
    duration_s: float = 0.0
    executor: str = ""
    label: str = ""
    error: Optional[str] = None
    stage: Optional[str] = None
    traceback_tail: Optional[str] = None
    stderr_tail: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def summary(self) -> str:
        if not self.ok:
            return f"{self.status.upper()} at {self.stage}: {self.error}"
        return f"{self.metric} = {self.mean:.4f} ± {self.std:.4f} over {len(self.fold_scores)} folds"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HoldoutResult:
    eval_id: str
    status: str
    metric: str
    score: Optional[float] = None
    ci95: Optional[tuple[float, float]] = None
    n_rows: int = 0
    cv_mean: Optional[float] = None
    gap: Optional[float] = None  # how much worse holdout is than CV (positive = worse)
    error: Optional[str] = None
    pipeline_label: str = ""     # which pipeline this holdout score belongs to

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InvalidPredictions(ValueError):
    pass


# ----------------------------------------------------------------------------- sandbox plumbing

Source = Union[Path, pd.DataFrame]


def _run_sandbox(
    store: RunStore,
    kind: str,
    mode: str,
    pipeline_code: str,
    executor: Executor,
    inputs: dict[str, Source],
    timeout_s: Optional[int],
) -> tuple[str, Path, ExecResult, dict]:
    """Create a fresh eval folder, stage exactly ``inputs``, run, read result.json."""
    eval_id, in_dir, out_dir = store.new_eval(kind)
    shutil.copy2(store.shared_dir / "task.json", in_dir / "task.json")
    (in_dir / "pipeline.py").write_text(pipeline_code, encoding="utf-8")
    for name, src in inputs.items():
        if isinstance(src, pd.DataFrame):
            src.to_parquet(in_dir / name, index=False)
        else:
            shutil.copy2(src, in_dir / name)
    res = executor.run(in_dir, out_dir, mode, timeout_s or DEFAULT_LIMITS.eval_timeout_s)
    rp = out_dir / "result.json"
    try:
        runner = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    except (json.JSONDecodeError, OSError):
        runner = {}
    versions = runner.get("versions")
    if isinstance(versions, dict) and versions and store.state.get("sandbox_versions") != versions:
        store.update_state(sandbox_versions={str(k): str(v) for k, v in versions.items()})
    return eval_id, out_dir, res, runner


def _failure(res: ExecResult, runner: dict) -> tuple[str, str, Optional[str], Optional[str]]:
    """(status, error, stage, traceback) for a sandbox run that did not succeed."""
    if res.timed_out:
        return "timeout", f"exceeded the time limit after {res.duration_s:.0f}s", runner.get("stage"), None
    if not runner:
        return ("error", "the sandbox produced no result (it crashed or was killed)", None,
                res.stderr_tail or None)
    return "error", runner.get("error", "unknown error"), runner.get("stage"), runner.get("traceback")


def _read_predictions(
    df: pd.DataFrame, rows: np.ndarray, task_type: str, n_classes: Optional[int], needs_proba: bool
) -> Predictions:
    """Select and validate predictions for ``rows``. Sandbox output is untrusted."""
    if "row" not in df:
        raise InvalidPredictions("output has no 'row' column")
    if df["row"].duplicated().any():
        raise InvalidPredictions("duplicate predictions for the same row")
    by_row = df.set_index("row")
    missing = np.setdiff1d(rows, by_row.index.to_numpy())
    if len(missing):
        raise InvalidPredictions(f"{len(missing)} rows have no prediction")
    sub = by_row.loc[rows]

    if task_type == "regression":
        if "value" not in sub:
            raise InvalidPredictions("regression output has no 'value' column")
        v = sub["value"].to_numpy(dtype=float)
        if not np.isfinite(v).all():
            raise InvalidPredictions("predictions contain NaN or infinity")
        return Predictions(value=v)

    k = int(n_classes)
    cols = [f"p_{c}" for c in range(k)]
    proba = None
    if all(c in sub for c in cols):
        proba = sub[cols].to_numpy(dtype=float)
        if not np.isfinite(proba).all() or (proba < -1e-9).any() or (proba > 1 + 1e-9).any():
            raise InvalidPredictions("probabilities must be finite and within [0, 1]")
        if (proba.sum(axis=1) <= 0).any():
            raise InvalidPredictions("some rows have all-zero probabilities")
    elif needs_proba:
        raise InvalidPredictions("the metric needs probabilities but none were returned")
    if "pred" not in sub:
        raise InvalidPredictions("classification output has no 'pred' column")
    label = sub["pred"].to_numpy()
    if not np.isin(label, np.arange(k)).all():
        raise InvalidPredictions("predicted labels are outside the known classes")
    return Predictions(label=label.astype(int), proba=proba)


# ----------------------------------------------------------------------------- CV


def evaluate_cv(
    store: RunStore,
    pipeline_code: str,
    executor: Executor,
    timeout_s: Optional[int] = None,
    label: str = "",
) -> EvalResult:
    """Cross-validate a candidate pipeline on the run's fixed folds."""
    spec = store.spec
    m = get_metric(spec.metric)
    eval_id, out_dir, res, runner = _run_sandbox(
        store, "cv", "cv", pipeline_code, executor,
        {"train.parquet": store.shared_dir / "dev.parquet", "folds.json": store.shared_dir / "folds.json"},
        timeout_s,
    )
    result = EvalResult(
        eval_id, "cv", "error", spec.metric, m.greater_is_better,
        duration_s=round(res.duration_s, 2), executor=executor.name, label=label,
        stderr_tail=res.stderr_tail or None,
    )
    if res.timed_out or runner.get("status") != "ok":
        result.status, result.error, result.stage, result.traceback_tail = _failure(res, runner)
    else:
        try:
            oof = pd.read_parquet(out_dir / "oof.parquet")
            y = store.load_dev_y()  # host copy, not the one the sandbox saw
            scores = []
            for i, (_, va) in enumerate(store.plan.folds):
                va = np.asarray(va, dtype=int)
                preds = _read_predictions(oof[oof["fold"] == i], va, spec.task_type, spec.n_classes, m.needs_proba)
                scores.append(score(spec.metric, y[va], preds, spec.n_classes))
            result.fold_scores = [round(float(s), 6) for s in scores]
            result.mean = float(np.mean(scores))
            result.std = float(np.std(scores))
            result.status = "ok"
        except (InvalidPredictions, ValueError, KeyError, OSError) as e:
            result.status, result.error, result.stage = "invalid", str(e), "host_scoring"

    store.log({"event": "eval_cv", **{k: v for k, v in result.to_dict().items()
                                       if k not in ("traceback_tail", "stderr_tail")}})
    return result


# ----------------------------------------------------------------------------- holdout


def score_holdout(
    store: RunStore,
    pipeline_code: str,
    executor: Executor,
    cv_mean: Optional[float] = None,
    timeout_s: Optional[int] = None,
    n_boot: int = 1000,
    label: str = "",
) -> HoldoutResult:
    """Fit on the dev rows, predict the holdout features, score on the host.

    Allowed once per run. Looking at the holdout repeatedly would turn it into
    another validation set and its score would stop being honest.
    """
    if store.state["holdout_scored"]:
        raise HoldoutAlreadyScored(
            "the holdout of this run was already scored; start a new run for a fresh, honest estimate"
        )
    spec = store.spec
    m = get_metric(spec.metric)
    X_hold, y_hold = store.load_holdout()  # labels stay in this process
    eval_id, out_dir, res, runner = _run_sandbox(
        store, "holdout", "fit_predict", pipeline_code, executor,
        {"train.parquet": store.shared_dir / "dev.parquet", "predict.parquet": X_hold},
        timeout_s,
    )
    out = HoldoutResult(eval_id, "error", spec.metric, n_rows=len(y_hold), cv_mean=cv_mean, pipeline_label=label)
    if res.timed_out or runner.get("status") != "ok":
        out.status, out.error, _, _ = _failure(res, runner)
    else:
        try:
            preds = _read_predictions(pd.read_parquet(out_dir / "preds.parquet"), np.arange(len(y_hold)),
                                      spec.task_type, spec.n_classes, m.needs_proba)
            out.score = score(spec.metric, y_hold, preds, spec.n_classes)
            out.ci95 = bootstrap_ci(spec.metric, y_hold, preds, spec.n_classes, n_boot=n_boot, seed=spec.seed)
            if cv_mean is not None:
                out.gap = (cv_mean - out.score) if m.greater_is_better else (out.score - cv_mean)
            out.status = "ok"
        except (InvalidPredictions, ValueError, KeyError, OSError) as e:
            out.status, out.error = "invalid", str(e)

    # Only a successful scoring "uses up" the holdout; a crash revealed nothing.
    if out.ok:
        store.update_state(holdout_scored=True, holdout_result=out.to_dict())
    store.log({"event": "holdout", **out.to_dict()})
    return out


# ----------------------------------------------------------------------------- test predictions


def predict_test(
    store: RunStore,
    pipeline_code: str,
    executor: Executor,
    out_path: Optional[Path] = None,
    timeout_s: Optional[int] = None,
) -> Path:
    """Refit on ALL labelled rows (dev + holdout) and write submission.csv.

    Only allowed after the holdout was scored, so the honest score is
    recorded before the holdout labels are used for training.
    """
    if not store.state["holdout_scored"]:
        raise RuntimeError("score the holdout first (it is the honest estimate for this model)")
    test = store.load_test()
    if test is None:
        raise RuntimeError("this run has no test file")
    eval_id, preds = fit_all_predict_test(store, pipeline_code, executor, timeout_s)
    sub = build_submission(store, test, preds)
    out_path = Path(out_path) if out_path else store.root / "submission.csv"
    sub.to_csv(out_path, index=False)
    store.log({"event": "predict_test", "eval_id": eval_id, "path": str(out_path), "rows": len(sub)})
    return out_path


def fit_all_predict_test(
    store: RunStore, pipeline_code: str, executor: Executor, timeout_s: Optional[int] = None
) -> tuple[str, Predictions]:
    """Fit on every labelled row (dev + holdout) and predict the test features.

    Callers must make sure the holdout was already scored (predict_test does), or
    that the holdout is not used as an estimate at all (the benchmark baselines).
    """
    test = store.load_test()
    if test is None:
        raise RuntimeError("this run has no test file")
    spec = store.spec
    m = get_metric(spec.metric)
    dev = pd.read_parquet(store.shared_dir / "dev.parquet")
    hold = pd.read_parquet(store.host_dir / "holdout.parquet")
    full = pd.concat([dev, hold], ignore_index=True)
    eval_id, out_dir, res, runner = _run_sandbox(
        store, "test", "fit_predict", pipeline_code, executor,
        {"train.parquet": full, "predict.parquet": test}, timeout_s,
    )
    if res.timed_out or runner.get("status") != "ok":
        status, err, stage, _ = _failure(res, runner)
        raise RuntimeError(f"test prediction failed ({status} at {stage}): {err}")
    preds = _read_predictions(pd.read_parquet(out_dir / "preds.parquet"), np.arange(len(test)),
                              spec.task_type, spec.n_classes, m.needs_proba)
    return eval_id, preds


def load_test_predictions(store: RunStore) -> Optional[Predictions]:
    """Predictions behind the latest submission.csv of a run (None if there is none)."""
    events = [e for e in store.read_log() if e["event"] == "predict_test"]
    if not events:
        return None
    spec = store.spec
    m = get_metric(spec.metric)
    df = pd.read_parquet(store.evals_dir / events[-1]["eval_id"] / "out" / "preds.parquet")
    return _read_predictions(df, np.arange(len(df)), spec.task_type, spec.n_classes, m.needs_proba)


def build_submission(store: RunStore, test: pd.DataFrame, preds: Predictions) -> pd.DataFrame:
    """Format predictions like the sample submission, or a sensible default."""
    spec = store.spec
    m = get_metric(spec.metric)
    id_col = store.state.get("submission_id_col")
    sample = store.load_sample_submission()

    sub = pd.DataFrame()
    if id_col and id_col in test:
        sub[id_col] = test[id_col].to_numpy()
    else:
        sub["row_id"] = np.arange(len(test))

    if spec.task_type == "regression":
        sub[_out_name(sample, spec.target)] = preds.value
        return sub

    labels = spec.class_labels
    decoded = np.array(labels, dtype=object)[preds.label]
    sample_cols = list(sample.columns[1:]) if sample is not None else []
    if sample_cols and preds.proba is not None and set(sample_cols) == {str(v) for v in labels}:
        for c, lab in enumerate(labels):  # one probability column per class
            sub[str(lab)] = preds.proba[:, c]
        return sub[[sub.columns[0]] + sample_cols]

    name = _out_name(sample, spec.target)
    if m.needs_proba and preds.proba is not None:
        if spec.task_type == "binary":
            sub[name] = preds.proba[:, 1]  # probability of class labels[1]
        else:
            for c, lab in enumerate(labels):
                sub[str(lab)] = preds.proba[:, c]
    else:
        sub[name] = decoded
    return sub


def _out_name(sample: Optional[pd.DataFrame], default: str) -> str:
    if sample is not None and len(sample.columns) == 2:
        return str(sample.columns[1])
    return default


def load_pipeline_code(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


__all__ = [
    "EvalResult", "HoldoutResult", "InvalidPredictions", "evaluate_cv", "score_holdout",
    "predict_test", "build_submission", "load_pipeline_code", "TARGET_COL",
]
