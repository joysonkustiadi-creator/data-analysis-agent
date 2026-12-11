"""Metric registry. All scoring happens on the host, never inside a sandbox."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from sklearn import metrics as skm


@dataclass(frozen=True)
class Predictions:
    """Predictions for a set of rows.

    Classification: ``label`` (encoded class ids) and, when available,
    ``proba`` with shape (n_rows, n_classes). Regression: ``value``.
    """

    label: Optional[np.ndarray] = None
    proba: Optional[np.ndarray] = None
    value: Optional[np.ndarray] = None

    def subset(self, idx: np.ndarray) -> "Predictions":
        return Predictions(
            label=None if self.label is None else self.label[idx],
            proba=None if self.proba is None else self.proba[idx],
            value=None if self.value is None else self.value[idx],
        )


@dataclass(frozen=True)
class MetricDef:
    name: str
    task_types: frozenset[str]
    greater_is_better: bool
    needs_proba: bool
    fn: Callable[[np.ndarray, Predictions, Optional[int]], float]
    description: str


def _proba(p: Predictions) -> np.ndarray:
    if p.proba is None:
        raise ValueError("this metric needs probabilities (predict_proba)")
    P = np.clip(np.asarray(p.proba, dtype=float), 1e-15, 1.0)
    return P / P.sum(axis=1, keepdims=True)


def _auc_binary(y, p, k):
    return float(skm.roc_auc_score(y, _proba(p)[:, 1]))


def _auc_ovr_macro(y, p, k):
    """Macro one-vs-rest AUC over the classes that appear in ``y``.

    Classes absent from ``y`` are skipped, so a fold that happens to miss a
    rare class still gets a well-defined score.
    """
    P = _proba(p)
    scores = []
    for c in range(P.shape[1]):
        pos = y == c
        if pos.all() or not pos.any():
            continue
        scores.append(skm.roc_auc_score(pos, P[:, c]))
    if not scores:
        raise ValueError("AUC is undefined: only one class present")
    return float(np.mean(scores))


def _log_loss(y, p, k):
    P = _proba(p)
    return float(skm.log_loss(y, P, labels=list(range(P.shape[1]))))


def _accuracy(y, p, k):
    return float(skm.accuracy_score(y, p.label))


def _balanced_accuracy(y, p, k):
    return float(skm.balanced_accuracy_score(y, p.label))


def _f1_binary(y, p, k):
    return float(skm.f1_score(y, p.label, pos_label=1, zero_division=0))


def _f1_macro(y, p, k):
    return float(skm.f1_score(y, p.label, average="macro", zero_division=0))


def _rmse(y, p, k):
    return float(np.sqrt(np.mean((np.asarray(y, float) - p.value) ** 2)))


def _mae(y, p, k):
    return float(np.mean(np.abs(np.asarray(y, float) - p.value)))


def _r2(y, p, k):
    return float(skm.r2_score(y, p.value))


_B = frozenset({"binary"})
_M = frozenset({"multiclass"})
_C = frozenset({"binary", "multiclass"})
_R = frozenset({"regression"})

METRICS: dict[str, MetricDef] = {
    m.name: m
    for m in [
        MetricDef("roc_auc", _B, True, True, _auc_binary, "Area under the ROC curve"),
        MetricDef("roc_auc_ovr", _M, True, True, _auc_ovr_macro, "Macro one-vs-rest AUC"),
        MetricDef("log_loss", _C, False, True, _log_loss, "Cross-entropy of predicted probabilities"),
        MetricDef("accuracy", _C, True, False, _accuracy, "Share of correct labels"),
        MetricDef("balanced_accuracy", _C, True, False, _balanced_accuracy, "Mean recall per class"),
        MetricDef("f1", _B, True, False, _f1_binary, "F1 of the positive class"),
        MetricDef("f1_macro", _M, True, False, _f1_macro, "Unweighted mean F1 over classes"),
        MetricDef("rmse", _R, False, False, _rmse, "Root mean squared error"),
        MetricDef("mae", _R, False, False, _mae, "Mean absolute error"),
        MetricDef("r2", _R, True, False, _r2, "Coefficient of determination"),
    ]
}

DEFAULT_METRIC = {"binary": "roc_auc", "multiclass": "roc_auc_ovr", "regression": "rmse"}


def get_metric(name: str) -> MetricDef:
    try:
        return METRICS[name]
    except KeyError:
        raise ValueError(f"unknown metric {name!r}; choose from {sorted(METRICS)}") from None


def metrics_for(task_type: str) -> list[str]:
    return [n for n, m in METRICS.items() if task_type in m.task_types]


def score(metric: str, y_true: np.ndarray, preds: Predictions, n_classes: Optional[int] = None) -> float:
    return get_metric(metric).fn(np.asarray(y_true), preds, n_classes)


def bootstrap_ci(
    metric: str,
    y_true: np.ndarray,
    preds: Predictions,
    n_classes: Optional[int] = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Optional[tuple[float, float]]:
    """Percentile bootstrap confidence interval for a metric.

    Resamples where the metric is undefined (e.g. one class only) are skipped.
    Returns None when too few valid resamples remain.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(score(metric, y_true[idx], preds.subset(idx), n_classes))
        except ValueError:
            continue
    if len(vals) < n_boot * 0.5:
        return None
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
