"""Compact, text-only data profile for the LLM prompt.

Built from the DEV rows only: the holdout does not influence anything the
agent sees, not even summary statistics. No raw rows are included, only
aggregates, which also keeps the prompt small (free-tier token budgets).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TARGET_COL
from .metrics import get_metric
from .store import RunStore

MAX_COLUMNS = 60
TOP_LEVELS = 5


def _fmt(x: float) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "nan"
    ax = abs(x)
    if ax != 0 and (ax >= 1e6 or ax < 1e-3):
        return f"{x:.3g}"
    return f"{x:,.4g}" if ax >= 1000 else f"{x:.4g}"


def _numeric(s: pd.Series) -> str:
    v = s.dropna().astype(float)
    if v.empty:
        return "all missing"
    q = v.quantile([0.0, 0.5, 1.0]).to_list()
    skew = float(v.skew()) if len(v) > 2 else 0.0
    return f"mean {_fmt(v.mean())}, std {_fmt(v.std())}, min {_fmt(q[0])}, median {_fmt(q[1])}, max {_fmt(q[2])}, skew {skew:.2f}"


def _categorical(s: pd.Series) -> str:
    vc = s.value_counts(normalize=True, dropna=True)
    top = ", ".join(f"{str(k)[:30]} {p:.0%}" for k, p in vc.head(TOP_LEVELS).items())
    more = f", +{len(vc) - TOP_LEVELS} more" if len(vc) > TOP_LEVELS else ""
    return f"top: {top}{more}"


def _datetime(s: pd.Series) -> str:
    v = pd.to_datetime(s.dropna())
    if v.empty:
        return "all missing"
    return f"range {v.min():%Y-%m-%d} .. {v.max():%Y-%m-%d}"


def _text(s: pd.Series) -> str:
    lens = s.dropna().astype(str).str.len()
    return f"free text, mean length {lens.mean():.0f} chars" if len(lens) else "all missing"


def task_summary(store: RunStore) -> str:
    spec = store.spec
    m = get_metric(spec.metric)
    dev_y = store.load_dev_y()
    lines = [
        f"- type: {spec.task_type} {'classification' if spec.is_classification else ''}".rstrip(),
        f"- target: {spec.target!r}",
        f"- metric: {spec.metric} ({'higher' if m.greater_is_better else 'lower'} is better)"
        f"{', needs predict_proba' if m.needs_proba else ''}",
        f"- training rows available to you (dev set): {len(dev_y)}; "
        f"{store.plan.n_folds} fixed CV folds, {spec.split_strategy} split",
    ]
    if spec.is_classification:
        counts = np.bincount(dev_y.astype(int), minlength=spec.n_classes)
        dist = ", ".join(f"{c} = {lab!r} ({n / counts.sum():.1%})"
                         for c, (lab, n) in enumerate(zip(spec.class_labels, counts)))
        lines.append(f"- classes (encoded id = original label): {dist}")
    else:
        lines.append(f"- target distribution: {_numeric(pd.Series(dev_y))}")
    if spec.time_col:
        lines.append(f"- time column: {spec.time_col!r} (folds train on the past only)")
    if spec.group_col:
        lines.append(f"- group column: {spec.group_col!r} (groups never cross folds; do not use it as a feature)")
    return "\n".join(lines)


def column_profile(store: RunStore) -> str:
    spec = store.spec
    dev = pd.read_parquet(store.shared_dir / "dev.parquet")
    roles = spec.roles
    order = [("numeric", roles.numeric), ("categorical", roles.categorical),
             ("datetime", roles.datetime), ("text", roles.text)]
    lines = ["name | role | missing | unique | summary"]
    shown = 0
    for role, cols in order:
        for col in cols:
            if shown >= MAX_COLUMNS:
                break
            s = dev[col]
            summary = {"numeric": _numeric, "categorical": _categorical,
                       "datetime": _datetime, "text": _text}[role](s)
            lines.append(f"{col} | {role} | {s.isna().mean():.1%} | {s.nunique(dropna=True)} | {summary}")
            shown += 1
    n_feat = len(roles.features())
    if n_feat > MAX_COLUMNS:
        lines.append(f"... {n_feat - MAX_COLUMNS} more feature columns not shown")
    ignored = roles.id + roles.constant
    if ignored:
        lines.append(f"ignored (ids/constants, not features): {', '.join(ignored)}")
    return "\n".join(lines)


def describe(store: RunStore) -> str:
    return f"## Task\n{task_summary(store)}\n\n## Columns (dev rows only)\n{column_profile(store)}"


__all__ = ["describe", "task_summary", "column_profile", "TARGET_COL"]
