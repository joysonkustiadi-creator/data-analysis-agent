"""Stage 2: carve the holdout and fix the CV folds, once, before any modelling.

The split follows the data's structure:
  * random - stratified for classification
  * group  - no group appears on both sides of any split
  * time   - the holdout is the latest period; every fold trains on the past

Random and group splits are repeated (default 2 x 5 folds) with different
shuffles, so the keep/revert test gets more paired comparisons. The holdout is
the same for every repeat. Time splits cannot be reshuffled and use one repeat.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from .task import TaskSpec


class SplitError(ValueError):
    pass


@dataclass
class SplitPlan:
    strategy: str
    seed: int
    holdout_idx: list[int]  # row positions in the cleaned train frame
    dev_idx: list[int]  # row positions in the cleaned train frame
    folds: list[tuple[list[int], list[int]]]  # positions within the dev frame, all repeats
    notes: list[str]
    n_repeats: int = 1

    @property
    def n_fits(self) -> int:
        """Model fits per evaluation (folds x repeats)."""
        return len(self.folds)

    @property
    def n_folds(self) -> int:
        """Folds per repeat."""
        return len(self.folds) // max(self.n_repeats, 1)

    def describe(self) -> str:
        return (f"{self.n_folds} folds x {self.n_repeats} repeats" if self.n_repeats > 1
                else f"{self.n_folds} folds")

    def test_train_ratio(self) -> float:
        """Average validation/training size ratio (used by the corrected t-test)."""
        r = [len(va) / max(len(tr), 1) for tr, va in self.folds]
        return float(np.mean(r)) if r else 0.25

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SplitPlan":
        d = dict(d)
        d["folds"] = [(list(tr), list(va)) for tr, va in d["folds"]]
        return cls(**d)


def make_split(df: pd.DataFrame, spec: TaskSpec) -> SplitPlan:
    if spec.split_strategy == "time":
        return _time_split(df, spec)
    if spec.split_strategy == "group":
        return _group_split(df, spec)
    return _random_split(df, spec)


def _as_lists(folds) -> list[tuple[list[int], list[int]]]:
    return [(sorted(map(int, tr)), sorted(map(int, va))) for tr, va in folds]


# ----------------------------------------------------------------------------- random


def _random_split(df: pd.DataFrame, spec: TaskSpec) -> SplitPlan:
    notes: list[str] = []
    y = df[spec.target].to_numpy()
    pos = np.arange(len(df))
    strat = y if spec.is_classification else None
    dev_idx, hold_idx = train_test_split(
        pos, test_size=spec.holdout_frac, random_state=spec.seed, stratify=strat
    )
    dev_idx, hold_idx = np.sort(dev_idx), np.sort(hold_idx)
    y_dev = y[dev_idx]

    k = spec.n_folds
    if spec.is_classification:
        min_count = int(np.bincount(y_dev.astype(int)).min())
        if min_count < 2:
            raise SplitError("a class has fewer than 2 rows after carving the holdout")
        if min_count < k:
            notes.append(f"reduced folds from {k} to {min_count} because a class is very rare")
            k = min_count
    folds = []
    for r in range(spec.n_repeats):
        if spec.is_classification:
            cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=spec.seed + r)
            folds += _as_lists(cv.split(np.zeros(len(dev_idx)), y_dev))
        else:
            cv = KFold(n_splits=k, shuffle=True, random_state=spec.seed + r)
            folds += _as_lists(cv.split(np.zeros(len(dev_idx))))
    return SplitPlan("random", spec.seed, hold_idx.tolist(), dev_idx.tolist(), folds, notes, spec.n_repeats)


# ----------------------------------------------------------------------------- group


def _group_split(df: pd.DataFrame, spec: TaskSpec) -> SplitPlan:
    notes: list[str] = []
    groups = df[spec.group_col]
    if groups.isna().any():
        notes.append(f"{int(groups.isna().sum())} rows with a missing group were treated as one group")
        groups = groups.astype(object).where(groups.notna(), "__missing_group__")
    groups = groups.astype(str).to_numpy()
    n_groups = len(np.unique(groups))
    if n_groups < 4:
        raise SplitError(f"group column {spec.group_col!r} has only {n_groups} groups; need at least 4")

    pos = np.arange(len(df))
    gss = GroupShuffleSplit(n_splits=1, test_size=spec.holdout_frac, random_state=spec.seed)
    dev_idx, hold_idx = next(gss.split(pos, groups=groups))
    dev_idx, hold_idx = np.sort(dev_idx), np.sort(hold_idx)

    g_dev = groups[dev_idx]
    y_dev = df[spec.target].to_numpy()[dev_idx]
    k = min(spec.n_folds, len(np.unique(g_dev)))
    if k < 2:
        raise SplitError("not enough groups left for cross-validation")
    if k < spec.n_folds:
        notes.append(f"reduced folds to {k} (number of groups)")
    folds = []
    for r in range(spec.n_repeats):
        if spec.is_classification:
            cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=spec.seed + r)
            folds += _as_lists(cv.split(np.zeros(len(dev_idx)), y_dev, groups=g_dev))
        else:
            folds += _as_lists(_shuffled_group_folds(g_dev, k, spec.seed + r))
    return SplitPlan("group", spec.seed, hold_idx.tolist(), dev_idx.tolist(), folds, notes, spec.n_repeats)


def _shuffled_group_folds(groups: np.ndarray, k: int, seed: int):
    """Assign whole groups to k folds at random (GroupKFold cannot be reshuffled)."""
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.unique(groups))
    fold_of = {g: i % k for i, g in enumerate(uniq)}
    assign = np.array([fold_of[g] for g in groups])
    pos = np.arange(len(groups))
    return [(pos[assign != f], pos[assign == f]) for f in range(k)]


# ----------------------------------------------------------------------------- time


def _time_split(df: pd.DataFrame, spec: TaskSpec) -> SplitPlan:
    """Split on unique timestamps so equal times never land on both sides."""
    notes: list[str] = []
    t = pd.to_datetime(df[spec.time_col])
    if t.isna().any():
        raise SplitError(f"time column {spec.time_col!r} has {int(t.isna().sum())} missing values")
    order = np.argsort(t.to_numpy(), kind="stable")
    t_sorted = t.to_numpy()[order]
    uniq = np.unique(t_sorted)
    if len(uniq) < spec.n_folds + 2:
        raise SplitError("too few distinct timestamps for a time-based split")

    n_hold_target = math.ceil(spec.holdout_frac * len(df))
    cut_time = t_sorted[len(df) - n_hold_target]
    # Rows at or after the cut go to the holdout; ties stay together.
    hold_mask = t_sorted >= cut_time
    if hold_mask.all():
        raise SplitError("all rows share the latest timestamp; cannot carve a time holdout")
    hold_idx = order[hold_mask]
    dev_idx = order[~hold_mask]  # in time order
    if len(hold_idx) != n_hold_target:
        notes.append(f"holdout has {len(hold_idx)} rows (kept equal timestamps together)")

    t_dev = t_sorted[~hold_mask]
    dev_uniq = np.unique(t_dev)
    k = spec.n_folds
    if len(dev_uniq) < k + 1:
        raise SplitError("too few distinct timestamps before the holdout for time-based folds")
    folds = []
    for tr_u, va_u in TimeSeriesSplit(n_splits=k).split(dev_uniq):
        tr_times, va_times = dev_uniq[tr_u], dev_uniq[va_u]
        tr = np.where(np.isin(t_dev, tr_times))[0]
        va = np.where(np.isin(t_dev, va_times))[0]
        folds.append((tr, va))
    notes.append("time folds use an expanding window; the earliest rows are never validated")
    if spec.n_repeats > 1:
        notes.append("time-based folds cannot be reshuffled, so CV is not repeated")
    return SplitPlan(
        "time", spec.seed, sorted(map(int, hold_idx)), [int(i) for i in dev_idx], _as_lists(folds), notes
    )
