"""Keep-or-revert decision for the improve loop.

Every candidate is scored on the same folds as the current best, so the
comparison is paired: fold i of the candidate against fold i of the best.

A plain paired t-test on CV folds is too optimistic: the folds' training sets
overlap, so their scores are positively correlated. We use the corrected
resampled t-test of Nadeau & Bengio (2003), which inflates the variance by the
validation/training size ratio:

    t = mean(d) / sqrt( (1/k + n_val/n_train) * var(d) ),   df = k - 1

A change is kept only if the mean improves AND the one-sided p-value is below
alpha (default 0.10). Small, noise-level "gains" are reverted.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from .config import DEFAULT_ALPHA
from .evaluate import EvalResult


@dataclass
class Decision:
    keep: bool
    mean_delta: float  # positive = candidate better, in the metric's own units
    wins: int
    n_folds: int
    t_stat: float
    p_value: float
    alpha: float
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def corrected_paired_test(deltas: np.ndarray, test_train_ratio: float) -> tuple[float, float]:
    """(t, one-sided p) for H1: mean(deltas) > 0, Nadeau-Bengio corrected."""
    d = np.asarray(deltas, dtype=float)
    k = len(d)
    mean = float(d.mean())
    sd = float(d.std(ddof=1)) if k > 1 else 0.0
    if sd == 0.0:
        t = math.inf if mean > 0 else (-math.inf if mean < 0 else 0.0)
        return t, (0.0 if mean > 0 else 1.0 if mean < 0 else 0.5)
    se = math.sqrt((1.0 / k + test_train_ratio) * sd ** 2)
    t = mean / se
    return float(t), float(stats.t.sf(t, df=k - 1))


def decide(
    candidate: EvalResult,
    best: EvalResult,
    alpha: float = DEFAULT_ALPHA,
    test_train_ratio: float = 0.25,
    min_mean_delta: float = 0.0,
) -> Decision:
    nan = float("nan")
    if not candidate.ok:
        return Decision(False, nan, 0, 0, nan, nan, alpha, f"candidate failed: {candidate.status}")
    if not best.ok:
        return Decision(True, nan, 0, 0, nan, nan, alpha, "no valid best yet")
    if candidate.metric != best.metric:
        raise ValueError("cannot compare results with different metrics")
    c, b = np.asarray(candidate.fold_scores), np.asarray(best.fold_scores)
    if len(c) != len(b):
        raise ValueError("cannot compare results with different numbers of folds")

    deltas = (c - b) if best.greater_is_better else (b - c)
    k = len(deltas)
    wins = int((deltas > 0).sum())
    mean_delta = float(deltas.mean())
    t, p = corrected_paired_test(deltas, test_train_ratio)
    evidence = f"Δ {mean_delta:+.5f}, better on {wins}/{k} folds, p = {p:.3f}"

    if mean_delta <= min_mean_delta:
        return Decision(False, mean_delta, wins, k, t, p, alpha, f"no improvement ({evidence})")
    if p >= alpha:
        return Decision(False, mean_delta, wins, k, t, p, alpha,
                        f"not significant ({evidence}; needs p < {alpha:g}); likely noise")
    return Decision(True, mean_delta, wins, k, t, p, alpha, f"significant improvement ({evidence})")
