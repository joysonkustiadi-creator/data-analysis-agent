"""Keep-or-revert decision for the improve loop.

Every candidate is scored on the same folds as the current best, so the
comparison is paired: fold i of the candidate against fold i of the best.
A change is kept only if it wins on most folds AND improves the mean. This
stops the loop from keeping changes that were merely lucky.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .evaluate import EvalResult


@dataclass
class Decision:
    keep: bool
    mean_delta: float  # positive = candidate better, in the metric's own units
    wins: int
    n_folds: int
    required_wins: int
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def decide(
    candidate: EvalResult,
    best: EvalResult,
    min_win_frac: float = 0.8,
    min_mean_delta: float = 0.0,
) -> Decision:
    if not candidate.ok:
        return Decision(False, float("nan"), 0, 0, 0, f"candidate failed: {candidate.status}")
    if not best.ok:
        return Decision(True, float("nan"), 0, 0, 0, "no valid best yet")
    if candidate.metric != best.metric:
        raise ValueError("cannot compare results with different metrics")
    c, b = np.asarray(candidate.fold_scores), np.asarray(best.fold_scores)
    if len(c) != len(b):
        raise ValueError("cannot compare results with different numbers of folds")

    deltas = (c - b) if best.greater_is_better else (b - c)
    k = len(deltas)
    wins = int((deltas > 0).sum())
    required = math.ceil(min_win_frac * k)
    mean_delta = float(deltas.mean())

    if mean_delta <= min_mean_delta:
        return Decision(False, mean_delta, wins, k, required,
                        f"mean did not improve (Δ = {mean_delta:+.5f})")
    if wins < required:
        return Decision(False, mean_delta, wins, k, required,
                        f"better on only {wins}/{k} folds (need {required}); likely noise")
    return Decision(True, mean_delta, wins, k, required,
                    f"better on {wins}/{k} folds, mean Δ = {mean_delta:+.5f}")
