import math

import numpy as np
import pytest

from dsagent.compare import corrected_paired_test, decide
from dsagent.evaluate import EvalResult


def res(scores, greater=True, status="ok", metric="roc_auc"):
    return EvalResult("e", "cv", status, metric, greater, fold_scores=list(scores),
                      mean=float(np.mean(scores)) if len(scores) else None, std=0.0)


BEST = [0.80, 0.79, 0.81, 0.80, 0.78, 0.80, 0.81, 0.79, 0.80, 0.79]


def test_clear_improvement_is_kept():
    d = decide(res([b + 0.02 + 0.002 * (i % 3) for i, b in enumerate(BEST)]), res(BEST))
    assert d.keep and d.wins == 10 and d.p_value < 0.01


def test_your_run_step_3_would_now_be_reverted():
    # the real per-fold deltas of step 3.0 in the week-3 run (5 folds): kept by the old 4-of-5 rule
    deltas = np.array([+0.0043, +0.0032, +0.0076, +0.0082, -0.0176])
    best = np.array([0.74, 0.76, 0.77, 0.83, 0.74])
    d = decide(res(best + deltas), res(best))
    assert not d.keep and d.wins == 4 and d.p_value > 0.3 and "likely noise" in d.reason


def test_correction_is_more_conservative_than_plain_t():
    deltas = np.array([0.010, 0.004, 0.012, 0.006, 0.009, 0.003, 0.011, 0.007, 0.008, 0.005])
    t_corr, p_corr = corrected_paired_test(deltas, 0.25)
    t_plain = deltas.mean() / (deltas.std(ddof=1) / math.sqrt(len(deltas)))
    assert t_corr < t_plain and p_corr > 0


def test_lower_is_better_metric():
    best = res([10.0, 11.0, 9.5, 10.2, 10.1, 10.4, 9.9, 10.6, 10.0, 10.3], greater=False, metric="rmse")
    better = res([x - 1.0 for x in best.fold_scores], greater=False, metric="rmse")
    worse = res([x + 0.5 for x in best.fold_scores], greater=False, metric="rmse")
    assert decide(better, best).keep
    assert not decide(worse, best).keep


def test_alpha_controls_strictness():
    rng = np.random.default_rng(0)
    cand = [b + 0.004 + rng.normal(0, 0.004) for b in BEST]
    loose, strict = decide(res(cand), res(BEST), alpha=0.5), decide(res(cand), res(BEST), alpha=0.001)
    assert loose.keep and not strict.keep and loose.p_value == strict.p_value


def test_identical_scores_are_not_kept():
    d = decide(res(BEST), res(BEST))
    assert not d.keep and "no improvement" in d.reason


def test_failed_candidate_is_never_kept():
    d = decide(res([], status="error"), res(BEST))
    assert not d.keep and math.isnan(d.mean_delta)


def test_fold_count_mismatch_is_an_error():
    with pytest.raises(ValueError):
        decide(res(BEST[:5]), res(BEST))
