import math

from dsagent.compare import decide
from dsagent.evaluate import EvalResult


def res(scores, greater=True, status="ok", metric="roc_auc"):
    return EvalResult("e", "cv", status, metric, greater, fold_scores=scores,
                      mean=sum(scores) / len(scores) if scores else None, std=0.0)


def test_clear_improvement_is_kept():
    d = decide(res([0.81, 0.82, 0.80, 0.83, 0.82]), res([0.80, 0.80, 0.79, 0.81, 0.80]))
    assert d.keep and d.wins == 5


def test_lucky_mean_from_one_fold_is_reverted():
    # mean goes up, but only because of one fold
    d = decide(res([0.70, 0.79, 0.79, 0.79, 0.99]), res([0.80, 0.80, 0.80, 0.80, 0.80]))
    assert not d.keep and "folds" in d.reason


def test_lower_is_better_metric():
    best = res([10.0, 11.0, 9.5, 10.2, 10.1], greater=False, metric="rmse")
    better = res([9.0, 10.0, 9.0, 9.9, 9.8], greater=False, metric="rmse")
    worse = res([11.0, 12.0, 10.0, 10.5, 10.9], greater=False, metric="rmse")
    assert decide(better, best).keep
    assert not decide(worse, best).keep


def test_failed_candidate_is_never_kept():
    d = decide(res([], status="error"), res([0.8] * 5))
    assert not d.keep and math.isnan(d.mean_delta)
