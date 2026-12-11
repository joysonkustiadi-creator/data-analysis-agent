import pandas as pd
import pytest

from dsagent.baselines import DUMMY, LIGHTGBM
from dsagent.evaluate import evaluate_cv, predict_test, score_holdout
from dsagent.store import HoldoutAlreadyScored

from .conftest import build_store, churn_frame, multiclass_frame, regression_frame

CRASH = '''
def build_pipeline(task):
    from sklearn.linear_model import LogisticRegression
    class Boom(LogisticRegression):
        def fit(self, X, y):
            raise RuntimeError("deliberate failure")
    return Boom()
'''

NO_BUILD = "x = 1\n"

SLOW = '''
import time
from sklearn.dummy import DummyClassifier
def build_pipeline(task):
    time.sleep(60)
    return DummyClassifier()
'''

NAN_PROBA = '''
import numpy as np
from sklearn.dummy import DummyClassifier
class Bad(DummyClassifier):
    def predict_proba(self, X):
        p = super().predict_proba(X)
        p[0, 0] = np.nan
        return p
def build_pipeline(task):
    return Bad()
'''

LABELS_ONLY = '''
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
def build_pipeline(task):
    pre = ColumnTransformer([("num", "passthrough", task["columns"]["numeric"])])
    return Pipeline([("pre", pre), ("svc", LinearSVC())])
'''


def test_baselines_binary(churn_store, local):
    d = evaluate_cv(churn_store, DUMMY, local)
    g = evaluate_cv(churn_store, LIGHTGBM, local)
    assert d.ok and g.ok, (d.summary(), g.summary(), g.traceback_tail)
    assert d.mean == pytest.approx(0.5)
    assert g.mean > 0.65
    assert len(g.fold_scores) == 5


def test_baselines_multiclass_and_regression(tmp_path, local):
    m = build_store(tmp_path / "m", multiclass_frame(), "label")
    assert evaluate_cv(m, LIGHTGBM, local).mean > evaluate_cv(m, DUMMY, local).mean
    r = build_store(tmp_path / "r", regression_frame(), "price")
    rd, rg = evaluate_cv(r, DUMMY, local), evaluate_cv(r, LIGHTGBM, local)
    assert rg.ok and rg.mean < rd.mean  # rmse: lower is better


def test_crash_is_reported_with_stage_and_traceback(churn_store, local):
    r = evaluate_cv(churn_store, CRASH, local)
    assert r.status == "error"
    assert r.stage == "fit:fold0"
    assert "deliberate failure" in r.error
    assert "deliberate failure" in r.traceback_tail


def test_missing_build_pipeline(churn_store, local):
    r = evaluate_cv(churn_store, NO_BUILD, local)
    assert r.status == "error" and r.stage == "import_pipeline"


def test_timeout(churn_store, local):
    r = evaluate_cv(churn_store, SLOW, local, timeout_s=5)
    assert r.status == "timeout"


def test_invalid_probabilities_rejected_by_host(churn_store, local):
    r = evaluate_cv(churn_store, NAN_PROBA, local)
    assert r.status == "invalid"
    assert "probabilities" in r.error


def test_label_metric_without_predict_proba(tmp_path, local):
    store = build_store(tmp_path, churn_frame(), "churn", metric="accuracy")
    r = evaluate_cv(store, LABELS_ONLY, local)
    assert r.ok and 0.5 < r.mean <= 1.0


def test_probability_metric_without_predict_proba_fails(churn_store, local):
    r = evaluate_cv(churn_store, LABELS_ONLY, local)
    assert r.status == "error" and "predict_proba" in r.error


def test_holdout_only_once_and_predict_after(churn_store, local):
    with pytest.raises(RuntimeError, match="holdout first"):
        predict_test(churn_store, LIGHTGBM, local)
    h = score_holdout(churn_store, LIGHTGBM, local, cv_mean=0.75, n_boot=200)
    assert h.ok and 0.5 < h.score <= 1.0
    assert h.ci95[0] <= h.score <= h.ci95[1]
    assert h.gap == pytest.approx(0.75 - h.score)
    with pytest.raises(HoldoutAlreadyScored):
        score_holdout(churn_store, LIGHTGBM, local)
    path = predict_test(churn_store, LIGHTGBM, local)
    sub = pd.read_csv(path)
    assert list(sub.columns) == ["customer_id", "churn"]
    assert len(sub) == 50 and sub["churn"].between(0, 1).all()


def test_failed_holdout_does_not_use_it_up(churn_store, local):
    h = score_holdout(churn_store, CRASH, local)
    assert not h.ok
    assert not churn_store.state["holdout_scored"]
    assert score_holdout(churn_store, DUMMY, local, n_boot=50).ok


def test_submission_formats(tmp_path, local):
    df = multiclass_frame()
    test = df.drop(columns=["label"]).iloc[:30]
    sample = pd.DataFrame({"row": range(30), "0": 0.0, "1": 0.0, "2": 0.0})
    store = build_store(tmp_path, df.iloc[30:].reset_index(drop=True), "label", test=test.reset_index(drop=True),
                        sample=sample)
    score_holdout(store, LIGHTGBM, local, n_boot=50)
    sub = pd.read_csv(predict_test(store, LIGHTGBM, local))
    assert list(sub.columns) == ["row_id", "0", "1", "2"]
    assert sub[["0", "1", "2"]].sum(axis=1).round(6).eq(1).all()

    acc = build_store(tmp_path / "acc", churn_frame(), "churn", test=churn_frame(n=60, seed=9).drop(columns=["churn"]),
                      metric="accuracy")
    score_holdout(acc, LIGHTGBM, local, n_boot=50)
    sub = pd.read_csv(predict_test(acc, LIGHTGBM, local))
    assert set(sub["churn"]) <= {"yes", "no"}  # decoded labels, not class ids
