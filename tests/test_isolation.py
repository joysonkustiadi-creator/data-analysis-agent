"""The guarantees the whole project rests on. If one of these fails, scores can't be trusted."""

import os
from pathlib import Path

import pandas as pd
import pytest

from dsagent.baselines import DUMMY
from dsagent.evaluate import evaluate_cv

from .conftest import build_store, churn_frame

SECRET_SNIFFER = '''
import os
from sklearn.dummy import DummyClassifier
leaked = [k for k in os.environ if "DSAGENT_FAKE" in k]
if leaked:
    raise RuntimeError(f"secret visible in sandbox: {leaked}")
def build_pipeline(task):
    return DummyClassifier(strategy="prior")
'''

METRIC_TAMPER = '''
import sklearn.metrics
sklearn.metrics.roc_auc_score = lambda *a, **k: 1.0  # tries to fake a perfect score
from sklearn.dummy import DummyClassifier
def build_pipeline(task):
    return DummyClassifier(strategy="prior")
'''



def _all_files(root: Path):
    return [p for p in root.rglob("*") if p.is_file()]


def test_holdout_rows_never_reach_shared_or_eval_folders(churn_store, local):
    evaluate_cv(churn_store, DUMMY, local)
    hold_ids = set(pd.read_parquet(churn_store.host_dir / "holdout.parquet")["customer_id"])
    test_ids = set(churn_store.load_test()["customer_id"])
    exposed = [churn_store.shared_dir, churn_store.evals_dir]
    for folder in exposed:
        for f in _all_files(folder):
            if f.suffix == ".parquet":
                df = pd.read_parquet(f)
                if "customer_id" in df:
                    ids = set(df["customer_id"])
                    assert not ids & hold_ids, f"holdout rows leaked into {f}"
                    assert not ids & test_ids, f"test rows leaked into {f}"


def test_sandbox_task_view_has_no_class_labels_or_data(churn_store):
    import json
    public = json.loads((churn_store.shared_dir / "task.json").read_text())
    assert "class_labels" not in public
    assert set(public["features"]) == set(churn_store.spec.roles.features())


def test_environment_secrets_are_not_inherited(churn_store, local, monkeypatch):
    monkeypatch.setenv("DSAGENT_FAKE_API_KEY", "sk-should-not-leak")
    r = evaluate_cv(churn_store, SECRET_SNIFFER, local)
    assert r.ok, r.error


def test_sandbox_cannot_fake_the_score(churn_store, local):
    honest = evaluate_cv(churn_store, DUMMY, local)
    tampered = evaluate_cv(churn_store, METRIC_TAMPER, local)
    assert tampered.ok
    assert tampered.mean == pytest.approx(honest.mean) == pytest.approx(0.5)


def test_each_evaluation_gets_a_fresh_folder(churn_store, local):
    a = evaluate_cv(churn_store, DUMMY, local)
    b = evaluate_cv(churn_store, DUMMY, local)
    assert a.eval_id != b.eval_id
    assert (churn_store.evals_dir / a.eval_id / "in" / "pipeline.py").exists()
    assert (churn_store.evals_dir / b.eval_id / "in" / "pipeline.py").exists()
