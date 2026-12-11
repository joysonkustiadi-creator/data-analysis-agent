"""Baseline pipelines, written in exactly the format the agent will use.

Each baseline is the source code of a ``pipeline.py``. The contract:

    def build_pipeline(task: dict) -> estimator
        Return an UNFITTED scikit-learn compatible estimator (fit/predict,
        plus predict_proba for probability metrics). All feature engineering
        must live inside it, so the harness can fit it on each training fold
        only. ``task`` is the public task view (see TaskSpec.public_dict).
"""

from __future__ import annotations

DUMMY = '''"""Baseline 0: predicts the class prior / the mean. The floor any model must beat."""
from sklearn.dummy import DummyClassifier, DummyRegressor


def build_pipeline(task):
    if task["task_type"] == "regression":
        return DummyRegressor(strategy="mean")
    return DummyClassifier(strategy="prior")
'''

LIGHTGBM = '''"""Baseline 1: default LightGBM on numeric + categorical columns.

Date, text and ID columns are dropped. Categories are ordinal-encoded inside
the pipeline, so unseen or missing categories are handled per fold.
"""
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


def build_pipeline(task):
    cols = task["columns"]
    pre = ColumnTransformer(
        [
            ("num", "passthrough", cols["numeric"]),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1),
                cols["categorical"],
            ),
        ],
        remainder="drop",
    )
    params = dict(random_state=task["seed"], verbose=-1, n_jobs=1)
    model = LGBMRegressor(**params) if task["task_type"] == "regression" else LGBMClassifier(**params)
    return Pipeline([("pre", pre), ("model", model)])
'''

BASELINES = {"dummy": DUMMY, "lightgbm": LIGHTGBM}


def run_baselines(store, executor, log=print) -> dict:
    """Evaluate every baseline and make the best one the starting point."""
    from .evaluate import evaluate_cv

    results = {}
    for name, code in BASELINES.items():
        path = store.save_pipeline(f"baseline_{name}", code)
        r = evaluate_cv(store, code, executor, label=f"baseline_{name}")
        results[name] = (r, path)
        log(f"{name:10s} {r.summary()}")
        if r.ok:
            log(f"{'':10s} folds: {'  '.join(f'{s:.4f}' for s in r.fold_scores)}   ({r.duration_s:.1f}s)")
        elif r.traceback_tail:
            log(r.traceback_tail)
    ok = [(r, p) for r, p in results.values() if r.ok]
    if ok:
        sign = 1 if ok[0][0].greater_is_better else -1
        r, p = max(ok, key=lambda rp: sign * rp[0].mean)
        store.set_best(r, p)
    return results
