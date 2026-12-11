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
