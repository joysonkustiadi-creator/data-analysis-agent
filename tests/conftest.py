from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dsagent.executors import LocalExecutor
from dsagent.intake import intake_frames
from dsagent.splits import make_split
from dsagent.store import RunStore


def churn_frame(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    contract = rng.choice(["monthly", "yearly", "two-year"], n)
    tenure = rng.integers(1, 72, n)
    calls = rng.poisson(1.5, n)
    logit = -0.5 + 1.5 * (contract == "monthly") - 0.04 * tenure + 0.5 * calls
    y = rng.random(n) < 1 / (1 + np.exp(-logit))
    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "signup_date": (pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 600, n), unit="D"))
        .strftime("%Y-%m-%d"),
        "contract": contract,
        "region": rng.choice(["a", "b", "c"], n),
        "tenure": tenure,
        "calls": calls,
        "noise": rng.normal(size=n),
        "always_one": 1,
        "churn": np.where(y, "yes", "no"),
    })
    df.loc[rng.random(n) < 0.05, "region"] = np.nan
    return df


def multiclass_frame(n: int = 450, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    score = x1 + 0.5 * x2 + rng.normal(scale=0.5, size=n)
    y = np.digitize(score, [-0.5, 0.5])  # 0, 1, 2
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": rng.choice(["p", "q"], n), "label": y})


def regression_frame(n: int = 400, seed: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.uniform(0, 10, n)
    y = 3 * x1 + 0.5 * x2 ** 2 + rng.normal(scale=1.0, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "grp": rng.integers(0, 40, n), "price": y})


def build_store(tmp_path, df, target, test=None, sample=None, **kw) -> RunStore:
    intake = intake_frames(df, target, test=test, sample_submission=sample, **kw)
    plan = make_split(intake.train, intake.spec)
    return RunStore.create(tmp_path / "runs", intake, plan, run_id="r")


@pytest.fixture
def local():
    return LocalExecutor()


@pytest.fixture
def churn_store(tmp_path):
    df = churn_frame()
    test = df.drop(columns=["churn"]).iloc[:50].copy()
    return build_store(tmp_path, df.iloc[50:].reset_index(drop=True), "churn", test=test)
