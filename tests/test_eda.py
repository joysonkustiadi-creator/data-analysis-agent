import numpy as np
import pandas as pd

from dsagent.eda import EDAReport, load_eda, run_eda

from .conftest import build_store, churn_frame, multiclass_frame, regression_frame


def _kinds(report):
    return {f.kind for f in report.findings}


def _problem_frame(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = churn_frame(n=n, seed=seed)
    y = (df["churn"] == "yes").to_numpy()
    df["leaky_refund_flag"] = np.where(y, 1.0, 0.0) + rng.normal(0, 0.01, n)   # known only after churn
    df["mostly_empty"] = np.where(rng.random(n) < 0.6, np.nan, rng.normal(size=n))
    df["income"] = np.exp(rng.normal(10, 1.2, n))                                 # heavy right skew
    df["tenure_copy"] = df["tenure"] * 2 + rng.normal(0, 0.001, n)               # redundant
    df["almost_const"] = np.where(rng.random(n) < 0.995, "A", "B")
    df["city"] = [f"city_{i}" for i in rng.integers(0, 120, n)]                  # high cardinality
    return df


def test_detects_common_problems(tmp_path):
    store = build_store(tmp_path, _problem_frame(), "churn")
    r = run_eda(store)
    kinds = _kinds(r)
    for k in ["leakage_suspect", "missing", "skew", "redundant", "near_constant", "high_cardinality",
              "small_data"]:
        assert k in kinds, (k, [f.message for f in r.findings])
    leak = [f for f in r.findings if f.kind == "leakage_suspect"]
    assert leak[0].columns == ["leaky_refund_flag"] and leak[0].severity == "critical"
    assert r.signal[0]["column"] == "leaky_refund_flag"
    assert r.sorted_findings()[0].severity == "critical"


def test_uses_dev_rows_only(tmp_path):
    store = build_store(tmp_path, churn_frame(n=500), "churn")
    r = run_eda(store)
    assert r.n_rows == len(store.plan.dev_idx)
    assert sum(r.target["counts"]) == len(store.plan.dev_idx)


def test_high_cardinality_cannot_fake_signal(tmp_path):
    df = churn_frame(n=600)
    df["row_code"] = [f"r{i}" for i in range(len(df))]  # unique noise; in-sample means would look perfect
    df.loc[df.index[::2], "row_code"] = "shared"          # not detected as an ID column
    r = run_eda(build_store(tmp_path, df, "churn"))
    score = next(s["score"] for s in r.signal if s["column"] == "row_code")
    assert score < 0.6
    assert "row_code" not in {c for f in r.findings if f.kind == "leakage_suspect" for c in f.columns}


def test_drift_detected_when_test_differs(tmp_path):
    df = churn_frame(n=800)
    same = df.drop(columns=["churn"]).iloc[:200].reset_index(drop=True)
    shifted = same.copy()
    shifted["tenure"] = shifted["tenure"] + 100
    r_same = run_eda(build_store(tmp_path / "a", df.iloc[200:].reset_index(drop=True), "churn", test=same))
    r_shift = run_eda(build_store(tmp_path / "b", df.iloc[200:].reset_index(drop=True), "churn", test=shifted))
    assert r_same.drift_auc < 0.6
    assert r_shift.drift_auc > 0.9 and r_shift.drift_top[0][0] == "tenure"
    assert any(f.kind == "drift" and f.severity == "warning" for f in r_shift.findings)


def test_regression_and_multiclass(tmp_path):
    rr = run_eda(build_store(tmp_path / "r", regression_frame(), "price"))
    assert rr.signal_name == "|Spearman rho|" and rr.signal[0]["column"] in ("x1", "x2")
    assert "hist" in rr.target
    mr = run_eda(build_store(tmp_path / "m", multiclass_frame(), "label"))
    assert mr.signal_name == "normalized mutual information"
    assert mr.signal[0]["column"] == "x1"


def test_saved_and_reloaded(tmp_path):
    store = build_store(tmp_path, churn_frame(), "churn")
    r = run_eda(store)
    again = load_eda(store)
    assert isinstance(again, EDAReport) and again.to_dict() == r.to_dict()
    text = again.prompt_text()
    assert "Data findings" in text and "univariate AUC" in text
    assert "C0" not in text  # no raw ids or rows
