import numpy as np
import pandas as pd
import pytest

from dsagent.intake import IntakeError, guess_task_type, intake_frames

from .conftest import churn_frame, multiclass_frame, regression_frame


def test_roles_detected():
    res = intake_frames(churn_frame(), "churn")
    r = res.spec.roles
    assert r.id == ["customer_id"]
    assert r.datetime == ["signup_date"]
    assert set(r.categorical) == {"contract", "region"}
    assert set(r.numeric) == {"tenure", "calls", "noise"}
    assert r.constant == ["always_one"]
    assert "customer_id" not in r.features()
    assert pd.api.types.is_datetime64_any_dtype(res.train["signup_date"])


def test_task_type_guessing():
    assert guess_task_type(pd.Series(["a", "b", "a"])) == "binary"
    assert guess_task_type(pd.Series([0, 1, 2, 2, 1])) == "multiclass"
    assert guess_task_type(pd.Series(np.linspace(0, 1, 100))) == "regression"
    assert guess_task_type(pd.Series(range(100))) == "regression"


def test_classes_encoded_and_default_metrics():
    b = intake_frames(churn_frame(), "churn")
    assert b.spec.class_labels == ["no", "yes"]
    assert set(b.train["churn"].unique()) == {0, 1}
    assert b.spec.metric == "roc_auc"
    m = intake_frames(multiclass_frame(), "label")
    assert m.spec.task_type == "multiclass" and m.spec.metric == "roc_auc_ovr"
    r = intake_frames(regression_frame(), "price")
    assert r.spec.task_type == "regression" and r.spec.metric == "rmse"


def test_missing_target_rows_dropped():
    df = churn_frame()
    df.loc[:9, "churn"] = np.nan
    res = intake_frames(df, "churn")
    assert res.n_dropped_missing_target == 10
    assert len(res.train) == len(df) - 10
    assert any("missing target" in w for w in res.warnings)


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        (dict(target="nope"), "not found"),
        (dict(target="churn", metric="rmse"), "does not fit"),
        (dict(target="churn", time_col="signup_date", group_col="region"), "not both"),
        (dict(target="churn", holdout_frac=0.9), "between"),
    ],
)
def test_bad_arguments(kwargs, msg):
    with pytest.raises(IntakeError, match=msg):
        intake_frames(churn_frame(), **kwargs)


def test_singleton_class_rejected():
    df = churn_frame()
    df.loc[0, "churn"] = "maybe"
    with pytest.raises(IntakeError, match="fewer than 2 rows"):
        intake_frames(df, "churn")


def test_too_few_rows():
    with pytest.raises(IntakeError, match="at least"):
        intake_frames(churn_frame(n=30), "churn")


def test_test_file_validation():
    df = churn_frame()
    test = df.iloc[:40].copy()  # still has the target column
    test.loc[test.index[:3], "contract"] = "lifetime"  # unseen category
    res = intake_frames(df, "churn", test=test)
    assert "churn" not in res.test.columns
    assert any("removed" in w for w in res.warnings)
    assert any("never seen" in w for w in res.warnings)
    assert res.submission_id_col == "customer_id"

    with pytest.raises(IntakeError, match="missing feature columns"):
        intake_frames(df, "churn", test=test.drop(columns=["tenure"]))


def test_numeric_column_with_text_in_test():
    df = churn_frame()
    test = df.drop(columns=["churn"]).iloc[:20].copy()
    test["tenure"] = test["tenure"].astype(object)
    test.iloc[0, test.columns.get_loc("tenure")] = "unknown"
    res = intake_frames(df, "churn", test=test)
    assert pd.api.types.is_numeric_dtype(res.test["tenure"])
    assert res.test["tenure"].isna().sum() == 1
