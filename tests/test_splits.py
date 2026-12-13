import numpy as np
import pandas as pd
import pytest

from dsagent.intake import intake_frames
from dsagent.splits import SplitError, make_split

from .conftest import churn_frame, regression_frame


def _check_partition(plan, n):
    hold, dev = set(plan.holdout_idx), set(plan.dev_idx)
    assert not hold & dev
    assert hold | dev == set(range(n))
    for tr, va in plan.folds:
        assert not set(tr) & set(va)
        assert max(tr + va) < len(plan.dev_idx)


def test_random_split_is_stratified_and_disjoint():
    res = intake_frames(churn_frame(n=1000), "churn")
    plan = make_split(res.train, res.spec)
    _check_partition(plan, len(res.train))
    assert len(plan.holdout_idx) == 200
    y = res.train["churn"].to_numpy()
    assert abs(y[plan.holdout_idx].mean() - y[plan.dev_idx].mean()) < 0.02
    # each repeat's folds cover every dev row exactly once, and repeats are shuffled differently
    assert plan.n_repeats == 2 and plan.n_folds == 5 and plan.n_fits == 10
    for r in range(2):
        val = np.concatenate([va for _, va in plan.folds[r * 5:(r + 1) * 5]])
        assert sorted(val) == list(range(len(plan.dev_idx)))
    assert plan.folds[0][1] != plan.folds[5][1]


def test_split_is_reproducible():
    res = intake_frames(churn_frame(), "churn", seed=3)
    assert make_split(res.train, res.spec).to_dict() == make_split(res.train, res.spec).to_dict()


def test_group_split_keeps_groups_apart():
    res = intake_frames(regression_frame(), "price", group_col="grp")
    plan = make_split(res.train, res.spec)
    _check_partition(plan, len(res.train))
    g = res.train["grp"].to_numpy()
    assert not set(g[plan.holdout_idx]) & set(g[plan.dev_idx])
    g_dev = g[plan.dev_idx]
    for tr, va in plan.folds:
        assert not set(g_dev[tr]) & set(g_dev[va])


def test_time_split_never_trains_on_the_future():
    res = intake_frames(churn_frame(n=800), "churn", time_col="signup_date")
    plan = make_split(res.train, res.spec)
    _check_partition(plan, len(res.train))
    t = res.train["signup_date"].to_numpy()
    assert t[plan.dev_idx].max() < t[plan.holdout_idx].min()
    t_dev = t[plan.dev_idx]
    for tr, va in plan.folds:
        assert t_dev[tr].max() < t_dev[va].min()


def test_too_few_groups():
    df = regression_frame()
    df["grp"] = df["grp"] % 3
    res = intake_frames(df, "price", group_col="grp")
    with pytest.raises(SplitError, match="groups"):
        make_split(res.train, res.spec)


def test_rare_class_reduces_folds():
    df = churn_frame(n=300)
    df["churn"] = "no"
    df.loc[:4, "churn"] = "yes"  # 5 positives -> 4 left in dev after the holdout
    res = intake_frames(df, "churn")
    plan = make_split(res.train, res.spec)
    assert plan.n_folds < 5
    assert any("reduced folds" in n for n in plan.notes)


def test_group_repeats_differ_and_keep_groups_apart():
    res = intake_frames(regression_frame(), "price", group_col="grp")
    plan = make_split(res.train, res.spec)
    assert plan.n_repeats == 2 and plan.n_fits == 10
    g_dev = res.train["grp"].to_numpy()[plan.dev_idx]
    first = [frozenset(g_dev[va]) for _, va in plan.folds[:5]]
    second = [frozenset(g_dev[va]) for _, va in plan.folds[5:]]
    assert set(first) != set(second)


def test_time_split_is_not_repeated():
    res = intake_frames(churn_frame(n=800), "churn", time_col="signup_date")
    plan = make_split(res.train, res.spec)
    assert plan.n_repeats == 1 and plan.n_fits == 5
    assert any("not repeated" in n for n in plan.notes)


def test_single_repeat_option():
    res = intake_frames(churn_frame(), "churn", n_repeats=1)
    assert make_split(res.train, res.spec).n_fits == 5
