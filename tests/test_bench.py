"""Benchmark harness, offline: synthetic datasets, a scripted LLM, the local executor."""

import json

import numpy as np
import pandas as pd
import pytest

from dsagent import bench
from dsagent.llm import LLMCache, LLMClient, ModelSpec
from tests.conftest import churn_frame, regression_frame
from tests.fakes import GOOD_LR, NO_BETTER, FatalError, ScriptedBackend, reply

PLAN = "<findings>\n- numeric columns are skewed\n</findings>\n<ideas>\n1. Try a linear model.\n</ideas>"
CFG = bench.AgentBenchConfig(max_evals=2, patience=1)


def scripted(messages):
    user = messages[1]["content"]
    if "Write the findings" in user:
        return PLAN
    if any(m["role"] == "assistant" for m in messages) or "No experiments yet" not in user:
        return reply("Majority class.", NO_BETTER)
    return reply("Logistic regression.", GOOD_LR)


def client(tmp_path, backend, mode="auto"):
    return LLMClient([ModelSpec("groq", "scripted")], cache=LLMCache(tmp_path / "cache.sqlite"), mode=mode,
                     backends={"groq": backend}, sleep=lambda s: None)


@pytest.fixture
def bench_dir(tmp_path):
    d = tmp_path / "bench"
    bench.prepare_frame(d, "churn", churn_frame(n=600).drop(columns=["customer_id"]), "churn")
    return d


def test_prepare_frame_hides_test_labels(bench_dir):
    data = bench_dir / "data" / "churn"
    train, test, ans = (pd.read_csv(data / f) for f in ("train.csv", "test.csv", "answers.csv"))
    meta = json.loads((data / "meta.json").read_text())
    assert "churn" in train and "churn" not in test
    assert len(test) == len(ans) == meta["test_rows"] == 150 and len(train) == 450
    assert set(ans[bench.ID_COL]) == set(test[bench.ID_COL])
    assert not set(train[bench.ID_COL]) & set(test[bench.ID_COL])
    assert meta["task_type"] == "binary" and bench.prepared(bench_dir) == ["churn"]


def test_prepare_frame_turns_categoricals_into_strings(tmp_path):
    df = regression_frame(n=200)
    df["zone"] = pd.Categorical(np.where(np.arange(200) % 3 == 0, "north", None))
    bench.prepare_frame(tmp_path, "reg", df, "price")
    test = pd.read_csv(tmp_path / "data" / "reg" / "test.csv")
    assert set(test["zone"].dropna()) <= {"north"}


def test_baselines_score_on_the_hidden_test_set(bench_dir, local):
    out = bench.run_baselines(bench_dir, "churn", local, flaml_budget_s=3, log=lambda m: None)
    assert out["metric"] == "roc_auc" and out["test_rows"] == 150
    assert out["dummy"] == pytest.approx(0.5)
    assert 0.6 < out["lightgbm"] <= 1
    assert out["flaml"] is None or 0.5 < out["flaml"] <= 1
    # cached: a second call does not refit
    assert bench.run_baselines(bench_dir, "churn", None, log=lambda m: None) == out


def test_agent_runs_are_scored_and_summarised(bench_dir, local, tmp_path):
    bench.run_baselines(bench_dir, "churn", local, flaml_budget_s=3, log=lambda m: None)
    llm = client(tmp_path, ScriptedBackend(scripted))
    assert bench.run_all(bench_dir, llm, local, runs=2, cfg=CFG, log=lambda m: None)
    for i in range(2):
        r = json.loads((bench_dir / "results" / "churn" / f"agent_{i}.json").read_text())
        assert r["status"] == "done" and r["seed"] == 42 + i and 0.6 < r["test"] <= 1
        assert r["holdout"] is not None and r["kept"] >= 1 and r["agent_version"] == 2
    text = bench.write_results(bench_dir).read_text(encoding="utf-8")
    assert "| churn | binary | roc_auc | 0.5000 |" in text and "Agent vs default LightGBM:" in text
    assert text.count("| churn | ") == 3  # summary row + one row per run


def test_quota_exhaustion_stops_cleanly_and_resumes_from_cache(bench_dir, local, tmp_path):
    calls = {"n": 0}

    def flaky(messages):
        calls["n"] += 1
        if calls["n"] > 2:
            raise FatalError("429 daily quota exhausted")
        return scripted(messages)

    backend = ScriptedBackend(flaky)
    llm = client(tmp_path, backend)
    assert not bench.run_all(bench_dir, llm, local, runs=1, cfg=CFG, log=lambda m: None)
    res = bench_dir / "results" / "churn"
    assert not (res / "agent_0.json").exists()
    partial = json.loads((res / "agent_0.incomplete.json").read_text())
    assert partial["status"] == "incomplete" and partial["stop_reason"] == "llm_unavailable"

    # next day: the two answered calls replay from the cache, only the rest goes live
    fresh = ScriptedBackend(scripted)
    assert bench.run_all(bench_dir, client(tmp_path, fresh), local, runs=1, cfg=CFG, log=lambda m: None)
    done = json.loads((res / "agent_0.json").read_text())
    assert done["status"] == "done" and done["llm_live_calls"] == len(fresh.calls)
    assert not (res / "agent_0.incomplete.json").exists()
    assert len(fresh.calls) >= 1 and all("Write the findings" not in m[1]["content"] for m in fresh.calls)


def test_results_respect_metric_direction(tmp_path):
    d = tmp_path / "bench"
    bench.prepare_frame(d, "reg", regression_frame(n=200), "price")
    res = d / "results" / "reg"
    res.mkdir(parents=True)
    (res / "baselines.json").write_text(json.dumps({"metric": "rmse", "dummy": 9.0, "lightgbm": 2.0, "flaml": 1.5}))
    for i, test in enumerate((1.8, 1.6)):
        (res / f"agent_{i}.json").write_text(json.dumps({
            "run": i, "test": test, "holdout": 1.7, "start_cv": 2.1, "best_cv": 1.9, "kept": 1, "evals": 3,
            "stop_reason": "max_evals", "best_label": "iter1", "llm_tokens": 1000, "minutes": 2.0}))
    text = bench.write_results(d).read_text(encoding="utf-8")
    assert "| 1.7000 ± 0.1414 | 2 | +0.3000 | -0.2000 |" in text  # lower RMSE than LightGBM = better
    assert "1 better, 0 tied, 0 worse" in text and "0 better, 0 tied, 1 worse" in text
    assert "Agent version: 1\n" in text  # files without a version field come from version 1
    data = json.loads((res / "agent_1.json").read_text())
    (res / "agent_1.json").write_text(json.dumps({**data, "agent_version": 2}))
    assert "WARNING: mixed versions" in bench.write_results(d).read_text(encoding="utf-8")
