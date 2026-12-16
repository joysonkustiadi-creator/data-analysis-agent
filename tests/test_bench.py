"""Benchmark harness, offline: synthetic datasets, a scripted LLM, the local executor."""

import json

import numpy as np
import pandas as pd
import pytest

from dsagent import bench
from dsagent.llm import LLMCache, LLMClient, ModelSpec
from tests.conftest import churn_frame, multiclass_frame, regression_frame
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
    # the LLM client is shared across runs, but each result counts its own run's tokens
    saved = [json.loads((bench_dir / "results" / "churn" / f"agent_{i}.json").read_text()) for i in range(2)]
    from_db = [a for r in bench.collect(bench_dir) for a in r["agents"]]
    assert [a["llm_tokens"] for a in saved] == [a["llm_tokens"] for a in from_db]
    assert all(a["llm_tokens"] > 0 for a in saved)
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


def _bunch(frame, target):
    from sklearn.utils import Bunch
    return Bunch(frame=frame, target_names=[target])


def test_fetch_falls_back_to_liac_arff_when_the_pandas_reader_fails():
    frame = churn_frame(n=50)
    seen = []

    def fake_fetch(data_id, as_frame, parser):
        seen.append(parser)
        if parser == "auto":
            raise TypeError("expected string or bytes-like object, got 'int'")
        return _bunch(frame, "churn")

    b, errors = bench._fetch(fake_fetch, 23, sleep=lambda s: None)
    assert b is not None and seen == ["auto", "liac-arff"]  # a parse error is not retried with the same reader
    assert errors[0][0] == "auto" and "got 'int'" in errors[0][1]


def test_fetch_retries_network_errors_and_reports_both_readers():
    from urllib.error import URLError
    seen = []

    def down(data_id, as_frame, parser):
        seen.append(parser)
        raise URLError("openml.org unreachable")

    b, errors = bench._fetch(down, 23, sleep=lambda s: None)
    assert b is None and seen == ["auto", "auto", "liac-arff", "liac-arff"]
    assert [p for p, _ in errors] == ["auto", "liac-arff"] and "URLError" in errors[1][1]


def test_prepare_logs_the_traceback_and_continues(tmp_path, monkeypatch):
    import sklearn.datasets
    frame = multiclass_frame(n=120)

    def fake_fetch(data_id, as_frame, parser):
        if data_id == 23:
            return _bunch(frame, "label")
        raise TypeError(f"broken file {data_id}")

    monkeypatch.setattr(sklearn.datasets, "fetch_openml", fake_fetch)
    lines = []
    done = bench.prepare(tmp_path, ["cmc", "kc1"], log=lines.append)
    assert done == ["cmc"] and bench.prepared(tmp_path) == ["cmc"]
    text = "\n".join(lines)
    assert "kc1        SKIPPED" in text and "with parser=liac-arff" in text and "broken file 1067" in text


def test_count_target_read_as_text_becomes_regression(tmp_path):
    df = regression_frame(n=300)
    df["rings"] = (np.arange(300) % 28 + 1).astype(str)  # what a nominal ARFF reader returns
    df = df.drop(columns=["price"])
    bench.prepare_frame(tmp_path, "abalone", df, "rings", task="regression")
    meta = json.loads((tmp_path / "data" / "abalone" / "meta.json").read_text())
    assert meta["task_type"] == "regression"
    store = bench._new_store(tmp_path, "abalone", "t", seed=42)
    assert store.spec.task_type == "regression" and store.spec.metric == "rmse"
    y = bench._answers(tmp_path, "abalone", store)
    assert y.dtype == float and 1 <= y.min() and y.max() <= 28
