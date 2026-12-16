"""Replay bundles and the replay app, offline (scripted LLM, local executor)."""

import json
import shutil

import pytest

from dsagent import bench, export
from dsagent.llm import LLMCache, LLMClient, ModelSpec
from tests.conftest import churn_frame
from tests.fakes import CRASHING, GOOD_LR, NO_BETTER, ScriptedBackend, reply

PLAN = "<findings>\n- contract matters\n</findings>\n<ideas>\n1. Logistic regression.\n2. Majority class.\n</ideas>"


def scripted(messages):
    user = messages[1]["content"]
    if "Write the findings" in user:
        return PLAN
    if "Implement idea 1" in user:
        # the first attempt crashes, the repair works
        return reply("Logistic regression.", GOOD_LR) if any(m["role"] == "assistant" for m in messages) \
            else reply("Logistic regression, first try.", CRASHING)
    return reply("Majority class.", NO_BETTER)


@pytest.fixture(scope="module")
def bench_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("bench")
    bench.prepare_frame(d, "churn", churn_frame(n=600).drop(columns=["customer_id"]), "churn")
    from dsagent.executors import LocalExecutor
    ex = LocalExecutor()
    bench.run_baselines(d, "churn", ex, flaml_budget_s=3, log=lambda m: None)
    llm = LLMClient([ModelSpec("groq", "scripted")], cache=LLMCache(d / "cache.sqlite"),
                    backends={"groq": ScriptedBackend(scripted)}, sleep=lambda s: None)
    assert bench.run_all(d, llm, ex, runs=1, cfg=bench.AgentBenchConfig(max_evals=4, patience=1), log=lambda m: None)
    return d


@pytest.fixture(scope="module")
def demo_dir(bench_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("demo")
    assert export.export_bench(bench_dir, out, log=lambda m: None) == ["churn-run0"]
    return out


def test_bundle_holds_the_replay_and_the_report_but_no_data(demo_dir):
    files = sorted(p.relative_to(demo_dir).as_posix() for p in demo_dir.rglob("*") if p.is_file())
    assert files == ["churn-run0/replay.json", "churn-run0/report.html", "index.json"]
    text = (demo_dir / "churn-run0" / "replay.json").read_text(encoding="utf-8")
    assert "parquet" not in text  # no data files are referenced or copied


def test_replay_records_each_step_and_what_it_changed(demo_dir):
    r = json.loads((demo_dir / "churn-run0" / "replay.json").read_text(encoding="utf-8"))
    assert r["task"]["metric"] == "roc_auc" and r["start"]["label"] == "baseline_lightgbm"
    steps = r["steps"]
    assert [(s["iteration"], s["attempt"], s["decision"]) for s in steps][:2] == [(1, 0, "failed"), (1, 1, "keep")]
    assert steps[1]["kind"] == "repair" and steps[1]["idea"] == "Logistic regression, first try."
    assert all(s["plan_idea"] == s["iteration"] for s in steps if s["iteration"] <= 2)
    # each candidate is diffed against the pipeline it was compared with
    assert steps[1]["compared_with"] == "baseline_lightgbm" and "+from sklearn.linear_model" in steps[1]["diff"]
    assert steps[2]["compared_with"] == "iter1_fix1" and steps[2]["best_before"] == steps[1]["mean"]
    assert len(steps[1]["fold_scores"]) == 10
    assert r["final"]["label"] == "iter1_fix1" and "LogisticRegression" in r["final"]["code"]
    assert r["holdout"]["score"] is not None and r["plan"]["followed_in_order"]
    assert r["benchmark"]["agent_version"] == 2 and r["benchmark"]["baselines_test"]["dummy"] == pytest.approx(0.5)
    assert r["llm"]["calls"] >= 3 and r["llm"]["by_purpose"]["plan"] == 1


def test_index_and_reexport_merge(demo_dir, bench_dir):
    idx = json.loads((demo_dir / "index.json").read_text(encoding="utf-8"))["runs"]
    assert len(idx) == 1 and idx[0]["kept"] == 1 and idx[0]["evaluated"] >= 2
    run_dir = next((bench_dir / "runs" / "churn").iterdir())
    export.export_run(run_dir, demo_dir, name="churn demo", log=lambda m: None)
    ids = [e["id"] for e in json.loads((demo_dir / "index.json").read_text(encoding="utf-8"))["runs"]]
    assert ids == ["churn-demo", "churn-run0"]
    shutil.rmtree(demo_dir / "churn-demo")


def test_missing_run_folders_are_skipped(bench_dir, tmp_path):
    copy = tmp_path / "bench"
    shutil.copytree(bench_dir / "results", copy / "results")
    lines = []
    assert export.export_bench(copy, tmp_path / "out", log=lines.append) == []
    assert "not found" in lines[0]


def test_resolves_run_dirs_written_on_windows(tmp_path):
    assert export._resolve_run_dir(tmp_path, "bench\\runs\\kc1\\agent1-x") == tmp_path / "runs" / "kc1" / "agent1-x"


def test_app_renders_overview_and_a_run(demo_dir, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("DSAGENT_DEMO_DIR", str(demo_dir))
    from pathlib import Path
    app = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
    at = testing.AppTest.from_file(app, default_timeout=60).run()
    assert not at.exception and "Benchmark" in at.title[0].value
    at = testing.AppTest.from_file(app, default_timeout=60)
    at.query_params["run"] = "churn-run0"
    at.run()
    assert not at.exception and at.title[0].value == "churn · run 0"
    at.slider[0].set_value(0).run()
    assert not at.exception
    at.slider[0].set_value(2).run()
    assert not at.exception and any("kept" in str(m.value).lower() or "keep" in str(m.value).lower()
                                    for m in at.metric)
