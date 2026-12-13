import json

import pytest

from dsagent.cli import main

from .conftest import churn_frame

BETTER = '''
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
def build_pipeline(task):
    cols = task["columns"]
    pre = ColumnTransformer([("num", "passthrough", cols["numeric"]),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), cols["categorical"])])
    model = LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=7,
                           min_child_samples=30, random_state=task["seed"], verbose=-1, n_jobs=1)
    return Pipeline([("pre", pre), ("m", model)])
'''


def test_full_cli_flow(tmp_path, capsys):
    df = churn_frame(n=700)
    df.iloc[100:].to_csv(tmp_path / "train.csv", index=False)
    df.iloc[:100].drop(columns=["churn"]).to_csv(tmp_path / "test.csv", index=False)
    runs = tmp_path / "runs"

    main(["init", "--train", str(tmp_path / "train.csv"), "--target", "churn",
          "--test", str(tmp_path / "test.csv"), "--runs-dir", str(runs)])
    run = next(runs.iterdir())
    main(["baseline", "--run", str(run), "--executor", "local"])
    state = json.loads((run / "host" / "state.json").read_text())
    assert state["best"]["result"]["label"] == "baseline_lightgbm"

    (tmp_path / "better.py").write_text(BETTER)
    main(["eval", "--run", str(run), "--executor", "local", "--pipeline", str(tmp_path / "better.py")])
    out = capsys.readouterr().out
    assert "KEEP" in out or "REVERT" in out

    main(["holdout", "--run", str(run), "--executor", "local"])
    with pytest.raises(SystemExit, match="refused"):
        main(["holdout", "--run", str(run), "--executor", "local"])
    main(["predict", "--run", str(run), "--executor", "local"])
    assert (run / "submission.csv").exists()
    main(["show", "--run", str(run)])
    assert "holdout scored: True" in capsys.readouterr().out


def test_init_reports_bad_target(tmp_path):
    churn_frame().to_csv(tmp_path / "t.csv", index=False)
    with pytest.raises(SystemExit, match="not found"):
        main(["init", "--train", str(tmp_path / "t.csv"), "--target", "nope", "--runs-dir", str(tmp_path)])


def test_agent_command_replays_a_recorded_run(tmp_path, capsys):
    """Record a run with a scripted LLM, then replay it through the CLI with zero live calls."""
    from dsagent.agent import Agent, AgentConfig
    from dsagent.executors import LocalExecutor
    from dsagent.llm import LLMCache, LLMClient, ModelSpec
    from dsagent.store import RunStore

    from .fakes import GOOD_LR, NO_BETTER, ScriptedBackend, reply

    churn_frame(n=500).to_csv(tmp_path / "train.csv", index=False)
    runs = tmp_path / "runs"
    for _ in range(2):
        main(["init", "--train", str(tmp_path / "train.csv"), "--target", "churn", "--runs-dir", str(runs)])
    first, second = sorted(runs.iterdir())
    cache = tmp_path / "cache.sqlite"

    from .test_agent import PLAN_REPLY
    backend = ScriptedBackend([PLAN_REPLY, reply("Logistic regression.", GOOD_LR),
                               reply("Majority class.", NO_BETTER)])
    llm = LLMClient([ModelSpec("mistral", "test-model")], cache=LLMCache(cache),
                    backends={"mistral": backend}, sleep=lambda s: None)
    Agent(RunStore(first), llm, LocalExecutor(), AgentConfig(patience=1), log=lambda m: None,
          allow_unsafe_local=True).run()
    capsys.readouterr()

    main(["agent", "--run", str(second), "--executor", "local", "--unsafe-local", "--llm", "mistral:test-model",
          "--cache", str(cache), "--cache-mode", "replay", "--patience", "1"])
    out = capsys.readouterr().out
    assert "stopped: patience" in out and "LLM: 0 live calls" in out
    main(["show", "--run", str(second)])
    out = capsys.readouterr().out
    assert "Logistic regression." in out and "Majority class." in out
    assert "3 from cache" in out  # plan + two proposals, all replayed


def test_agent_command_refuses_local_executor(tmp_path):
    churn_frame().to_csv(tmp_path / "t.csv", index=False)
    main(["init", "--train", str(tmp_path / "t.csv"), "--target", "churn", "--runs-dir", str(tmp_path / "runs")])
    run = next((tmp_path / "runs").iterdir())
    with pytest.raises(SystemExit, match="Docker sandbox"):
        main(["agent", "--run", str(run), "--executor", "local", "--cache", str(tmp_path / "c.sqlite")])
    assert not (tmp_path / "c.sqlite").exists()  # refused before anything was created


def test_run_command_goes_from_csv_to_report(tmp_path, capsys, monkeypatch):
    """`dsagent run` with a scripted LLM: init, baselines, EDA, plan, loop, finalize, report."""
    from dsagent import llm as llm_mod

    from .fakes import GOOD_LR, NO_BETTER, ScriptedBackend, reply
    from .test_agent import PLAN_REPLY

    backend = ScriptedBackend([PLAN_REPLY, reply("Logistic regression.", GOOD_LR),
                               reply("Majority class.", NO_BETTER), "<summary>Not useful 0.1234.</summary>"])
    monkeypatch.setattr(llm_mod.LLMClient, "_backend", lambda self, provider: backend)
    df = churn_frame(n=600)
    df.iloc[60:].to_csv(tmp_path / "train.csv", index=False)
    df.iloc[:60].drop(columns=["churn"]).to_csv(tmp_path / "test.csv", index=False)
    main(["run", "--train", str(tmp_path / "train.csv"), "--target", "churn", "--test", str(tmp_path / "test.csv"),
          "--runs-dir", str(tmp_path / "runs"), "--executor", "local", "--unsafe-local", "--patience", "1",
          "--cache", str(tmp_path / "c.sqlite")])
    out = capsys.readouterr().out
    run = next((tmp_path / "runs").iterdir())
    assert (run / "report.html").exists() and (run / "submission.csv").exists() and (run / "eda.json").exists()
    assert "Plan (" in out and "holdout roc_auc" in out and "open the report" in out
    assert "LLM summary rejected" in out  # 0.1234 is not a real number of this run
