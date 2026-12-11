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
