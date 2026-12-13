"""On-disk layout of a run, and the rules for what each side may see.

    runs/<run_id>/
      host/      trusted side only, never copied into a sandbox
        task.json        full task spec (incl. class labels)
        split.json       holdout + fold indices
        dev_y.parquet    the host's own copy of the dev labels (used for scoring)
        holdout.parquet  holdout rows WITH labels
        test.parquet     test features (optional)
        state.json       holdout-scored flag, current best, ...
      shared/    the only data that may be copied into a sandbox
        dev.parquet      dev rows with the encoded target
        folds.json       fold positions within dev
        task.json        public task view (no data)
      evals/<eval_id>/in    fresh copy of shared files + pipeline.py
      evals/<eval_id>/out   whatever the sandbox wrote
      pipelines/            saved pipeline files (baselines, current best)
      run.db                SQLite: events, LLM calls, agent iterations
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .config import TARGET_COL
from .intake import IntakeResult
from .splits import SplitPlan
from .task import TaskSpec


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _to_parquet(df: pd.DataFrame, path: Path) -> None:
    df.to_parquet(path, index=False)


class HoldoutAlreadyScored(RuntimeError):
    pass


class RunStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not (self.root / "host" / "task.json").exists():
            raise FileNotFoundError(f"{self.root} is not a run directory")
        self.spec = TaskSpec.from_dict(_read_json(self.host_dir / "task.json"))
        self.plan = SplitPlan.from_dict(_read_json(self.host_dir / "split.json"))

    # -- paths -------------------------------------------------------------------
    @property
    def host_dir(self) -> Path:
        return self.root / "host"

    @property
    def shared_dir(self) -> Path:
        return self.root / "shared"

    @property
    def evals_dir(self) -> Path:
        return self.root / "evals"

    @property
    def run_id(self) -> str:
        return self.root.name

    # -- creation ----------------------------------------------------------------
    @classmethod
    def create(
        cls, runs_dir: str | Path, intake: IntakeResult, plan: SplitPlan, run_id: Optional[str] = None
    ) -> "RunStore":
        run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        root = Path(runs_dir) / run_id
        if root.exists():
            raise FileExistsError(root)
        host, shared = root / "host", root / "shared"
        for d in (host, shared, root / "evals"):
            d.mkdir(parents=True)

        spec = intake.spec
        df = intake.train.rename(columns={spec.target: TARGET_COL})
        dev = df.iloc[plan.dev_idx].reset_index(drop=True)
        holdout = df.iloc[plan.holdout_idx].reset_index(drop=True)

        # host side
        _write_json(host / "task.json", spec.to_dict())
        _write_json(host / "split.json", plan.to_dict())
        _to_parquet(dev[[TARGET_COL]], host / "dev_y.parquet")
        _to_parquet(holdout, host / "holdout.parquet")
        if intake.test is not None:
            _to_parquet(intake.test, host / "test.parquet")
        if intake.sample_submission is not None:
            _to_parquet(intake.sample_submission, host / "sample_submission.parquet")
        _write_json(
            host / "state.json",
            {
                "created": _now(),
                "holdout_scored": False,
                "holdout_result": None,
                "best": None,
                "submission_id_col": intake.submission_id_col,
                "intake_warnings": intake.warnings + plan.notes,
                "n_rows_raw": intake.n_rows_raw,
                "n_dropped_missing_target": intake.n_dropped_missing_target,
            },
        )

        # shared side: dev rows only, holdout and test never go here
        _to_parquet(dev, shared / "dev.parquet")
        _write_json(shared / "folds.json", plan.folds)
        _write_json(shared / "task.json", spec.public_dict())
        return cls(root)

    # -- host-only data ------------------------------------------------------------
    def load_dev_y(self) -> np.ndarray:
        return pd.read_parquet(self.host_dir / "dev_y.parquet")[TARGET_COL].to_numpy()

    def load_holdout(self) -> tuple[pd.DataFrame, np.ndarray]:
        df = pd.read_parquet(self.host_dir / "holdout.parquet")
        y = df.pop(TARGET_COL).to_numpy()
        return df, y

    def load_test(self) -> Optional[pd.DataFrame]:
        p = self.host_dir / "test.parquet"
        return pd.read_parquet(p) if p.exists() else None

    def load_sample_submission(self) -> Optional[pd.DataFrame]:
        p = self.host_dir / "sample_submission.parquet"
        return pd.read_parquet(p) if p.exists() else None

    # -- state ---------------------------------------------------------------------
    @property
    def state(self) -> dict[str, Any]:
        return _read_json(self.host_dir / "state.json")

    def update_state(self, **changes: Any) -> None:
        s = self.state
        s.update(changes)
        _write_json(self.host_dir / "state.json", s)

    # -- evaluations ---------------------------------------------------------------
    def new_eval(self, kind: str) -> tuple[str, Path, Path]:
        """Create a fresh evaluation folder. Nothing is copied yet."""
        eval_id = f"{datetime.now().strftime('%H%M%S')}-{kind}-{uuid.uuid4().hex[:6]}"
        base = self.evals_dir / eval_id
        in_dir, out_dir = base / "in", base / "out"
        in_dir.mkdir(parents=True)
        out_dir.mkdir()
        try:  # a non-root container user must be able to write here (POSIX hosts)
            out_dir.chmod(0o777)
        except OSError:
            pass
        return eval_id, in_dir, out_dir

    def stage_shared(self, in_dir: Path, *names: str) -> None:
        for name in names:
            shutil.copy2(self.shared_dir / name, in_dir / name)

    # -- run database ---------------------------------------------------------------
    @property
    def db_path(self) -> Path:
        return self.root / "run.db"

    def db(self) -> sqlite3.Connection:
        """Open the run database (created on first use). Use as a context manager."""
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)
        cols = {r[1] for r in conn.execute("PRAGMA table_info(iterations)")}
        if "p_value" not in cols:  # run.db created before week 4
            conn.execute("ALTER TABLE iterations ADD COLUMN p_value REAL")
        return conn

    def log(self, record: dict[str, Any]) -> None:
        record = dict(record)
        event = record.pop("event", "event")
        with self.db() as c:
            c.execute("INSERT INTO events (time, event, payload) VALUES (?,?,?)",
                      (_now(), event, json.dumps(record, default=str)))

    def read_log(self) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        with self.db() as c:
            rows = c.execute("SELECT time, event, payload FROM events ORDER BY id").fetchall()
        return [{"time": r["time"], "event": r["event"], **json.loads(r["payload"])} for r in rows]

    def insert(self, table: str, **row: Any) -> int:
        if table not in ("llm_calls", "iterations"):
            raise ValueError(table)
        row = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in row.items()}
        row.setdefault("time", _now())
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self.db() as c:
            return c.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(row.values())).lastrowid

    def rows(self, table: str) -> list[dict[str, Any]]:
        if table not in ("llm_calls", "iterations", "events"):
            raise ValueError(table)
        if not self.db_path.exists():
            return []
        with self.db() as c:
            return [dict(r) for r in c.execute(f"SELECT * FROM {table} ORDER BY id").fetchall()]

    # -- best pipeline -----------------------------------------------------------------
    def save_pipeline(self, name: str, code: str) -> Path:
        d = self.root / "pipelines"
        d.mkdir(exist_ok=True)
        p = d / f"{name}.py"
        p.write_text(code, encoding="utf-8")
        return p

    def set_best(self, result: Any, pipeline_path: Path) -> None:
        self.update_state(best={"result": result.to_dict(),
                                "pipeline": pipeline_path.relative_to(self.root).as_posix()})

    def get_best(self) -> Optional[tuple[Any, Path]]:
        """(EvalResult, pipeline path) of the current best, or None."""
        from .evaluate import EvalResult

        b = self.state.get("best")
        if not b:
            return None
        return EvalResult(**b["result"]), self.root / b["pipeline"]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, time TEXT, event TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY, time TEXT, purpose TEXT, iteration INT, provider TEXT, model TEXT,
    cache_key TEXT, cached INT, input_tokens INT, output_tokens INT, latency_s REAL, error TEXT);
CREATE TABLE IF NOT EXISTS iterations (
    id INTEGER PRIMARY KEY, time TEXT, iteration INT, attempt INT, kind TEXT,
    hypothesis TEXT, rationale TEXT, code TEXT, eval_id TEXT, status TEXT,
    mean REAL, std REAL, fold_scores TEXT, decision TEXT, reason TEXT, mean_delta REAL,
    provider TEXT, model TEXT, p_value REAL);
"""
