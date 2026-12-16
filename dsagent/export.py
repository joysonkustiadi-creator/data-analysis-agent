"""Export finished runs as small replay bundles for the demo app.

    demo_runs/
      index.json             one entry per run (scores, kept / evaluated, benchmark context)
      <run id>/replay.json   everything the replay view shows
      <run id>/report.html   the run's own HTML report

A bundle holds no data rows: only column names, aggregate checks, scores, the LLM's
plan and hypotheses, and the pipeline code. It is read with nothing but json, so the
demo app does not need the agent, Docker or an LLM.
"""

from __future__ import annotations

import difflib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

from .report import _idea_of, gather
from .store import RunStore

BUNDLE_VERSION = 1
Log = Callable[[str], None]


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def _folds(v: Any) -> list[float]:
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except ValueError:
            return []
    return [float(x) for x in v] if isinstance(v, list) else []


def _diff(before: str, after: str) -> str:
    return "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                        "current_best.py", "candidate.py", n=2))


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-")


def run_replay(run_dir: Path, bench_result: Optional[dict] = None, bench_baselines: Optional[dict] = None,
               title: Optional[str] = None) -> dict[str, Any]:
    """Everything the replay view needs, from a finished run folder."""
    store = RunStore(run_dir)
    f = gather(store)
    spec, state = store.spec, f.state
    plan = f.plan
    follows_plan = "plan_next" in state  # agent version 2 records how far it got through the plan
    ideas = plan.get("ideas") or []

    # the pipeline each candidate was compared against, to show what it changed
    start_label = f.start["label"] if f.start else None
    start_file = store.root / "pipelines" / f"{start_label}.py" if start_label else None
    best_code = start_file.read_text(encoding="utf-8") if start_file and start_file.exists() else ""
    best_label, best_mean = start_label, f.start["mean"] if f.start else None

    steps = []
    for r in f.iterations:
        code = r["code"] or ""
        step = {
            "iteration": r["iteration"], "attempt": r["attempt"], "kind": r["kind"],
            "idea": _idea_of(f, r), "hypothesis": r["hypothesis"] or "", "rationale": r["rationale"] or "",
            "plan_idea": r["iteration"] if follows_plan and r["iteration"] <= len(ideas) else None,
            "status": r["status"], "decision": r["decision"] or ("failed" if r["eval_id"] else "rejected"),
            "reason": r["reason"] or "", "mean": r["mean"], "std": r["std"], "fold_scores": _folds(r["fold_scores"]),
            "mean_delta": r["mean_delta"], "p_value": r["p_value"],
            "compared_with": best_label, "best_before": best_mean,
            "code": code, "diff": _diff(best_code, code) if code and best_code else "",
            "provider": r["provider"], "model": r["model"],
        }
        steps.append(step)
        if step["decision"] == "keep":
            best_code, best_mean = code, r["mean"]
            best_label = f"iter{r['iteration']}" + (f"_fix{r['attempt']}" if r["attempt"] else "")

    calls = [c for c in f.llm_calls if not c.get("error")]
    by_purpose: dict[str, int] = {}
    for c in calls:
        by_purpose[c["purpose"]] = by_purpose.get(c["purpose"], 0) + 1
    eda = f.eda
    rid = title or store.run_id
    return {
        "bundle_version": BUNDLE_VERSION,
        "id": _slug(rid), "title": rid, "run_id": store.run_id,
        "task": {"type": spec.task_type, "target": spec.target, "metric": f.metric, "higher_better": f.higher_better,
                 "classes": len(spec.class_labels or []) or None, "cv": store.plan.describe(),
                 "dev_rows": len(store.plan.dev_idx), "holdout_rows": len(store.plan.holdout_idx),
                 "features": {k: len(v) for k, v in spec.roles.__dict__.items() if isinstance(v, list)}},
        "baselines": [{"label": b["label"].removeprefix("baseline_"), "mean": b["mean"], "std": b["std"],
                       "fold_scores": _folds(b.get("fold_scores"))} for b in f.baselines],
        "start": {"label": start_label, "mean": f.start["mean"] if f.start else None, "code": (
            start_file.read_text(encoding="utf-8") if start_file and start_file.exists() else "")},
        "final": ({"label": f.best.label, "mean": f.best.mean, "std": f.best.std,
                   "fold_scores": list(f.best.fold_scores), "code": f.best_code} if f.best else None),
        "holdout": ({k: f.holdout.get(k) for k in ("score", "ci95", "n_rows", "pipeline_label", "gap")}
                    if f.holdout else None),
        "plan": {"findings": plan.get("findings") or [], "ideas": ideas, "adjusted": plan.get("adjusted") or "",
                 "model": f"{plan.get('provider', '')}:{plan.get('model', '')}".strip(":"),
                 "followed_in_order": follows_plan},
        "eda": ({"findings": [{"severity": x.severity, "kind": x.kind, "message": x.message, "columns": x.columns}
                              for x in eda.sorted_findings()],
                 "signal": eda.signal[:12], "signal_name": eda.signal_name,
                 "drift_auc": getattr(eda, "drift_auc", None)} if eda else None),
        "steps": steps,
        "llm": {"calls": len(calls), "cached": sum(1 for c in calls if c.get("cached")),
                "input_tokens": sum(c.get("input_tokens") or 0 for c in calls),
                "output_tokens": sum(c.get("output_tokens") or 0 for c in calls),
                "models": sorted({f"{c['provider']}:{c['model']}" for c in calls if c.get("provider")}),
                "by_purpose": by_purpose, "errors": sum(1 for c in f.llm_calls if c.get("error"))},
        "benchmark": ({"dataset": bench_result.get("dataset"), "run": bench_result.get("run"),
                       "seed": bench_result.get("seed"), "agent_version": bench_result.get("agent_version", 1),
                       "test": bench_result.get("test"), "minutes": bench_result.get("minutes"),
                       "stop_reason": bench_result.get("stop_reason"),
                       "baselines_test": {k: bench_baselines.get(k) for k in ("dummy", "lightgbm", "flaml")}
                       if bench_baselines else None} if bench_result else None),
        "created": state.get("created"),
    }


def _index_entry(r: dict) -> dict:
    s = r["steps"]
    return {
        "id": r["id"], "title": r["title"], "task_type": r["task"]["type"], "metric": r["task"]["metric"],
        "higher_better": r["task"]["higher_better"], "start": r["start"]["mean"],
        "final_cv": r["final"]["mean"] if r["final"] else None,
        "final_label": r["final"]["label"] if r["final"] else None,
        "holdout": r["holdout"]["score"] if r["holdout"] else None,
        "kept": sum(1 for x in s if x["decision"] == "keep"),
        "evaluated": sum(1 for x in s if x["decision"] in ("keep", "revert", "failed")),
        "benchmark": r["benchmark"],
    }


def write_bundle(replay: dict, run_dir: Path, out_dir: Path) -> Path:
    d = Path(out_dir) / replay["id"]
    _write_json(d / "replay.json", replay)
    report = Path(run_dir) / "report.html"
    if report.exists():
        shutil.copyfile(report, d / "report.html")
    return d


def _update_index(out_dir: Path, entries: list[dict]) -> Path:
    path = Path(out_dir) / "index.json"
    old = _read_json(path)["runs"] if path.exists() else []
    merged = {e["id"]: e for e in old}
    merged.update({e["id"]: e for e in entries})
    _write_json(path, {"bundle_version": BUNDLE_VERSION, "updated": datetime.now().isoformat(timespec="seconds"),
                       "runs": sorted(merged.values(), key=lambda e: e["id"])})
    return path


def _resolve_run_dir(bench_dir: Path, recorded: str) -> Path:
    """Result files store run_dir as written on the machine that ran it (maybe with backslashes)."""
    parts = re.split(r"[\\/]+", recorded)
    return Path(bench_dir) / "runs" / parts[-2] / parts[-1]


def export_bench(bench_dir: Path, out_dir: Path, log: Log = print) -> list[str]:
    """Bundle every finished benchmark run (bench/results/*/agent_*.json)."""
    bench_dir, entries = Path(bench_dir), []
    for res in sorted((bench_dir / "results").glob("*/agent_*.json")):
        if res.name.endswith(".incomplete.json"):
            continue
        r = _read_json(res)
        run_dir = _resolve_run_dir(bench_dir, r["run_dir"])
        if not (run_dir / "host" / "task.json").exists():
            log(f"skipped {res.parent.name} run {r['run']}: run folder {run_dir} not found")
            continue
        base_path = res.parent / "baselines.json"
        replay = run_replay(run_dir, r, _read_json(base_path) if base_path.exists() else None,
                            title=f"{r['dataset']}-run{r['run']}")
        write_bundle(replay, run_dir, out_dir)
        entries.append(_index_entry(replay))
        log(f"exported {replay['id']:14s} {len(replay['steps'])} steps")
    if entries:
        _update_index(out_dir, entries)
    return [e["id"] for e in entries]


def export_run(run_dir: Path, out_dir: Path, name: Optional[str] = None, log: Log = print) -> str:
    """Bundle one run folder (for example a demo run made with `python -m dsagent run`)."""
    replay = run_replay(Path(run_dir), title=name)
    write_bundle(replay, Path(run_dir), out_dir)
    _update_index(out_dir, [_index_entry(replay)])
    log(f"exported {replay['id']} ({len(replay['steps'])} steps)")
    return replay["id"]
