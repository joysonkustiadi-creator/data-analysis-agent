"""Stage 6-7: lock in the result.

    best pipeline -> holdout (once) -> refit on all labelled rows -> submission.csv -> report.html
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .evaluate import HoldoutResult, predict_test, score_holdout
from .executors import Executor
from .llm import LLMClient
from .report import write_report
from .store import RunStore


@dataclass
class FinalizeResult:
    holdout: dict
    holdout_new: bool
    submission: Optional[Path]
    report: Path
    summary_note: str


def finalize(store: RunStore, executor: Executor, llm: Optional[LLMClient] = None,
             log: Callable[[str], None] = print) -> FinalizeResult:
    best = store.get_best()
    if best is None:
        raise RuntimeError("no pipeline evaluated yet; run `baseline` or `agent` first")
    result, path = best
    code = path.read_text(encoding="utf-8")

    new = False
    if not store.state["holdout_scored"]:
        h: HoldoutResult = score_holdout(store, code, executor, cv_mean=result.mean, label=result.label)
        if not h.ok:
            raise RuntimeError(f"holdout scoring failed: {h.error}")
        new = True
        ci = f"  95% CI [{h.ci95[0]:.4f}, {h.ci95[1]:.4f}]" if h.ci95 else ""
        log(f"holdout {h.metric} = {h.score:.4f}{ci}  ({h.n_rows} rows; CV was {result.mean:.4f})")
    else:
        log("holdout already scored for this run; reusing that result (it is never scored twice)")
    holdout = store.state["holdout_result"]

    submission = None
    if store.load_test() is not None:
        if holdout.get("pipeline_label") in ("", None, result.label):
            submission = predict_test(store, code, executor)
            log(f"submission written: {submission}")
        else:
            log(f"! not writing a submission: the holdout was scored for {holdout['pipeline_label']}, "
                f"but the best pipeline is now {result.label}")

    report, note = write_report(store, llm)
    log(f"report written: {report}" + (f"  ({note})" if note else ""))
    return FinalizeResult(holdout, new, submission, report, note)
