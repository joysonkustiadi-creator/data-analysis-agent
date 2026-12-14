"""Prompt templates for the improve loop.

Design choices:
  * ONE change per experiment, so every row of the log tests one hypothesis.
  * The complete file is returned each time (no diffs): simpler for free-tier models.
  * The model sees the keep rule, so it knows noise-level tweaks will be reverted.
"""

from __future__ import annotations

from typing import Optional

from .proposal import ALLOWED_MODULES

SYSTEM = """You are an expert machine-learning engineer improving a model for tabular data through careful, \
controlled experiments. Each turn you propose ONE focused change to the current best pipeline, \
state the hypothesis behind it, and return the complete new pipeline.py.

Rules for pipeline.py
1. Define `build_pipeline(task)` that returns an UNFITTED scikit-learn compatible estimator \
(fit / predict{proba_rule}).
2. ALL preprocessing and feature engineering must live inside the returned estimator \
(sklearn Pipeline, ColumnTransformer, FunctionTransformer, or your own class with fit/transform). \
The harness fits it separately on each training fold. Never compute statistics outside fit().
3. X is a pandas DataFrame holding ONLY the feature columns, with their original names \
(ID columns are already removed); y holds the encoded target ({target_rule}).
4. Feature names by role are in task["columns"] (keys: numeric, categorical, datetime, text). \
Categorical values are strings with NaN for missing (fill NaN before models that cannot handle it, \
e.g. CatBoost cat_features); datetime columns are pandas datetime64; numeric columns may contain NaN.
5. Allowed imports only: {allowed}. No file, network or OS access. Installed versions: \
{versions}. Write code for exactly these versions (e.g. scikit-learn >= 1.2 uses \
OneHotEncoder(sparse_output=...), not sparse=...). For CatBoost pass allow_writing_files=False.
6. Use random_state=task["seed"] where available and single-threaded training \
(n_jobs=1 / thread_count=1). One evaluation ({n_folds} model fits on {n_rows} rows) must finish \
within {timeout} seconds.
7. Return the COMPLETE file, not a diff. Do not repeat an experiment that was already tried. \
Make exactly ONE change per experiment so its effect can be measured; if several ideas in a row \
did not help, try a different model family instead of more tweaks.
8. Tree models (LightGBM, XGBoost, CatBoost, random forests) are unaffected by monotonic transforms \
of a single feature (log, scaling, rank or quantile transforms), so never spend an experiment on \
those for a tree model; they only matter for linear, distance-based or neural models.

Answer in exactly this format, replacing every "..." with your own text:
<hypothesis>...</hypothesis>
<rationale>...</rationale>
<code>
```python
...
```
</code>
where <hypothesis> is ONE sentence saying what you change, <rationale> is one or two sentences \
on why it should help here (refer to the data profile or past results), and <code> holds the \
complete pipeline.py."""


def system_prompt(task_type: str, needs_proba: bool, n_folds: int, n_rows: int, timeout_s: int,
                  versions: Optional[dict] = None) -> str:
    vtext = ", ".join(f"{k} {v}" for k, v in sorted((versions or {}).items())) or "unknown"
    return SYSTEM.format(
        versions=vtext,
        proba_rule=", plus predict_proba" if needs_proba else "",
        target_rule="integer class ids 0..K-1" if task_type != "regression" else "float values",
        allowed=", ".join(sorted(m for m in ALLOWED_MODULES if m != "__future__")),
        n_folds=n_folds, n_rows=n_rows, timeout=timeout_s,
    )


def propose_message(
    profile: str,
    analysis: str,
    best_label: str,
    best_summary: str,
    best_code: str,
    baselines: str,
    history: str,
    evals_left: int,
    keep_rule: str,
    directive: str = "Propose the next experiment.",
) -> str:
    analysis_block = f"\n\n{analysis}" if analysis else ""
    return f"""{profile}{analysis_block}

## Baselines
{baselines}

## Current best pipeline: {best_label}
{best_summary}
```python
{best_code.strip()}
```

## Experiment history (oldest first)
{history or "No experiments yet."}

## Budget and rules
{evals_left} evaluations left. {keep_rule}

{directive}"""


def plan_directive(number: int, idea: str) -> str:
    return (f"Implement idea {number} of your plan now:\n{number}. {idea}\n"
            "Apply it to the current best pipeline. If the idea tunes a model that has since been "
            "replaced, apply the same kind of change to the current model; if it names a different "
            "model family, switch to that family. Make only this change.")


def repair_message(status: str, stage: Optional[str], error: str, traceback_tail: Optional[str]) -> str:
    tb = ""
    if traceback_tail:
        lines = traceback_tail.strip().splitlines()[-25:]
        tb = "\nLast lines of the traceback:\n```\n" + "\n".join(lines) + "\n```"
    where = f" at stage `{stage}`" if stage else ""
    return (f"The pipeline failed ({status}{where}): {error}{tb}\n\n"
            "Fix the problem while keeping the same idea. Answer in the same format.")


def rejection_message(problems: list[str]) -> str:
    bullet = "\n".join(f"- {p}" for p in problems)
    return f"Your answer cannot be run:\n{bullet}\n\nFix these problems and answer in the same format."


def duplicate_message() -> str:
    return ("That code is identical to an experiment that was already evaluated. "
            "Propose a different change. Answer in the same format.")


PLAN_SYSTEM = """You are an expert machine-learning engineer planning experiments for a tabular \
prediction task. Read the task, the data profile, the automatic data findings and the baseline \
results. Do not write code yet.

Answer in exactly this format, replacing every "..." with your own text:
<findings>
- ...
</findings>
<ideas>
1. ...
</ideas>
where <findings> holds 3 to 6 bullet points on what in this data matters for modelling, and \
<ideas> holds 5 to 8 experiment ideas, most promising first. Rules for the ideas:
- Each idea is exactly ONE change to the current best pipeline (never bundle several changes), \
followed by a short reason grounded in the findings.
- Cover at least two different model families, and put at least one model that is NOT a \
tree ensemble (for example regularized logistic or linear regression with scaled numerics \
and one-hot categoricals) among the first three ideas. On small or mostly additive data a \
linear model can win, and the experiments run through the ideas in your order.
- Tree models are unaffected by monotonic transforms of a single feature (log, scaling, \
quantile), so never propose those for a tree model.
- Ideas that the automatic checks argue against (for example, features with almost no signal \
on their own) go last, if at all."""


def plan_message(profile: str, eda_text: str, baselines: str) -> str:
    return f"""{profile}

{eda_text}

## Baselines (cross-validated)
{baselines}

Write the findings and the ranked experiment plan."""


def analysis_section(eda_text: Optional[str], ideas: Optional[list[str]]) -> str:
    parts = []
    if eda_text:
        parts.append(eda_text)
    if ideas:
        numbered = "\n".join(f"{i}. {idea}" for i, idea in enumerate(ideas, 1))
        parts.append("## Your experiment plan (the experiments run through it in this order)\n"
                     + numbered)
    return "\n\n".join(parts)
