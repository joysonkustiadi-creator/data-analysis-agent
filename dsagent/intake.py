"""Stage 0: load the user's files, validate them and detect column roles.

Everything here is deterministic. Problems that would make results
meaningless raise ``IntakeError``; softer issues become warnings that are
shown to the user and later passed to the LLM.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .config import DEFAULT_HOLDOUT_FRAC, DEFAULT_LIMITS, DEFAULT_N_FOLDS, DEFAULT_N_REPEATS, DEFAULT_SEED, Limits
from .metrics import DEFAULT_METRIC, get_metric, metrics_for
from .task import ColumnRoles, TaskSpec

_ID_NAME = re.compile(r"(^id$|^id[_\s-]|[_\s-]id$|^uuid$|^index$|^unnamed: ?0$|^row_?num(ber)?$)", re.I)
_DATE_LIKE = re.compile(r"\d{1,4}[-/.:]\d{1,2}")


class IntakeError(ValueError):
    """The input cannot be used as given. The message says how to fix it."""


@dataclass
class IntakeResult:
    train: pd.DataFrame  # cleaned, rows with missing target removed, index reset
    spec: TaskSpec
    test: Optional[pd.DataFrame] = None
    sample_submission: Optional[pd.DataFrame] = None
    submission_id_col: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    n_rows_raw: int = 0
    n_dropped_missing_target: int = 0


# ----------------------------------------------------------------------------- loading


def load_table(path: str | Path, limits: Limits = DEFAULT_LIMITS, what: str = "file") -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise IntakeError(f"{what} not found: {path}")
    size_mb = path.stat().st_size / 1e6
    if size_mb > limits.max_file_mb:
        raise IntakeError(f"{what} is {size_mb:.0f} MB; the limit is {limits.max_file_mb:.0f} MB")
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:  # noqa: BLE001 - surface any parser problem clearly
        raise IntakeError(f"could not read {what} {path.name} as CSV: {e}") from e
    if df.shape[0] > limits.max_rows:
        raise IntakeError(f"{what} has {df.shape[0]:,} rows; the limit is {limits.max_rows:,}")
    if df.shape[1] > limits.max_cols:
        raise IntakeError(f"{what} has {df.shape[1]} columns; the limit is {limits.max_cols}")
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        raise IntakeError(f"{what} has duplicate column names: {dups}")
    return df


# ----------------------------------------------------------------------------- helpers


def _is_textual(s: pd.Series) -> bool:
    return (
        pd.api.types.is_object_dtype(s)
        or pd.api.types.is_string_dtype(s)
        or isinstance(s.dtype, pd.CategoricalDtype)
    ) and not pd.api.types.is_bool_dtype(s)


def _to_plain_strings(s: pd.Series) -> pd.Series:
    """Categorical values as Python strings with NaN for missing (stable across pandas 2/3)."""
    out = s.astype(object)
    mask = out.notna()
    out = out.where(~mask, out.astype(str))
    return out.where(mask, np.nan).astype(object)


def _parse_datetime(s: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(s, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            return pd.to_datetime(s, errors="coerce")


def _looks_like_datetime(s: pd.Series) -> bool:
    sample = s.dropna().astype(str).head(300)
    if sample.empty or sample.str.match(_DATE_LIKE).mean() < 0.9:
        return False
    return _parse_datetime(sample).notna().mean() >= 0.95


def _json_safe(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


# ----------------------------------------------------------------------------- roles


def detect_roles(
    df: pd.DataFrame,
    target: str,
    id_col: Optional[str] = None,
    time_col: Optional[str] = None,
    group_col: Optional[str] = None,
) -> tuple[pd.DataFrame, ColumnRoles, list[str]]:
    """Assign every non-target column a role and normalise its dtype.

    Returns the converted frame, the roles and human-readable warnings.
    """
    df = df.copy()
    roles = ColumnRoles()
    notes: list[str] = []
    n = len(df)

    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        nonnull = int(s.notna().sum())
        nunique = int(s.nunique(dropna=True))

        if col in (id_col, group_col):
            roles.id.append(col)
            if col == group_col and _is_textual(s):
                df[col] = _to_plain_strings(s)
            continue
        if col == time_col:
            parsed = s if pd.api.types.is_datetime64_any_dtype(s) else _parse_datetime(s)
            bad = int(parsed.isna().sum() - s.isna().sum())
            if bad > 0:
                raise IntakeError(f"time column {col!r} has {bad} values that are not dates")
            df[col] = parsed
            roles.datetime.append(col)
            continue
        if nunique <= 1:
            roles.constant.append(col)
            notes.append(f"column {col!r} is constant and will be ignored")
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            roles.datetime.append(col)
        elif pd.api.types.is_bool_dtype(s):
            df[col] = s.astype(float)
            roles.numeric.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            all_unique_ints = nunique == nonnull == n and pd.api.types.is_integer_dtype(s)
            if _ID_NAME.search(str(col)) and all_unique_ints:
                roles.id.append(col)
                notes.append(f"column {col!r} looks like a row ID and will not be used as a feature")
            else:
                roles.numeric.append(col)
        elif _is_textual(s):
            avg_len = s.dropna().astype(str).str.len().mean() if nonnull else 0.0
            if _looks_like_datetime(s):
                df[col] = _parse_datetime(s)
                roles.datetime.append(col)
            elif _ID_NAME.search(str(col)) and nunique == nonnull:
                roles.id.append(col)
                notes.append(f"column {col!r} looks like a row ID and will not be used as a feature")
            elif nunique > 0.5 * max(nonnull, 1) and avg_len > 20:
                df[col] = _to_plain_strings(s)
                roles.text.append(col)
                notes.append(f"column {col!r} looks like free text; baselines ignore text columns")
            elif nunique == nonnull and nonnull > 50:
                roles.id.append(col)
                notes.append(f"column {col!r} is unique on every row (ID-like) and will not be used")
            else:
                df[col] = _to_plain_strings(s)
                roles.categorical.append(col)
                if nunique > 1000:
                    notes.append(f"categorical column {col!r} has {nunique} levels (very high cardinality)")
        else:
            notes.append(f"column {col!r} has unsupported dtype {s.dtype} and will be ignored")
            roles.constant.append(col)
    return df, roles, notes


# ----------------------------------------------------------------------------- target


def guess_task_type(y: pd.Series) -> str:
    nunique = y.nunique(dropna=True)
    if nunique == 2:
        return "binary"
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y):
        values = y.dropna().to_numpy(dtype=float)
        integer_valued = np.all(np.mod(values, 1) == 0)
        if integer_valued and nunique <= 20:
            return "multiclass"
        return "regression"
    return "multiclass"


def _encode_classes(y: pd.Series) -> tuple[np.ndarray, list[Any]]:
    try:
        labels = sorted(y.unique().tolist())
    except TypeError:  # mixed types
        labels = sorted(y.astype(str).unique().tolist())
        y = y.astype(str)
    mapping = {lab: i for i, lab in enumerate(labels)}
    return y.map(mapping).to_numpy(dtype=int), [_json_safe(v) for v in labels]


# ----------------------------------------------------------------------------- main entry


def run_intake(
    train_path: str | Path,
    target: str,
    test_path: str | Path | None = None,
    sample_submission_path: str | Path | None = None,
    task_type: Optional[str] = None,
    metric: Optional[str] = None,
    id_col: Optional[str] = None,
    time_col: Optional[str] = None,
    group_col: Optional[str] = None,
    holdout_frac: float = DEFAULT_HOLDOUT_FRAC,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    limits: Limits = DEFAULT_LIMITS,
    n_repeats: int = DEFAULT_N_REPEATS,
) -> IntakeResult:
    train = load_table(train_path, limits, "train file")
    return intake_frames(
        train,
        target,
        test=load_table(test_path, limits, "test file") if test_path else None,
        sample_submission=load_table(sample_submission_path, limits, "sample submission")
        if sample_submission_path
        else None,
        task_type=task_type,
        metric=metric,
        id_col=id_col,
        time_col=time_col,
        group_col=group_col,
        holdout_frac=holdout_frac,
        n_folds=n_folds,
        seed=seed,
        limits=limits,
        n_repeats=n_repeats,
    )


def intake_frames(
    train: pd.DataFrame,
    target: str,
    test: Optional[pd.DataFrame] = None,
    sample_submission: Optional[pd.DataFrame] = None,
    task_type: Optional[str] = None,
    metric: Optional[str] = None,
    id_col: Optional[str] = None,
    time_col: Optional[str] = None,
    group_col: Optional[str] = None,
    holdout_frac: float = DEFAULT_HOLDOUT_FRAC,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    limits: Limits = DEFAULT_LIMITS,
    n_repeats: int = DEFAULT_N_REPEATS,
) -> IntakeResult:
    """Same as :func:`run_intake` but for frames already in memory."""
    notes: list[str] = []

    # --- column arguments ---------------------------------------------------------
    if target not in train.columns:
        raise IntakeError(f"target column {target!r} not found. Columns: {list(train.columns)}")
    for name, col in (("id", id_col), ("time", time_col), ("group", group_col)):
        if col is not None and col not in train.columns:
            raise IntakeError(f"{name} column {col!r} not found in the train file")
        if col is not None and col == target:
            raise IntakeError(f"the {name} column cannot be the target")
    if time_col and group_col:
        raise IntakeError("use either a time column or a group column for splitting, not both")
    if not 0.05 <= holdout_frac <= 0.5:
        raise IntakeError("holdout fraction must be between 0.05 and 0.5")
    if not 2 <= n_folds <= 10:
        raise IntakeError("number of folds must be between 2 and 10")
    if not 1 <= n_repeats <= 5:
        raise IntakeError("number of CV repeats must be between 1 and 5")

    # --- target -------------------------------------------------------------------
    n_raw = len(train)
    missing = int(train[target].isna().sum())
    if missing:
        train = train[train[target].notna()]
        notes.append(f"dropped {missing} rows with a missing target")
    train = train.reset_index(drop=True)
    if len(train) < limits.min_rows:
        raise IntakeError(f"only {len(train)} labelled rows; at least {limits.min_rows} are needed")

    y = train[target]
    task_type = task_type or guess_task_type(y)
    if task_type not in ("binary", "multiclass", "regression"):
        raise IntakeError(f"unknown task type {task_type!r}")

    class_labels: Optional[list[Any]] = None
    if task_type == "regression":
        y_num = pd.to_numeric(y, errors="coerce")
        if y_num.isna().any():
            raise IntakeError("regression target contains non-numeric values")
        if not np.isfinite(y_num.to_numpy(dtype=float)).all():
            raise IntakeError("regression target contains infinite values")
        y_enc = y_num.to_numpy(dtype=float)
    else:
        y_enc, class_labels = _encode_classes(y)
        k = len(class_labels)
        if task_type == "binary" and k != 2:
            raise IntakeError(f"binary task needs exactly 2 classes, found {k}")
        if task_type == "multiclass" and k < 3:
            task_type = "binary" if k == 2 else task_type
        if k < 2:
            raise IntakeError("the target has only one class")
        if k > limits.max_classes:
            raise IntakeError(f"target has {k} classes; the limit is {limits.max_classes}")
        counts = np.bincount(y_enc)
        if counts.min() < 2:
            rare = [class_labels[i] for i in np.where(counts < 2)[0]]
            raise IntakeError(f"classes {rare} have fewer than 2 rows; merge or remove them")
        if counts.min() < n_folds * 2:
            notes.append(f"smallest class has only {counts.min()} rows; fold scores will be noisy")
        if counts.min() / counts.sum() < 0.05:
            notes.append("target is imbalanced (smallest class < 5%); prefer AUC or F1 over accuracy")

    # --- metric -------------------------------------------------------------------
    metric = metric or DEFAULT_METRIC[task_type]
    m = get_metric(metric)
    if task_type not in m.task_types:
        raise IntakeError(f"metric {metric!r} does not fit a {task_type} task; options: {metrics_for(task_type)}")

    # --- roles --------------------------------------------------------------------
    train, roles, role_notes = detect_roles(train, target, id_col, time_col, group_col)
    notes += role_notes
    if not roles.features():
        raise IntakeError("no usable feature columns were found")
    train[target] = y_enc

    split_strategy = "time" if time_col else "group" if group_col else "random"
    if split_strategy == "random" and roles.datetime:
        notes.append(
            f"date columns {roles.datetime} found but no time column was given; "
            "if rows are ordered in time, pass --time-col to avoid an over-optimistic score"
        )

    spec = TaskSpec(
        target=target,
        task_type=task_type,  # type: ignore[arg-type]
        metric=metric,
        roles=roles,
        split_strategy=split_strategy,  # type: ignore[arg-type]
        id_col=id_col or (roles.id[0] if len(roles.id) == 1 and roles.id[0] != group_col else None),
        time_col=time_col,
        group_col=group_col,
        class_labels=class_labels,
        seed=seed,
        holdout_frac=holdout_frac,
        n_folds=n_folds,
        n_repeats=n_repeats,
    )

    # --- test file ----------------------------------------------------------------
    submission_id_col = None
    if test is not None:
        test, test_notes = _validate_test(test, train, spec)
        notes += test_notes
        submission_id_col = _pick_submission_id(test, spec, sample_submission)
    if sample_submission is not None and test is not None and len(sample_submission) != len(test):
        notes.append(
            f"sample submission has {len(sample_submission)} rows but the test file has {len(test)}"
        )

    return IntakeResult(
        train=train,
        spec=spec,
        test=test,
        sample_submission=sample_submission,
        submission_id_col=submission_id_col,
        warnings=notes,
        n_rows_raw=n_raw,
        n_dropped_missing_target=missing,
    )


def _validate_test(test: pd.DataFrame, train: pd.DataFrame, spec: TaskSpec) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    test = test.copy().reset_index(drop=True)
    roles = spec.roles
    if spec.target in test.columns:
        notes.append("test file contains the target column; it was removed")
        test = test.drop(columns=[spec.target])
    missing = [c for c in roles.features() if c not in test.columns]
    if missing:
        raise IntakeError(f"test file is missing feature columns: {missing}")
    extra = [c for c in test.columns if c not in roles.all_columns()]
    if extra:
        notes.append(f"test file has extra columns that will be ignored: {extra}")

    for col in roles.numeric:
        if not pd.api.types.is_numeric_dtype(test[col]) or pd.api.types.is_bool_dtype(test[col]):
            before = test[col].isna().sum()
            test[col] = pd.to_numeric(test[col], errors="coerce")
            bad = int(test[col].isna().sum() - before)
            if bad:
                notes.append(f"test column {col!r}: {bad} non-numeric values became missing")
    for col in roles.datetime:
        test[col] = _parse_datetime(test[col]) if not pd.api.types.is_datetime64_any_dtype(test[col]) else test[col]
    for col in roles.categorical + roles.text:
        test[col] = _to_plain_strings(test[col])
    for col in roles.categorical:
        seen = set(train[col].dropna().unique())
        unseen = test[col].dropna()[~test[col].dropna().isin(seen)]
        if len(unseen):
            notes.append(
                f"test column {col!r}: {len(unseen)} rows have categories never seen in training"
            )
    keep = [c for c in test.columns if c in roles.all_columns()]
    return test[keep], notes


def _pick_submission_id(
    test: pd.DataFrame, spec: TaskSpec, sample_submission: Optional[pd.DataFrame]
) -> Optional[str]:
    if sample_submission is not None and len(sample_submission.columns):
        first = sample_submission.columns[0]
        if first in test.columns:
            return first
    if spec.id_col and spec.id_col in test.columns:
        return spec.id_col
    return None
