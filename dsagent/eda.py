"""Stage 3: automatic exploratory data analysis.

Deterministic checks that a careful data scientist runs before modelling.
Everything is computed on the DEV rows only (plus unlabelled test features for
the drift check); the holdout stays untouched. The LLM later reads the
findings as aggregates, never rows.

Checks
  quality     missing values, near-constant columns, duplicates (and conflicting
              labels), high cardinality, skew, extreme outliers, redundant pairs
  target      class imbalance / skewed regression target
  signal      single-feature strength of every feature (out-of-fold for categories)
  leakage     features that predict the target almost perfectly on their own
  drift       adversarial validation: can a model tell dev rows from test rows?
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from .config import TARGET_COL
from .store import RunStore

SAMPLE_ROWS = 20_000
_SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


@dataclass
class Finding:
    severity: str  # critical | warning | info
    kind: str
    message: str
    columns: list[str] = field(default_factory=list)
    value: Optional[float] = None


@dataclass
class EDAReport:
    n_rows: int
    n_features: int
    task_type: str
    findings: list[Finding] = field(default_factory=list)
    signal: list[dict[str, Any]] = field(default_factory=list)  # column, role, score
    signal_name: str = ""
    missing: list[tuple[str, float]] = field(default_factory=list)
    target: dict[str, Any] = field(default_factory=dict)
    drift_auc: Optional[float] = None
    drift_top: list[tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "EDAReport":
        d = dict(d)
        d["findings"] = [Finding(**f) for f in d["findings"]]
        d["missing"] = [tuple(x) for x in d["missing"]]
        d["drift_top"] = [tuple(x) for x in d["drift_top"]]
        return cls(**d)

    def sorted_findings(self) -> list[Finding]:
        return sorted(self.findings, key=lambda f: (_SEVERITY_ORDER.get(f.severity, 3), f.kind))

    def prompt_text(self, max_findings: int = 14, max_signal: int = 12) -> str:
        lines = ["## Data findings (automatic checks on the dev rows)"]
        for f in self.sorted_findings()[:max_findings]:
            lines.append(f"- [{f.severity}] {f.message}")
        if len(self.findings) > max_findings:
            lines.append(f"- ... {len(self.findings) - max_findings} minor findings not shown")
        if self.signal:
            top = ", ".join(f"{s['column']} {s['score']:.3f}" for s in self.signal[:max_signal])
            lines.append(f"Single-feature signal ({self.signal_name}; higher = stronger alone): {top}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- helpers


def _numeric_view(s: pd.Series) -> pd.Series:
    """A numeric version of any feature column (dates -> days, text -> length)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return (s - s.min()).dt.total_seconds() / 86400.0
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    return s.astype(str).str.len().where(s.notna()).astype(float)


def _oof_target_mean(s: pd.Series, y: np.ndarray, classification: bool, seed: int) -> np.ndarray:
    """Out-of-fold mean target per category, so high cardinality cannot fake signal."""
    s = s.astype(object).where(s.notna(), "__missing__").astype(str).to_numpy()
    out = np.full(len(s), np.nan)
    splitter = (StratifiedKFold(3, shuffle=True, random_state=seed) if classification
                else KFold(3, shuffle=True, random_state=seed))
    prior = float(np.mean(y))
    for tr, va in splitter.split(s, y if classification else None):
        means = pd.Series(y[tr]).groupby(s[tr]).mean()
        out[va] = pd.Series(s[va]).map(means).fillna(prior).to_numpy()
    return out


def _binary_signal(x: np.ndarray, y: np.ndarray) -> float:
    x = np.where(np.isfinite(x), x, np.nanmedian(x) if np.isfinite(x).any() else 0.0)
    if np.unique(x).size < 2:
        return 0.5
    auc = roc_auc_score(y, x)
    return float(max(auc, 1 - auc))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x)
    if ok.sum() < 10 or np.unique(x[ok]).size < 2:
        return 0.0
    r = pd.Series(x[ok]).rank().corr(pd.Series(y[ok]).rank())
    return float(abs(r)) if np.isfinite(r) else 0.0


def _norm_mutual_info(x_codes: np.ndarray, y: np.ndarray) -> float:
    joint = pd.crosstab(x_codes, y).to_numpy().astype(float)
    p = joint / joint.sum()
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(p * np.log(p / (px @ py)))
        hy = -np.nansum(py * np.log(py))
    return float(mi / hy) if hy > 0 else 0.0


# ----------------------------------------------------------------------------- checks


def _quality(X: pd.DataFrame, y: np.ndarray, roles, report: EDAReport) -> None:
    F = report.findings
    n = len(X)
    miss = X.isna().mean().sort_values(ascending=False)
    report.missing = [(c, round(float(v), 4)) for c, v in miss.items() if v > 0]
    for c, v in report.missing:
        if v >= 0.3:
            F.append(Finding("warning", "missing", f"{c!r} is {v:.0%} missing; consider an indicator "
                             "column or dropping it", [c], v))
    light = [f"{c} ({v:.1%})" for c, v in report.missing if v < 0.3]
    if light:
        F.append(Finding("info", "missing", "columns with some missing values: " + ", ".join(light[:8]),
                         [c for c, v in report.missing if v < 0.3]))

    for c in X.columns:
        top = X[c].value_counts(normalize=True, dropna=False)
        if len(top) and top.iloc[0] >= 0.99:
            F.append(Finding("warning", "near_constant", f"{c!r} has the same value in "
                             f"{top.iloc[0]:.1%} of rows; it carries almost no information", [c], float(top.iloc[0])))

    dup_mask = X.duplicated(keep=False)
    n_dup = int(X.duplicated().sum())
    if n_dup:
        groups = pd.DataFrame({"key": pd.util.hash_pandas_object(X, index=False), "y": y})[dup_mask.to_numpy()]
        conflicts = int((groups.groupby("key")["y"].nunique() > 1).sum())
        sev = "warning" if n_dup / n > 0.01 or conflicts else "info"
        msg = f"{n_dup} duplicate feature rows ({n_dup / n:.1%})"
        if conflicts:
            msg += f"; {conflicts} duplicate groups have conflicting targets (label noise ceiling)"
        F.append(Finding(sev, "duplicates", msg, [], float(n_dup)))

    for c in roles.categorical:
        k = int(X[c].nunique())
        if k > 50:
            F.append(Finding("info", "high_cardinality", f"{c!r} has {k} categories; ordinal or one-hot "
                             "encoding may struggle; consider target or frequency encoding inside the pipeline",
                             [c], float(k)))

    for c in roles.numeric:
        v = X[c].dropna().astype(float)
        if len(v) < 20 or v.nunique() < 3:
            continue
        skew = float(v.skew())
        if abs(skew) > 2:
            F.append(Finding("info", "skew", f"{c!r} is strongly skewed (skew {skew:.1f}); a log/quantile "
                             "transform may help linear models", [c], skew))
        q1, q3 = v.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr > 0:
            share = float(((v < q1 - 3 * iqr) | (v > q3 + 3 * iqr)).mean())
            if share > 0.01:
                F.append(Finding("info", "outliers", f"{c!r} has {share:.1%} extreme outliers (beyond 3 IQR); "
                                 "consider clipping or robust scaling", [c], share))

    num = [c for c in roles.numeric if X[c].nunique() > 2]
    if len(num) >= 2:
        corr = X[num].astype(float).corr().abs()
        seen = set()
        for i, a in enumerate(num):
            for b in num[i + 1:]:
                r = corr.loc[a, b]
                if np.isfinite(r) and r > 0.95 and (a, b) not in seen:
                    seen.add((a, b))
                    F.append(Finding("info", "redundant", f"{a!r} and {b!r} are almost collinear "
                                     f"(|r| = {r:.2f}); one may be enough", [a, b], float(r)))
    if n < 1000:
        F.append(Finding("info", "small_data", f"only {n} dev rows: prefer simpler or strongly "
                         "regularized models; fold scores will be noisy"))


def _target(y: np.ndarray, spec, report: EDAReport) -> None:
    if spec.is_classification:
        counts = np.bincount(y.astype(int), minlength=spec.n_classes)
        share = counts / counts.sum()
        report.target = {"labels": [str(v) for v in spec.class_labels], "counts": counts.tolist()}
        minority = float(share.min())
        if minority < 0.2:
            lab = spec.class_labels[int(share.argmin())]
            report.findings.append(Finding(
                "warning" if minority < 0.05 else "info", "imbalance",
                f"class {lab!r} is only {minority:.1%} of rows; class weights or threshold-free metrics matter",
                [], minority))
    else:
        v = pd.Series(y.astype(float))
        hist, edges = np.histogram(v, bins=20)
        report.target = {"hist": hist.tolist(), "edges": [float(e) for e in edges],
                         "mean": float(v.mean()), "std": float(v.std())}
        skew = float(v.skew())
        if abs(skew) > 1 and (v > 0).all():
            report.findings.append(Finding("info", "target_skew", f"the target is skewed (skew {skew:.1f}) and "
                                           "positive; modelling log(target) may help", [], skew))


def _signal(X: pd.DataFrame, y: np.ndarray, spec, report: EDAReport) -> None:
    roles = spec.roles
    rows = []
    for c in roles.features():
        role = next(r for r in ("numeric", "categorical", "datetime", "text") if c in getattr(roles, r))
        if spec.task_type == "multiclass":
            if role == "categorical":
                codes = X[c].astype(object).where(X[c].notna(), "__missing__").astype(str)
            else:
                codes = pd.qcut(_numeric_view(X[c]).rank(method="first"), q=10, labels=False, duplicates="drop")
                codes = codes.fillna(-1)
            score = _norm_mutual_info(np.asarray(codes), y)
        else:
            x = (_oof_target_mean(X[c], y, spec.is_classification, spec.seed) if role == "categorical"
                 else _numeric_view(X[c]).to_numpy(dtype=float))
            score = _binary_signal(x, y) if spec.task_type == "binary" else _spearman(x, y.astype(float))
        rows.append({"column": c, "role": role, "score": round(float(score), 4)})
    rows.sort(key=lambda r: -r["score"])
    report.signal = rows
    report.signal_name = {"binary": "univariate AUC", "multiclass": "normalized mutual information",
                          "regression": "|Spearman rho|"}[spec.task_type]

    limit = {"binary": 0.95, "multiclass": 0.9, "regression": 0.98}[spec.task_type]
    for r in rows:
        if r["score"] >= limit:
            report.findings.append(Finding(
                "critical", "leakage_suspect",
                f"{r['column']!r} predicts the target almost perfectly on its own ({report.signal_name} "
                f"{r['score']:.3f}); check it is known at prediction time, it may be target leakage",
                [r["column"]], r["score"]))
    weak = [r["column"] for r in rows if (r["score"] <= 0.52 if spec.task_type == "binary" else r["score"] <= 0.02)]
    if weak and len(weak) < len(rows):
        report.findings.append(Finding("info", "weak_features", "features with almost no signal on their own "
                                       f"(may still help in interactions): {', '.join(weak[:10])}", weak))


def _drift(X_dev: pd.DataFrame, X_test: pd.DataFrame, roles, seed: int, report: EDAReport) -> None:
    """Adversarial validation: AUC ~0.5 means test rows look like training rows."""
    from lightgbm import LGBMClassifier

    feats = roles.features()
    rng = np.random.default_rng(seed)
    a = X_dev[feats].iloc[rng.permutation(len(X_dev))[:5000]]
    b = X_test[feats].iloc[rng.permutation(len(X_test))[:5000]]
    both = pd.concat([a, b], ignore_index=True)
    lab = np.r_[np.zeros(len(a)), np.ones(len(b))]
    enc = pd.DataFrame(index=both.index)
    for c in feats:
        if c in roles.categorical or c in roles.text:
            enc[c] = both[c].astype(object).where(both[c].notna(), "__missing__").astype(str).astype("category").cat.codes
        else:
            enc[c] = _numeric_view(both[c])
    oof = np.zeros(len(enc))
    gains = np.zeros(len(feats))
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=seed).split(enc, lab):
        m = LGBMClassifier(n_estimators=100, num_leaves=15, random_state=seed, verbose=-1, n_jobs=1)
        m.fit(enc.iloc[tr], lab[tr])
        oof[va] = m.predict_proba(enc.iloc[va])[:, 1]
        gains += m.booster_.feature_importance("gain")
    auc = float(roc_auc_score(lab, oof))
    report.drift_auc = round(auc, 4)
    share = gains / gains.sum() if gains.sum() > 0 else gains
    order = np.argsort(-share)[:3]
    report.drift_top = [(feats[i], round(float(share[i]), 3)) for i in order if share[i] > 0]
    top = ", ".join(f"{c} ({s:.0%})" for c, s in report.drift_top)
    if auc >= 0.7:
        report.findings.append(Finding("warning", "drift", f"test rows differ clearly from training rows "
                                       f"(adversarial AUC {auc:.2f}); most different: {top}. CV may overestimate "
                                       "test performance", [c for c, _ in report.drift_top], auc))
    elif auc >= 0.6:
        report.findings.append(Finding("info", "drift", f"mild train/test difference (adversarial AUC {auc:.2f}); "
                                       f"most different: {top}", [c for c, _ in report.drift_top], auc))
    else:
        report.findings.append(Finding("info", "drift", f"test rows look like training rows (adversarial AUC "
                                       f"{auc:.2f})", [], auc))


# ----------------------------------------------------------------------------- entry points


def run_eda(store: RunStore, sample_rows: int = SAMPLE_ROWS) -> EDAReport:
    spec = store.spec
    dev = pd.read_parquet(store.shared_dir / "dev.parquet")
    if len(dev) > sample_rows:
        dev = dev.sample(sample_rows, random_state=spec.seed).reset_index(drop=True)
    y = dev.pop(TARGET_COL).to_numpy()
    X = dev[spec.roles.features()]
    report = EDAReport(n_rows=len(X), n_features=X.shape[1], task_type=spec.task_type)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _quality(X, y, spec.roles, report)
        _target(y, spec, report)
        _signal(X, y, spec, report)
        test = store.load_test()
        if test is not None and len(test) >= 50:
            _drift(X, test, spec.roles, spec.seed, report)
    save_eda(store, report)
    store.log({"event": "eda", "findings": len(report.findings), "drift_auc": report.drift_auc})
    return report


def save_eda(store: RunStore, report: EDAReport) -> None:
    (store.root / "eda.json").write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")


def load_eda(store: RunStore) -> Optional[EDAReport]:
    p = store.root / "eda.json"
    return EDAReport.from_dict(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else None
