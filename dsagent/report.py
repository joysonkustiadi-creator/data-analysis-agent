"""The final report: one self-contained HTML file (no external resources).

Sections: headline scores, summary, data and automatic findings, the LLM's plan,
every experiment (chart + table), the final model, how the scores were
protected, LLM usage, reproducibility and limitations.

The optional LLM summary is accepted only if every decimal number in it also
appears in the facts it was given, so it cannot invent results.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .eda import EDAReport, load_eda
from .evaluate import EvalResult
from .llm import LLMClient, LLMError
from .metrics import get_metric
from .store import RunStore

e = html.escape


def md(text: str) -> str:
    """Escape, then render the little markdown LLMs use: **bold** and `code`."""
    out = e(text or "")
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    return out

# ----------------------------------------------------------------------------- facts


@dataclass
class Facts:
    store: RunStore
    metric: str
    higher_better: bool
    baselines: list[dict]
    start: Optional[dict]
    best: Optional[EvalResult]
    best_code: str
    holdout: Optional[dict]
    iterations: list[dict]
    llm_calls: list[dict]
    eda: Optional[EDAReport]
    plan: dict
    state: dict
    submission: Optional[Path]

    @property
    def evaluated(self) -> list[dict]:
        return [r for r in self.iterations if r["decision"] in ("keep", "revert")]

    @property
    def ideas(self) -> int:
        return len({r["iteration"] for r in self.iterations})

    @property
    def kept(self) -> list[dict]:
        return [r for r in self.iterations if r["decision"] == "keep"]

    def holdout_consistent(self) -> Optional[bool]:
        h = self.holdout
        if not h or not h.get("ci95") or not self.best:
            return None
        lo, hi = h["ci95"]
        return lo <= self.best.mean <= hi


def gather(store: RunStore) -> Facts:
    state = store.state
    m = get_metric(store.spec.metric)
    log = store.read_log()
    baselines = {}
    for ev in log:
        if ev["event"] == "eval_cv" and str(ev.get("label", "")).startswith("baseline_") and ev["status"] == "ok":
            baselines[ev["label"]] = ev
    baselines_l = list(baselines.values())
    sign = 1 if m.greater_is_better else -1
    start = max(baselines_l, key=lambda b: sign * b["mean"]) if baselines_l else None
    best = store.get_best()
    sub = store.root / "submission.csv"
    return Facts(
        store=store, metric=m.name, higher_better=m.greater_is_better, baselines=baselines_l, start=start,
        best=best[0] if best else None, best_code=best[1].read_text(encoding="utf-8") if best else "",
        holdout=state.get("holdout_result"), iterations=store.rows("iterations"),
        llm_calls=store.rows("llm_calls"), eda=load_eda(store), plan=state.get("plan") or {},
        state=state, submission=sub if sub.exists() else None,
    )


def _idea_of(f: Facts, row: dict) -> str:
    """The idea a row tests: repairs inherit the idea of their first attempt."""
    if row["attempt"] and row["attempt"] > 0:
        first = next((r for r in f.iterations if r["iteration"] == row["iteration"] and r["attempt"] == 0), None)
        if first and first["hypothesis"]:
            return first["hypothesis"]
    return row["hypothesis"] or ""


def facts_json(f: Facts) -> dict[str, Any]:
    """Numbers the LLM summary may use, pre-formatted with 4 decimals."""
    r4 = lambda x: None if x is None else f"{x:.4f}"
    spec = f.store.spec
    return {
        "task": f"{spec.task_type} prediction of {spec.target!r}",
        "metric": f"{f.metric} ({'higher' if f.higher_better else 'lower'} is better)",
        "baselines_cv": {b["label"].removeprefix("baseline_"): r4(b["mean"]) for b in f.baselines},
        "start": {"pipeline": f.start["label"], "cv_mean": r4(f.start["mean"])} if f.start else None,
        "kept_changes_in_order": [
            {"change": _idea_of(f, r), "gain_vs_previous_best": r4(r["mean_delta"]),
             "p_value": r4(r.get("p_value")), "cv_after": r4(r["mean"])}
            for r in f.iterations if r["decision"] == "keep"],
        "reverted_ideas": [
            {"idea": _idea_of(f, r), "difference_vs_best": r4(r["mean_delta"]), "p_value": r4(r.get("p_value"))}
            for r in f.iterations if r["decision"] == "revert"],
        "total_gain_vs_start": r4(f.best.mean - f.start["mean"]) if f.best and f.start else None,
        "failed_attempts": sum(1 for r in f.iterations if r["decision"] in ("failed", "")),
        "final": {"pipeline": f.best.label, "cv_mean": r4(f.best.mean), "cv_std": r4(f.best.std)} if f.best else None,
        "holdout": ({"score": r4(f.holdout["score"]), "ci95_low": r4(f.holdout["ci95"][0]),
                     "ci95_high": r4(f.holdout["ci95"][1]), "rows": f.holdout["n_rows"]}
                    if f.holdout and f.holdout.get("ci95") else None),
        "key_data_findings": [x.message for x in f.eda.sorted_findings()[:6]] if f.eda else [],
    }


# ----------------------------------------------------------------------------- summary


def deterministic_summary(f: Facts) -> str:
    if not f.best:
        return "No pipeline has been evaluated yet."
    parts = []
    if f.start:
        parts.append(f"Starting from {f.start['label']} ({f.metric} {f.start['mean']:.4f} in "
                     f"cross-validation, {f.store.plan.describe()}), the agent evaluated "
                     f"{len(f.evaluated)} candidate pipelines from {f.ideas} ideas and kept {len(f.kept)}.")
        if f.kept:
            top = max(f.kept, key=lambda r: r["mean_delta"] or 0)
            parts.append(f"The largest gain came from: {_idea_of(f, top).rstrip('.')} "
                         f"({top['mean_delta']:+.4f}).")
    parts.append(f"The final pipeline, {f.best.label}, scores {f.best.mean:.4f} ± {f.best.std:.4f} in CV.")
    h = f.holdout
    if h and h.get("score") is not None:
        ci = f" (95% CI {h['ci95'][0]:.4f} to {h['ci95'][1]:.4f})" if h.get("ci95") else ""
        parts.append(f"On the untouched holdout of {h['n_rows']} rows it scores {h['score']:.4f}{ci}.")
        c = f.holdout_consistent()
        if c is True:
            parts.append("The CV score lies inside the holdout's confidence interval, so there is no sign of "
                         "overfitting to the validation folds.")
        elif c is False:
            parts.append("The CV score lies outside the holdout's confidence interval: treat the CV score with "
                         "caution (possible overfitting to the folds or train/holdout differences).")
    else:
        parts.append("The holdout has not been scored yet (run `python -m dsagent finalize`).")
    return " ".join(parts)


SUMMARY_SYSTEM = """You write the executive summary of an automated machine-learning report for a \
technical reader. Use ONLY the facts in the JSON you are given. Copy every number exactly as written \
in the facts; do not compute, round or invent numbers. Write 3 to 5 plain-English sentences (never \
use JSON field names such as cv_mean): what was predicted; which kept change contributed most \
(judge by gain_vs_previous_best, the largest first, and say when a gain was small); which ideas did \
not help; and how trustworthy the final holdout score is. Answer as <summary>...</summary>."""


def _allowed_numbers(obj: Any) -> set[str]:
    text = json.dumps(obj)
    out = set()
    for tok in re.findall(r"\d+\.\d+", text):
        v = float(tok)
        out |= {tok, f"{v:.2f}", f"{v:.3f}", f"{v:.4f}"}
    return out


def check_numbers(summary: str, facts: dict) -> list[str]:
    """Decimal numbers in the summary that do not appear in the facts."""
    allowed = _allowed_numbers(facts)
    return [tok for tok in re.findall(r"\d+\.\d+", summary) if tok not in allowed]


def llm_summary(f: Facts, llm: LLMClient) -> tuple[Optional[str], str]:
    """(summary or None, note). Rejects summaries with numbers not in the facts."""
    facts = facts_json(f)
    try:
        resp = llm.chat([{"role": "system", "content": SUMMARY_SYSTEM},
                         {"role": "user", "content": "FACTS:\n" + json.dumps(facts, indent=1)}],
                        purpose="summary", max_tokens=1500)
    except LLMError as ex:
        return None, f"LLM summary unavailable ({str(ex)[:120]})"
    f.store.insert("llm_calls", purpose="summary", provider=resp.provider, model=resp.model,
                   cache_key=resp.key, cached=int(resp.cached), input_tokens=resp.input_tokens,
                   output_tokens=resp.output_tokens, latency_s=round(resp.latency_s, 2))
    m = re.search(r"<summary>\s*(.*?)\s*</summary>", resp.text, re.S | re.I)
    text = " ".join((m.group(1) if m else resp.text).split())
    bad = check_numbers(text, facts)
    if bad:
        f.store.log({"event": "summary_rejected", "numbers": bad[:10], "provider": resp.provider})
        return None, ("LLM summary rejected: it contained numbers that are not in the run data; "
                      "this summary was generated from the data instead")
    if not text:
        return None, "LLM summary was empty; this summary was generated from the data instead"
    return text, f"written by {resp.provider}:{resp.model} from the facts below; every number checked"


# ----------------------------------------------------------------------------- charts (inline SVG)


def _nice_range(lo: float, hi: float) -> tuple[float, float, list[float]]:
    """Padded axis range with 4-6 evenly spaced, round tick values."""
    import math

    if hi - lo < 1e-9:
        lo, hi = lo - 0.01, hi + 0.01
    pad = (hi - lo) * 0.15
    lo, hi = lo - pad, hi + pad
    raw = (hi - lo) / 6
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda c: abs(math.log(c / raw)))
    t = math.ceil(lo / step - 1e-9) * step
    ticks = []
    while t <= hi + 1e-12:
        ticks.append(round(t, 10))
        t += step
    return lo, hi, ticks


def experiments_svg(f: Facts) -> str:
    pts = [r for r in f.iterations if r["decision"] in ("keep", "revert")]
    failed = [r for r in f.iterations if r["decision"] not in ("keep", "revert")]
    if not pts or not f.start:
        return ""
    W, H, L, R, T, B = 760, 330, 64, 24, 30, 66
    seq = [r for r in f.iterations]  # x positions follow the order of attempts
    n = len(seq)
    xs = {r["id"]: L + (i + 0.5) * (W - L - R) / n for i, r in enumerate(seq)}
    vals = [r["mean"] for r in pts] + [f.start["mean"]]
    lo, hi, ticks = _nice_range(min(vals), max(vals))
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="CV score of every experiment">']
    step = ticks[1] - ticks[0] if len(ticks) > 1 else 0.01
    dec = 0 if step >= 1 else min(4, max(2, len(f"{step:.6f}".rstrip("0").split(".")[1])))
    for t in ticks:
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{y(t):.1f}" y2="{y(t):.1f}" class="grid"/>'
                   f'<text x="{L - 8}" y="{y(t) + 4:.1f}" class="tick" text-anchor="end">{t:.{dec}f}</text>')
    # starting point reference
    ys = y(f.start["mean"])
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{ys:.1f}" y2="{ys:.1f}" class="ref"/>'
               f'<text x="{L + 6}" y="{ys + 16:.1f}" class="tick">start: '
               f'{e(f.start["label"])} {f.start["mean"]:.4f}</text>')
    # best-so-far step line
    best = f.start["mean"]
    sign = 1 if f.higher_better else -1
    path = [f"M{L},{y(best):.1f}"]
    for r in seq:
        if r["decision"] == "keep" and sign * r["mean"] > sign * best:
            path.append(f"H{xs[r['id']]:.1f}V{y(r['mean']):.1f}")
            best = r["mean"]
    path.append(f"H{W - R}")
    out.append(f'<path d="{"".join(path)}" class="best"/>')
    for r in pts:
        tip = e(f"{r['iteration']}.{r['attempt']} {r['decision'].upper()} - {r['mean']:.4f}\n{r['hypothesis'] or ''}")
        cls = "kept" if r["decision"] == "keep" else "reverted"
        out.append(f'<g class="pt"><circle cx="{xs[r["id"]]:.1f}" cy="{y(r["mean"]):.1f}" r="12" class="hit">'
                   f'<title>{tip}</title></circle><circle cx="{xs[r["id"]]:.1f}" cy="{y(r["mean"]):.1f}" r="5" '
                   f'class="{cls}"><title>{tip}</title></circle></g>')
    yb = H - B + 14
    if n <= 30:  # label every attempt so points can be matched to the table
        for r in seq:
            out.append(f'<text x="{xs[r["id"]]:.1f}" y="{yb + 20}" class="tick" text-anchor="middle">'
                       f'{r["iteration"]}.{r["attempt"]}</text>')
    for r in failed:
        tip = e(f"{r['iteration']}.{r['attempt']} {(r['status'] or '').upper()} - not scored\n"
                f"{r['hypothesis'] or ''}\n{(r['reason'] or '')[:200]}")
        x = xs[r["id"]]
        out.append(f'<g class="pt"><title>{tip}</title><path d="M{x - 4:.1f},{yb - 4}l8,8m0,-8l-8,8" class="failed"/>'
                   f'<circle cx="{x:.1f}" cy="{yb}" r="10" class="hit"/></g>')
    out.append(f'<text x="{L}" y="{H - 6}" class="tick">attempts in order →  (× = failed or rejected, not scored)</text>')
    out.append(f'<text x="{L}" y="14" class="tick">CV {e(f.metric)} (mean over folds)</text></svg>')
    legend = ('<div class="legend"><span><i class="sw kept"></i>kept</span><span><i class="sw reverted"></i>'
              'reverted</span><span><i class="sw bestline"></i>best so far</span><span>× failed / rejected</span></div>')
    return legend + "".join(out)


def hbar_svg(items: list[tuple[str, float, str]], fmt: str = "{:.3f}", vmax: Optional[float] = None,
             vmin: float = 0.0, label: str = "") -> str:
    if not items:
        return ""
    W, row, L, R = 760, 24, 170, 70
    H = row * len(items) + 8
    vmax = vmax if vmax is not None else max(v for _, v, _ in items) or 1.0
    span = (vmax - vmin) or 1.0
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="{e(label)}">']
    for i, (name, v, tip) in enumerate(items):
        y0 = 4 + i * row
        w = max(2.0, (v - vmin) / span * (W - L - R))
        short = name if len(name) <= 24 else name[:23] + "…"
        out.append(f'<g class="pt"><title>{e(tip)}</title>'
                   f'<text x="{L - 8}" y="{y0 + 15}" class="tick" text-anchor="end">{e(short)}</text>'
                   f'<rect x="{L}" y="{y0 + 4}" width="{w:.1f}" height="{row - 9}" rx="4" class="bar"/>'
                   f'<text x="{L + w + 6:.1f}" y="{y0 + 15}" class="val">{e(fmt.format(v))}</text></g>')
    out.append("</svg>")
    return "".join(out)


def hist_svg(counts: list[int], edges: list[float]) -> str:
    W, H, L, B = 760, 200, 64, 34
    n = len(counts)
    cmax = max(counts) or 1
    bw = (W - L - 20) / n
    out = [f'<svg viewBox="0 0 {W} {H}" class="chart" role="img" aria-label="target distribution">']
    for i, c in enumerate(counts):
        h = c / cmax * (H - B - 12)
        x = L + i * bw
        out.append(f'<rect x="{x + 1:.1f}" y="{H - B - h:.1f}" width="{bw - 2:.1f}" height="{max(h, 0.5):.1f}" '
                   f'rx="2" class="bar"><title>{edges[i]:.4g} to {edges[i + 1]:.4g}: {c} rows</title></rect>')
    out.append(f'<text x="{L}" y="{H - 12}" class="tick">{edges[0]:.4g}</text>'
               f'<text x="{W - 20}" y="{H - 12}" class="tick" text-anchor="end">{edges[-1]:.4g}</text></svg>')
    return "".join(out)


# ----------------------------------------------------------------------------- HTML


CSS = """
:root{color-scheme:light;--bg:#ffffff;--panel:#f7f7f5;--text:#191919;--muted:#666666;--line:#e3e3e0;
--s1:#257de0;--neutral:#9c9c9c;--crit:#dc3c3d;--warn:#b07800;--good:#0a8a1f;--code:#f2f2ef}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--panel:#222222;--text:#efefef;
--muted:#9c9c9c;--line:#383838;--s1:#338ced;--neutral:#7a7a7a;--crit:#eb6263;--warn:#fbb315;--good:#0aac23;
--code:#262626}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 20px 64px}h1{font-size:26px;margin:0 0 4px}
h2{font-size:19px;margin:40px 0 12px;padding-top:8px;border-top:1px solid var(--line)}h3{font-size:15px;margin:20px 0 8px}
.sub{color:var(--muted);margin:0 0 20px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.tile{background:var(--panel);border-radius:10px;padding:14px 16px}.tile .k{color:var(--muted);font-size:13px}
.tile .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}.tile .d{color:var(--muted);font-size:13px}
.note{color:var(--muted);font-size:13px}.summary{background:var(--panel);border-radius:10px;padding:14px 16px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;white-space:nowrap}td.num{font-variant-numeric:tabular-nums;white-space:nowrap}td.hyp{width:44%}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:1px 7px;border-radius:9px;border:1px solid currentColor;white-space:nowrap}
.critical{color:var(--crit)}.warning{color:var(--warn)}.info{color:var(--muted)}.keep{color:var(--good)}
.revert{color:var(--muted)}.failed,.rejected{color:var(--crit)}
ul{padding-left:20px}li{margin:3px 0}pre{background:var(--code);padding:14px;border-radius:8px;overflow:auto;font-size:13px}
details summary{cursor:pointer;color:var(--s1)}.chart{width:100%;height:auto;display:block}
.chart .grid{stroke:var(--line);stroke-width:1}.chart .ref{stroke:var(--neutral);stroke-width:1.5;stroke-dasharray:5 4}
.chart .tick{fill:var(--muted);font-size:12px}.chart .val{fill:var(--text);font-size:12px;font-variant-numeric:tabular-nums}
.chart .bar{fill:var(--s1)}.chart .best{fill:none;stroke:var(--s1);stroke-width:2}
.chart .kept{fill:var(--s1);stroke:var(--bg);stroke-width:2}.chart .reverted{fill:var(--bg);stroke:var(--neutral);stroke-width:2}
.chart .failed{stroke:var(--crit);stroke-width:2;fill:none}.chart .hit{fill:transparent}
.chart .pt:hover .bar,.chart .pt:hover .kept{opacity:.8}
.legend{display:flex;gap:18px;font-size:13px;color:var(--muted);margin:4px 0 6px}.legend span{display:flex;align-items:center;gap:6px}
.sw{display:inline-block;width:11px;height:11px;border-radius:50%}.sw.kept{background:var(--s1)}
.sw.reverted{border:2px solid var(--neutral)}.sw.bestline{width:18px;height:0;border-top:2px solid var(--s1);border-radius:0}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px}@media (max-width:760px){.grid2{grid-template-columns:1fr}}
"""


def _tile(k: str, v: str, d: str = "") -> str:
    return f'<div class="tile"><div class="k">{e(k)}</div><div class="v">{e(v)}</div><div class="d">{e(d)}</div></div>'


def render(f: Facts, summary: Optional[str] = None, summary_note: str = "") -> str:
    spec = f.store.spec
    st = f.state
    plan = f.plan
    fmt = lambda v: "-" if v is None else f"{v:.4f}"
    h = f.holdout

    # --- headline
    tiles = []
    if f.start:
        tiles.append(_tile("Starting point (CV)", fmt(f.start["mean"]), f.start["label"]))
    if f.best:
        delta = (f.best.mean - f.start["mean"]) if f.start else None
        d = f"{f.best.label}" + (f", {delta:+.4f} vs start" if delta is not None else "")
        tiles.append(_tile(f"Final pipeline (CV {f.metric})", f"{f.best.mean:.4f}", d))
    if h and h.get("score") is not None:
        ci = f"95% CI {h['ci95'][0]:.4f} to {h['ci95'][1]:.4f}" if h.get("ci95") else ""
        tiles.append(_tile(f"Holdout ({h['n_rows']} untouched rows)", f"{h['score']:.4f}", ci))
    else:
        tiles.append(_tile("Holdout", "not scored", "run: python -m dsagent finalize"))
    tiles.append(_tile("Experiments", f"{len(f.evaluated)} scored", f"{f.ideas} ideas, {len(f.kept)} kept"))

    verdict = ""
    c = f.holdout_consistent()
    if c is True:
        verdict = '<p class="note"><span class="badge keep">consistent</span> CV score is inside the holdout\'s 95% interval.</p>'
    elif c is False:
        verdict = ('<p class="note"><span class="badge warning">check</span> CV score is outside the holdout\'s 95% '
                   'interval; treat CV with caution.</p>')
    if h and f.best and h.get("pipeline_label") and h["pipeline_label"] != f.best.label:
        verdict += (f'<p class="note"><span class="badge warning">mismatch</span> the holdout was scored for '
                    f'{e(h["pipeline_label"])}, but the current best is {e(f.best.label)}.</p>')

    # --- data
    roles = spec.roles
    n_dev, n_hold = len(f.store.plan.dev_idx), len(f.store.plan.holdout_idx)
    test = f.store.load_test()
    overview = [
        ("Task", f"{spec.task_type} ({'classes: ' + ', '.join(map(str, spec.class_labels)) if spec.class_labels else 'regression'})"),
        ("Metric", f"{f.metric} ({'higher' if f.higher_better else 'lower'} is better)"),
        ("Rows", f"{n_dev} dev (cross-validated) + {n_hold} holdout" + (f" + {len(test)} unlabelled test" if test is not None else "")),
        ("Split", f"{spec.split_strategy}, {f.store.plan.describe()}, seed {spec.seed}"),
        ("Features", f"{len(roles.numeric)} numeric, {len(roles.categorical)} categorical, {len(roles.datetime)} date, "
                     f"{len(roles.text)} text; ignored: {', '.join(roles.id + roles.constant) or 'none'}"),
    ]
    data_html = "<table>" + "".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in overview) + "</table>"
    warns = st.get("intake_warnings") or []
    if warns:
        data_html += "<h3>Intake notes</h3><ul>" + "".join(f"<li>{e(w)}</li>" for w in warns) + "</ul>"
    if f.eda:
        data_html += "<h3>Automatic data checks</h3><ul>" + "".join(
            f'<li><span class="badge {e(x.severity)}">{e(x.severity)}</span> {e(x.message)}</li>'
            for x in f.eda.sorted_findings()) + "</ul>"
        sig = [(s["column"], s["score"], f"{s['column']} ({s['role']}): {s['score']:.4f}") for s in f.eda.signal[:15]]
        floor = 0.5 if spec.task_type == "binary" else 0.0
        top = 1.0
        data_html += (f"<h3>Single-feature signal</h3><p class='note'>{e(f.eda.signal_name)} of each feature on its own"
                      f"{' (0.5 = no signal)' if floor else ''}. Interactions are not captured.</p>"
                      + hbar_svg(sig, "{:.3f}", vmax=top, vmin=floor, label="single-feature signal"))
        tgt = f.eda.target
        if "counts" in tgt:
            tot = sum(tgt["counts"]) or 1
            items = [(lab, c / tot, f"{lab}: {c} rows ({c / tot:.1%})") for lab, c in zip(tgt["labels"], tgt["counts"])]
            data_html += "<h3>Target distribution (dev rows)</h3>" + hbar_svg(items, "{:.1%}", vmax=1.0, label="classes")
        elif "hist" in tgt:
            data_html += "<h3>Target distribution (dev rows)</h3>" + hist_svg(tgt["hist"], tgt["edges"])
        if f.eda.missing:
            items = [(c, v, f"{c}: {v:.1%} missing") for c, v in f.eda.missing[:15]]
            data_html += "<h3>Missing values</h3>" + hbar_svg(items, "{:.1%}", vmax=1.0, label="missing share")

    # --- plan
    plan_html = ""
    if plan.get("ideas"):
        plan_html = (f"<h2>Analysis and plan</h2><p class='note'>Written by {e(plan.get('provider', ''))}:"
                     f"{e(plan.get('model', ''))} after reading the data checks, before any experiment. "
                     "This is the model's reading of the checks: it was not verified against the data, so "
                     "rely on the automatic checks above where the two differ.</p>")
        if plan.get("findings"):
            plan_html += "<h3>The model's findings</h3><ul>" + "".join(f"<li>{md(x)}</li>" for x in plan["findings"]) + "</ul>"
        plan_html += ("<h3>Ranked ideas</h3><p class='note'>The experiments worked through these in order. "
                      + (f"The harness {e(plan['adjusted'])}, so that a model other than a tree ensemble "
                         "is tested early. " if plan.get("adjusted") else "")
                      + "</p><ol>" + "".join(f"<li>{md(x)}</li>" for x in plan["ideas"]) + "</ol>")

    # --- experiments
    rows = []
    for b in f.baselines:
        rows.append(f"<tr><td>{e(b['label'])}</td><td>baseline</td><td class='num'>{b['mean']:.4f} ± {b['std']:.4f}</td>"
                    f"<td></td><td></td><td class='keep'>{'start' if f.start and b['label'] == f.start['label'] else ''}</td></tr>")
    for r in f.iterations:
        tag = f"{r['iteration']}.{r['attempt']}"
        score = f"{r['mean']:.4f} ± {r['std']:.4f}" if r["mean"] is not None else "-"
        dec = r["decision"] or r["status"] or ""
        delta = f"{r['mean_delta']:+.4f}" if r["mean_delta"] is not None else ""
        pval = f"{r['p_value']:.3f}" if r.get("p_value") is not None else ""
        if r["attempt"]:
            hyp = (f"<span class='note'>fix of {r['iteration']}.0:</span> {md(_idea_of(f, r))}"
                   f"<div class='note'>fix: {md(r['hypothesis'] or '')}</div>")
        else:
            hyp = md(r["hypothesis"] or "")
        why = f"<div class='note'>{md(r['rationale'])}</div>" if r["rationale"] else ""
        text = r["reason"] or ""
        if r["decision"] in ("keep", "revert") and r.get("p_value") is not None:
            folds = re.search(r"better on \d+/\d+ folds", text)
            text = text.split(" (")[0] + (f"; {folds.group(0)}" if folds else "")
        reason = f"<div class='note'>{e(text if len(text) <= 140 else text[:139] + '…')}</div>"
        rows.append(f"<tr><td>{tag}</td><td class='hyp'>{hyp}{why}</td><td class='num'>{score}</td><td class='num'>{delta}</td>"
                    f"<td class='num'>{pval}</td><td><span class='{e(dec)}'>{e(dec.upper())}</span>{reason}</td></tr>")
    exp_html = (experiments_svg(f) + "<table><tr><th>#</th><th>Hypothesis</th><th>CV mean ± std</th>"
                "<th>Δ vs best</th><th>p</th><th>Decision</th></tr>" + "".join(rows) + "</table>"
                + f"<p class='note'>p: one-sided corrected paired t-test across the {e(f.store.plan.describe())} "
                  f"(Nadeau &amp; Bengio); a change is kept only if it improves the mean and p is below the "
                  f"threshold.</p>")

    # --- final model
    final_html = ""
    if f.best:
        folds = "  ".join(f"{x:.4f}" for x in f.best.fold_scores)
        final_html = (f"<h2>Final model</h2><p><b>{e(f.best.label)}</b>: CV {f.best.mean:.4f} ± {f.best.std:.4f} "
                      f"(folds: {e(folds)})</p>"
                      + (f"<p>Submission: <code>{e(f.submission.name)}</code> "
                         f"(refit on all {n_dev + n_hold} labelled rows after the holdout was scored).</p>" if f.submission else "")
                      + f"<details><summary>pipeline.py</summary><pre><code>{e(f.best_code)}</code></pre></details>")

    # --- protection, LLM usage, reproducibility
    n_hold_events = sum(1 for ev in f.store.read_log() if ev["event"] == "holdout" and ev.get("status") == "ok")
    executor = f.best.executor if f.best else "?"
    protect = [
        f"The holdout ({n_hold} rows) was carved off before any modelling; its labels never entered a sandbox. "
        f"It was scored {n_hold_events} time(s).",
        f"All candidates were compared on the same fixed folds ({e(f.store.plan.describe())}, {spec.split_strategy} "
        "split); a change was kept only if it improved the mean and a corrected paired t-test across the folds "
        "was significant, so noise-level gains were reverted.",
        f"Pipelines ran in the '{e(executor)}' executor"
        + (" (Docker: no network, read-only filesystem, CPU/RAM limits)" if executor == "docker" else "")
        + "; scores were computed outside the sandbox from the harness's own label copy.",
        "The LLM saw only column names and aggregate statistics of the dev rows, never individual rows.",
    ]
    live = [c for c in f.llm_calls if c["provider"] and not c["cached"]]
    cached = [c for c in f.llm_calls if c["cached"]]
    errors = [c for c in f.llm_calls if c["error"]]
    toks = sum((c["input_tokens"] or 0) + (c["output_tokens"] or 0) for c in live)
    models = sorted({f"{c['provider']}:{c['model']}" for c in f.llm_calls if c["provider"]})
    llm_html = (f"<p>{len(live)} live calls ({toks:,} tokens), {len(cached)} replayed from cache, "
                f"{len(errors)} provider errors. Models: {e(', '.join(models) or 'none')}.</p>")
    versions = st.get("sandbox_versions") or {}
    repro = (f"<p class='note'>Sandbox libraries: {e(', '.join(f'{k} {v}' for k, v in sorted(versions.items())) or 'unknown')}. "
             f"Every LLM reply is cached; re-running the same data with <code>--cache-mode replay</code> reproduces "
             f"this run without API calls.</p>")

    # --- limitations
    lim = []
    if h and h.get("ci95"):
        width = h["ci95"][1] - h["ci95"][0]
        lim.append(f"The holdout has {h['n_rows']} rows, so its 95% interval is {width:.3f} wide; differences smaller "
                   "than that are not resolvable.")
    if f.eda:
        for x in f.eda.findings:
            if x.kind in ("leakage_suspect", "drift") and x.severity in ("critical", "warning"):
                lim.append(x.message[0].upper() + x.message[1:] + ".")
    if roles.datetime and spec.split_strategy == "random":
        lim.append("Date columns exist but the split was random; if rows are ordered in time, a time-based split "
                   "would give a more realistic estimate.")
    lim.append("The agent explores a handful of ideas on a free-tier LLM; it is not an exhaustive search.")

    summary_block = (f"<div class='summary'><p>{md(summary)}</p><p class='note'>{e(summary_note)}</p></div>" if summary
                     else f"<div class='summary'><p>{md(deterministic_summary(f))}</p>"
                          f"<p class='note'>{e(summary_note or 'generated from the run data')}</p></div>")
    when = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Data Analysis Agent report: {e(spec.target)}</title><style>{CSS}</style></head><body><main>
<h1>Predicting {e(spec.target)}</h1>
<p class="sub">Data Analysis Agent report · run {e(f.store.run_id)} · {e(when)}</p>
<div class="tiles">{''.join(tiles)}</div>{verdict}
<h2>Summary</h2>{summary_block}
<h2>Data</h2>{data_html}
{plan_html}
<h2>Experiments</h2>{exp_html}
{final_html}
<h2>How the scores were protected</h2><ul>{''.join(f'<li>{x}</li>' for x in protect)}</ul>
<h2>LLM usage</h2>{llm_html}
<h2>Reproducibility</h2>{repro}
<h2>Limitations</h2><ul>{''.join(f'<li>{e(x)}</li>' for x in lim)}</ul>
</main></body></html>"""


def write_report(store: RunStore, llm: Optional[LLMClient] = None, path: Optional[Path] = None) -> tuple[Path, str]:
    """Write report.html. Returns (path, note about the summary)."""
    f = gather(store)
    summary, note = (None, "")
    if llm is not None and f.best is not None:
        summary, note = llm_summary(f, llm)
        f.llm_calls = store.rows("llm_calls")  # include the summary call itself
    out = Path(path) if path else store.root / "report.html"
    out.write_text(render(f, summary, note), encoding="utf-8")
    store.log({"event": "report", "path": str(out), "summary": "llm" if summary else "deterministic"})
    return out, note
