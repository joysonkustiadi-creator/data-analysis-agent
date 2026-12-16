"""Data Analysis Agent: replay app.

Replays finished agent runs from exported bundles (python -m dsagent export ...). It reads
JSON and HTML only: no LLM calls, no code execution, no data rows, so it is safe to host
publicly. Run it with:

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

DEMO_DIR = Path(os.environ.get("DSAGENT_DEMO_DIR", Path(__file__).resolve().parent.parent / "demo_runs"))
REPO_URL = "https://github.com/joysonkustiadi-creator/data-analysis-agent"

# Same colours as the HTML report: one accent for kept / best, neutral grey for the rest.
ACCENT, NEUTRAL, MUTED = "#257de0", "#9c9c9c", "#666666"
DECISION_LABEL = {"keep": "kept", "revert": "reverted", "failed": "crashed", "rejected": "not run"}

st.set_page_config(page_title="Data Analysis Agent: replay", page_icon="📊", layout="wide")


# ----------------------------------------------------------------------------- data


@st.cache_data
def load_index(demo_dir: str) -> list[dict]:
    path = Path(demo_dir) / "index.json"
    return json.loads(path.read_text(encoding="utf-8"))["runs"] if path.exists() else []


@st.cache_data
def load_replay(demo_dir: str, run_id: str) -> dict:
    return json.loads((Path(demo_dir) / run_id / "replay.json").read_text(encoding="utf-8"))


@st.cache_data
def load_report(demo_dir: str, run_id: str) -> Optional[str]:
    path = Path(demo_dir) / run_id / "report.html"
    return path.read_text(encoding="utf-8") if path.exists() else None


def f4(x: Optional[float]) -> str:
    return "-" if x is None else f"{x:.4f}"


def signed(x: Optional[float]) -> str:
    return "-" if x is None else ("0.0000" if abs(x) < 5e-5 else f"{x:+.4f}")


def delta_args(diff: Optional[float], higher_better: bool, suffix: str = "") -> dict:
    """st.metric delta for a plain difference (candidate minus reference)."""
    if diff is None:
        return {}
    if abs(diff) < 5e-5:
        return {"delta": "no change" + suffix, "delta_color": "off"}
    return {"delta": f"{diff:+.4f}{suffix}", "delta_color": "normal" if higher_better else "inverse"}


def run_label(e: dict) -> str:
    b = e.get("benchmark")
    return f"{b['dataset']} · run {b['run']}" if b else e["title"]


def step_label(s: dict) -> str:
    return f"{s['iteration']}.{s['attempt']}"


# ----------------------------------------------------------------------------- benchmark overview


def benchmark_table(index: list[dict]) -> pd.DataFrame:
    rows = []
    by_ds: dict[str, list[dict]] = {}
    for e in index:
        if e.get("benchmark") and e["benchmark"].get("test") is not None:
            by_ds.setdefault(e["benchmark"]["dataset"], []).append(e)
    for ds, runs in sorted(by_ds.items()):
        b = runs[0]["benchmark"].get("baselines_test") or {}
        sign = 1 if runs[0]["higher_better"] else -1
        tests = [r["benchmark"]["test"] for r in runs]
        mean = sum(tests) / len(tests)
        rows.append({
            "Dataset": ds, "Task": runs[0]["task_type"], "Metric": runs[0]["metric"],
            "Dummy": b.get("dummy"), "Default LightGBM": b.get("lightgbm"), "FLAML (120 s)": b.get("flaml"),
            "Agent (mean)": mean, "Runs": len(runs),
            "Agent − LightGBM": sign * (mean - b["lightgbm"]) if b.get("lightgbm") is not None else None,
            "Agent − FLAML": sign * (mean - b["flaml"]) if b.get("flaml") is not None else None,
        })
    return pd.DataFrame(rows)


def gap_chart(df: pd.DataFrame, column: str, title: str) -> alt.Chart:
    data = df[["Dataset", "Metric", column]].rename(columns={column: "gap"}).dropna()
    bars = alt.Chart(data).mark_bar(color=ACCENT, cornerRadius=3).encode(
        y=alt.Y("Dataset:N", sort=list(data["Dataset"]), title=None, scale=alt.Scale(paddingInner=0.35)),
        x=alt.X("gap:Q", title="← agent worse · agent better →", axis=alt.Axis(format="+.3f", tickCount=5)),
        tooltip=["Dataset", "Metric", alt.Tooltip("gap:Q", format="+.4f", title=column)],
    )
    zero = alt.Chart(pd.DataFrame({"gap": [0.0]})).mark_rule(color=MUTED, strokeWidth=1).encode(x="gap:Q")
    return alt.layer(bars, zero).properties(title=title, height=alt.Step(30))


def view_benchmark(index: list[dict]) -> None:
    st.title("Benchmark: the agent against simple and strong baselines")
    st.markdown(
        "Six public OpenML datasets, each split once into training rows and a hidden test set. "
        "Every method trains on the same rows and is scored on the same hidden test set. The agent "
        "ran twice per dataset (budget: 8 evaluations, patience 4) on free LLM tiers. "
        "For RMSE the differences are flipped, so **positive always means the agent did better**."
    )
    df = benchmark_table(index)
    if df.empty:
        st.info("No benchmark runs in this bundle.")
        return
    lgbm = df["Agent − LightGBM"].dropna()
    flaml = df["Agent − FLAML"].dropna()
    tally = lambda d: f"{(d > 0.002).sum()} / {(d.abs() <= 0.002).sum()} / {(d < -0.002).sum()}"
    c1, c2, c3 = st.columns(3)
    c1.metric("vs default LightGBM (better / tied / worse)", tally(lgbm))
    c2.metric("vs FLAML, AutoML in 120 s (better / tied / worse)", tally(flaml))
    c3.metric("Agent runs", f"{int(df['Runs'].sum())} on {len(df)} datasets")

    fmt = {c: "{:.4f}" for c in ("Dummy", "Default LightGBM", "FLAML (120 s)", "Agent (mean)")}
    fmt.update({"Agent − LightGBM": signed, "Agent − FLAML": signed})
    st.dataframe(df.style.format(fmt, na_rep="-"), hide_index=True, use_container_width=True)

    left, right = st.columns(2)
    left.altair_chart(gap_chart(df, "Agent − LightGBM", "Agent minus default LightGBM"), use_container_width=True)
    right.altair_chart(gap_chart(df, "Agent − FLAML", "Agent minus FLAML"), use_container_width=True)
    st.caption("Test sets have 212 to 1,351 rows, so differences below about 0.01 are within noise. "
               "Differences within ±0.002 count as ties.")

    st.subheader("Every run")
    runs = []
    for e in index:
        b = e.get("benchmark") or {}
        runs.append({"Run": run_label(e), "Metric": e["metric"], "Start CV": e["start"], "Final CV": e["final_cv"],
                     "Holdout": e["holdout"], "Hidden test": b.get("test"),
                     "Kept / evaluated": f"{e['kept']} / {e['evaluated']}", "Final pipeline": e["final_label"],
                     "Agent version": b.get("agent_version")})
    st.dataframe(pd.DataFrame(runs).style.format(
        {"Start CV": "{:.4f}", "Final CV": "{:.4f}", "Holdout": "{:.4f}", "Hidden test": "{:.4f}"}, na_rep="-"),
        hide_index=True, use_container_width=True)
    st.caption("Pick a run in the sidebar to replay it step by step.")


# ----------------------------------------------------------------------------- one run


def steps_frame(r: dict, upto: int) -> pd.DataFrame:
    rows = []
    for i, s in enumerate(r["steps"][:upto], 1):
        y = s["mean"] if s["mean"] is not None else s["best_before"]
        raw = s["mean"] - s["best_before"] if s["mean"] is not None and s["best_before"] is not None else None
        rows.append({"step": i, "label": step_label(s), "score": y, "result": DECISION_LABEL.get(s["decision"], s["decision"]),
                     "idea": (s["idea"] or s["hypothesis"])[:140], "p": s["p_value"], "delta": raw,
                     "reason": (s["reason"] or "")[:160]})
    df = pd.DataFrame(rows)
    for c in ("score", "p", "delta"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def best_line(r: dict, upto: int) -> pd.DataFrame:
    pts = [{"step": 0, "best": r["start"]["mean"]}]
    best = r["start"]["mean"]
    for i, s in enumerate(r["steps"][:upto], 1):
        if s["decision"] == "keep":
            best = s["mean"]
        pts.append({"step": i, "best": best})
    return pd.DataFrame(pts)


def y_domain(r: dict) -> tuple[list[float], int]:
    """A range around the best-so-far line, so one terrible candidate does not flatten the chart.
    Returns ([low, high], number of results outside it, which are drawn at the edge)."""
    best = best_line(r, len(r["steps"]))["best"].dropna().tolist()
    scores = [s["mean"] for s in r["steps"] if s["mean"] is not None]
    if not best:
        return [0.0, 1.0], 0
    spread = max(max(best) - min(best), 0.03 * abs(sum(best) / len(best)), 1e-3)
    lo, hi = min(best) - 4 * spread, max(best) + 4 * spread
    allv = best + scores
    low, high = max(lo, min(allv)), min(hi, max(allv))
    pad = (high - low) * 0.08 or spread
    return [low - pad, high + pad], sum(1 for v in scores if v < lo or v > hi)


def run_chart(r: dict, upto: int) -> alt.Chart:
    n = len(r["steps"])
    metric = r["task"]["metric"]
    domain, _ = y_domain(r)
    x = alt.X("step:Q", title="experiment", scale=alt.Scale(domain=[0, max(n, 1)]),
              axis=alt.Axis(tickMinStep=1, format="d"))
    y = alt.Y("best:Q", title=f"CV {metric}", scale=alt.Scale(domain=domain, clamp=True, zero=False))
    line = alt.Chart(best_line(r, upto)).mark_line(color=ACCENT, strokeWidth=2, interpolate="step-after").encode(
        x=x, y=y, tooltip=[alt.Tooltip("best:Q", format=".4f", title="best so far")])
    start = pd.DataFrame([{"step": 0, "best": r["start"]["mean"], "label": f"start: {r['start']['label']}"}])
    start_pt = alt.Chart(start).mark_point(filled=True, size=150, color=ACCENT, stroke="white", strokeWidth=1.5).encode(
        x=x, y=y, tooltip=["label", alt.Tooltip("best:Q", format=".4f", title="CV")])
    layers = [line, start_pt]
    df = steps_frame(r, upto)
    if not df.empty:
        tooltip = ["label", "result", "idea", alt.Tooltip("score:Q", format=".4f"),
                   alt.Tooltip("delta:Q", format="+.4f", title="difference vs best"), alt.Tooltip("p:Q", format=".3f"), "reason"]
        shown = df[df["result"].isin(["kept", "reverted", "crashed"])]
        domain = ["kept", "reverted", "crashed"]
        layers.append(alt.Chart(shown).mark_point(filled=True, size=150, stroke="white", strokeWidth=1.5).encode(
            x=x, y=alt.Y("score:Q", scale=alt.Scale(domain=domain, clamp=True, zero=False)),
            color=alt.Color("result:N", scale=alt.Scale(domain=domain, range=[ACCENT, NEUTRAL, MUTED]),
                            legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=0)),
            shape=alt.Shape("result:N", scale=alt.Scale(domain=domain, range=["circle", "circle", "cross"]),
                            legend=alt.Legend(title=None, orient="top", symbolStrokeWidth=0)),
            tooltip=tooltip))
    return alt.layer(*layers).properties(height=320)


def step_card(r: dict, k: int) -> None:
    s = r["steps"][k - 1]
    hb = r["task"]["higher_better"]
    head = f"**Experiment {step_label(s)}**"
    if s["plan_idea"]:
        head += f" · plan idea {s['plan_idea']}"
    if s["kind"] == "repair":
        head += " · repair of the previous attempt"
    st.markdown(head)
    st.markdown(f"> {s['hypothesis'] or s['idea']}")
    if s["rationale"]:
        st.caption(s["rationale"])
    verdict = DECISION_LABEL.get(s["decision"], s["decision"])
    if s["mean"] is not None:
        c1, c2, c3 = st.columns(3)
        raw = s["mean"] - s["best_before"] if s["best_before"] is not None else None
        c1.metric(f"CV {r['task']['metric']}", f4(s["mean"]), **delta_args(raw, hb),
                  help=f"Compared with {s['compared_with']} ({f4(s['best_before'])}) on the same folds.")
        c2.metric("p-value (corrected t-test)", "-" if s["p_value"] is None else f"{s['p_value']:.3f}",
                  help="Kept only if the mean improves AND p < 0.10.")
        c3.metric("Decision", verdict.upper())
    else:
        st.metric("Decision", verdict.upper())
    if s["reason"]:
        (st.success if s["decision"] == "keep" else st.warning if s["decision"] in ("failed", "rejected") else st.info)(
            s["reason"])
    with st.expander("What the code changed (diff against the pipeline it was compared with)"):
        if s["diff"]:
            st.code(s["diff"], language="diff")
        else:
            st.caption("No diff available.")
    with st.expander("Full candidate pipeline.py"):
        st.code(s["code"] or "", language="python")


def view_run(r: dict, demo_dir: str) -> None:
    task, b = r["task"], r.get("benchmark")
    title = f"{b['dataset']} · run {b['run']}" if b else r["title"]
    st.title(title)
    st.caption(f"{task['type']} prediction of `{task['target']}` · metric {task['metric']} "
               f"({'higher' if task['higher_better'] else 'lower'} is better) · {task['dev_rows']} dev rows, "
               f"CV {task['cv']} · {task['holdout_rows']} holdout rows locked away"
               + (f" · agent version {b['agent_version']}" if b else ""))

    hb = task["higher_better"]
    final, start, hold = r["final"], r["start"], r["holdout"]
    cols = st.columns(4 if b else 3)
    cols[0].metric(f"Start (CV, {start['label'].removeprefix('baseline_')})", f4(start["mean"]))
    cols[1].metric(f"Final (CV, {final['label']})", f4(final["mean"]), **delta_args(final["mean"] - start["mean"], hb))
    if hold:
        lo, hi = hold.get("ci95") or (None, None)
        cols[2].metric("Holdout (scored once)", f4(hold["score"]),
                       help=f"95% CI [{f4(lo)}, {f4(hi)}] on {hold['n_rows']} untouched rows")
    if b and b.get("test") is not None:
        lg = (b.get("baselines_test") or {}).get("lightgbm")
        cols[3].metric("Hidden test", f4(b["test"]), **(delta_args(b["test"] - lg, hb, " vs LightGBM") if lg else {}))

    n = len(r["steps"])
    st.subheader("Replay")
    if n == 0:
        st.info("This run evaluated no experiments.")
        k = 0
    else:
        k = st.slider("Step through the run", 0, n, n, help="0 = after the baselines and the plan, before any experiment")
    st.altair_chart(run_chart(r, k), use_container_width=True)
    _, outside = y_domain(r)
    if outside:
        st.caption(f"{outside} result{'s' if outside > 1 else ''} far outside the plotted range "
                   f"{'are' if outside > 1 else 'is'} drawn at the edge; hover for the real score.")
    if k == 0:
        st.markdown("**Before the first experiment:** baselines are scored, the data checks run and the LLM writes "
                    "its plan (see the *Plan* tab). Move the slider to replay each experiment.")
    else:
        step_card(r, k)

    tabs = st.tabs(["All experiments", "Plan", "Data checks", "Final pipeline", "Full report", "LLM usage"])
    with tabs[0]:
        df = steps_frame(r, n)
        if not df.empty:
            st.dataframe(df.drop(columns=["step"]).rename(columns={"label": "#", "score": "CV", "delta": "difference vs best"})
                         .style.format({"CV": "{:.4f}", "difference vs best": "{:+.4f}", "p": "{:.3f}"}, na_rep="-"),
                         hide_index=True, use_container_width=True)
    with tabs[1]:
        plan = r["plan"]
        st.caption(f"Written by {plan['model'] or 'the LLM'} after reading the data checks, before any experiment. "
                   + ("The experiments followed it in order. " if plan["followed_in_order"] else "")
                   + (f"The harness {plan['adjusted']}." if plan["adjusted"] else ""))
        if plan["findings"]:
            st.markdown("**The LLM's findings** (not verified against the data)")
            st.markdown("\n".join(f"- {x}" for x in plan["findings"]))
        if plan["ideas"]:
            st.markdown("**Ranked ideas**")
            st.markdown("\n".join(f"{i}. {x}" for i, x in enumerate(plan["ideas"], 1)))
    with tabs[2]:
        eda = r.get("eda")
        if eda:
            sev = {"critical": "🔴", "warning": "🟡", "info": "⚪"}
            st.markdown("\n".join(f"- {sev.get(x['severity'], '')} {x['message']}" for x in eda["findings"]))
            if eda.get("signal"):
                st.markdown(f"**Single-feature signal** ({eda.get('signal_name') or 'score'})")
                sig = pd.DataFrame(eda["signal"])
                st.altair_chart(alt.Chart(sig).mark_bar(color=ACCENT, cornerRadiusEnd=4, height=12).encode(
                    x=alt.X("score:Q", title=eda.get("signal_name") or "score"),
                    y=alt.Y("column:N", sort="-x", title=None),
                    tooltip=["column", "role", alt.Tooltip("score:Q", format=".4f")]).properties(
                    height=22 * len(sig) + 20), use_container_width=True)
        else:
            st.caption("No data checks recorded.")
    with tabs[3]:
        st.caption(f"{final['label']}: CV {f4(final['mean'])} ± {f4(final['std'])}")
        st.code(final["code"], language="python")
    with tabs[4]:
        html = load_report(demo_dir, r["id"])
        if html:
            st.download_button("Download report.html", html, file_name=f"{r['id']}-report.html", mime="text/html")
            components.html(html, height=1400, scrolling=True)
        else:
            st.caption("No report in this bundle.")
    with tabs[5]:
        llm = r["llm"]
        c1, c2, c3 = st.columns(3)
        c1.metric("LLM calls", llm["calls"], help=", ".join(f"{k}: {v}" for k, v in llm["by_purpose"].items()))
        c2.metric("Tokens", f"{llm['input_tokens'] + llm['output_tokens']:,}",
                  help=f"{llm['input_tokens']:,} in, {llm['output_tokens']:,} out")
        c3.metric("Failed calls (retried or fell back)", llm["errors"])
        st.caption("Models: " + (", ".join(llm["models"]) or "-"))


# ----------------------------------------------------------------------------- page


def main() -> None:
    demo_dir = str(DEMO_DIR)
    index = load_index(demo_dir)
    with st.sidebar:
        st.markdown("## 📊 Data Analysis Agent")
        st.caption("An LLM agent that runs ML experiments on a CSV, with an evaluation it cannot game. "
                   "This page replays recorded runs: no LLM calls and no code run here.")
        if not index:
            st.error(f"No exported runs found in {demo_dir}. Run `python -m dsagent export --bench bench`.")
            return
        bench_runs = [e for e in index if e.get("benchmark")]
        other = [e for e in index if not e.get("benchmark")]
        ordered = sorted(bench_runs, key=lambda e: (e["benchmark"]["dataset"], e["benchmark"]["run"])) + other
        options = ["overview"] + [e["id"] for e in ordered]
        labels = {"overview": "Benchmark overview", **{e["id"]: run_label(e) for e in ordered}}
        wanted = st.query_params.get("run", "overview")
        choice = st.radio("View", options, index=options.index(wanted) if wanted in options else 0,
                          format_func=lambda o: labels[o])
        st.query_params["run"] = choice
        st.divider()
        st.markdown(f"[Source code and README]({REPO_URL})")
        st.caption("Live runs (upload a CSV, watch the agent work) need Docker and API keys, "
                   "so they only run on your own machine.")
    if choice == "overview":
        view_benchmark(index)
    else:
        view_run(load_replay(demo_dir, choice), demo_dir)


main()
