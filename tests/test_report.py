import pandas as pd
import pytest

from dsagent.agent import Agent, AgentConfig
from dsagent.baselines import DUMMY, LIGHTGBM
from dsagent.evaluate import evaluate_cv, score_holdout
from dsagent.finalize import finalize
from dsagent.llm import LLMClient, ModelSpec
from dsagent.report import check_numbers, facts_json, gather, write_report

from .conftest import build_store, churn_frame
from .fakes import GOOD_LR, NO_BETTER, ScriptedBackend, reply


def _finished_run(tmp_path, local):
    df = churn_frame(n=600)
    test = df.drop(columns=["churn"]).iloc[:50].reset_index(drop=True)
    store = build_store(tmp_path, df.iloc[50:].reset_index(drop=True), "churn", test=test)
    evaluate_cv(store, DUMMY, local, label="baseline_dummy")
    r = evaluate_cv(store, LIGHTGBM, local, label="baseline_lightgbm")
    store.set_best(r, store.save_pipeline("baseline_lightgbm", LIGHTGBM))
    backend = ScriptedBackend([
        reply("Logistic regression <script>alert(1)</script>.", GOOD_LR),
        reply("Majority class.", NO_BETTER),
    ])
    llm = LLMClient([ModelSpec("groq", "m")], backends={"groq": backend}, sleep=lambda s: None)
    Agent(store, llm, local, AgentConfig(patience=1, plan=False), log=lambda m: None,
          allow_unsafe_local=True).run()
    return store


def _llm(*replies):
    return LLMClient([ModelSpec("groq", "m")], backends={"groq": ScriptedBackend(list(replies))},
                     sleep=lambda s: None)


def test_number_check():
    facts = {"cv": "0.8024", "holdout": "0.8100"}
    assert check_numbers("CV 0.8024, holdout 0.810 and 0.81, 480 rows", facts) == []
    assert check_numbers("CV rose to 0.8017", facts) == ["0.8017"]


def test_report_before_finalize(tmp_path, local):
    store = _finished_run(tmp_path, local)
    path, note = write_report(store)
    page = path.read_text(encoding="utf-8")
    assert "not scored" in page and "python -m dsagent finalize" in page
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page  # LLM text is escaped
    assert "baseline_lightgbm" in page and "Logistic regression" in page


def test_finalize_writes_everything_and_never_rescores(tmp_path, local):
    store = _finished_run(tmp_path, local)
    best, _ = store.get_best()
    r1 = finalize(store, local, None, log=lambda m: None)
    assert r1.holdout_new and r1.submission.exists() and r1.report.exists()
    assert r1.holdout["pipeline_label"] == best.label
    r2 = finalize(store, local, None, log=lambda m: None)
    assert not r2.holdout_new
    holdouts = [e for e in store.read_log() if e["event"] == "holdout" and e["status"] == "ok"]
    assert len(holdouts) == 1
    page = r2.report.read_text(encoding="utf-8")
    assert f"{r1.holdout['score']:.4f}" in page
    assert "scored 1 time(s)" in page
    for cid in pd.read_parquet(store.host_dir / "holdout.parquet")["customer_id"]:
        assert cid not in page  # no raw rows in the report


def test_llm_summary_accepted_only_with_real_numbers(tmp_path, local):
    store = _finished_run(tmp_path, local)
    finalize(store, local, None, log=lambda m: None)
    f = gather(store)
    real = f"{f.best.mean:.4f}"
    good = f"<summary>The final pipeline scores {real} in CV.</summary>"
    path, note = write_report(store, _llm(good))
    assert "every number checked" in note and good[9:-10] in path.read_text(encoding="utf-8")

    path, note = write_report(store, _llm("<summary>The final pipeline scores 0.9999 in CV.</summary>"))
    page = path.read_text(encoding="utf-8")
    assert "rejected" in note and "0.9999" not in page
    assert "Starting from baseline_lightgbm" in page  # fell back to the deterministic summary


def test_facts_contain_no_rows(tmp_path, local):
    store = _finished_run(tmp_path, local)
    text = str(facts_json(gather(store)))
    assert "C0" not in text and "reverted_ideas" in text and "kept_changes_in_order" in text


def test_mismatch_between_holdout_and_best_is_flagged(tmp_path, local):
    store = _finished_run(tmp_path, local)
    score_holdout(store, DUMMY, local, label="baseline_dummy", n_boot=50)
    res = finalize(store, local, None, log=lambda m: None)
    assert res.submission is None
    assert "mismatch" in res.report.read_text(encoding="utf-8")


def test_markdown_is_rendered_safely():
    from dsagent.report import md
    assert md("**CatBoost** with `cat_features` <script>x</script>") == (
        "<b>CatBoost</b> with <code>cat_features</code> &lt;script&gt;x&lt;/script&gt;")


def test_repairs_show_their_idea_and_p_values_are_reported(tmp_path, local):
    from .fakes import CRASHING
    df = churn_frame(n=600)
    store = build_store(tmp_path, df, "churn")
    r = evaluate_cv(store, DUMMY, local, label="baseline_dummy")
    store.set_best(r, store.save_pipeline("baseline_dummy", DUMMY))
    backend = ScriptedBackend([reply("**CatBoost** idea.", CRASHING), reply("Fill NaN first.", GOOD_LR),
                               reply("Majority.", NO_BETTER)])
    llm = LLMClient([ModelSpec("groq", "m")], backends={"groq": backend}, sleep=lambda s: None)
    Agent(store, llm, local, AgentConfig(patience=1, plan=False), log=lambda m: None, allow_unsafe_local=True).run()
    page = write_report(store)[0].read_text(encoding="utf-8")
    assert "fix of 1.0:</span> <b>CatBoost</b> idea." in page and "fix: Fill NaN first." in page
    assert "<th>p</th>" in page and "significant improvement; better on 10/10 folds" in page
    kept = facts_json(gather(store))["kept_changes_in_order"]
    assert kept[0]["change"] == "**CatBoost** idea." and float(kept[0]["p_value"]) < 0.1


def test_summary_call_is_counted_in_llm_usage(tmp_path, local):
    store = _finished_run(tmp_path, local)
    before = len([c for c in store.rows("llm_calls") if c["provider"]])
    page = write_report(store, _llm("<summary>Fine.</summary>"))[0].read_text(encoding="utf-8")
    assert f"{before + 1} live calls" in page


def test_model_findings_are_labelled_unverified(tmp_path, local):
    store = _finished_run(tmp_path, local)
    store.update_state(plan={"findings": ["x is **skewed**"], "ideas": ["try y"], "provider": "groq", "model": "m"})
    page = write_report(store)[0].read_text(encoding="utf-8")
    assert "not verified against the data" in page and "x is <b>skewed</b>" in page
