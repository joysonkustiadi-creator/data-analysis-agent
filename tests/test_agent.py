"""The improve loop, driven by a scripted LLM (no network, no API keys)."""

import json

import pandas as pd
import pytest

from dsagent.agent import Agent, AgentConfig
from dsagent.baselines import DUMMY
from dsagent.evaluate import evaluate_cv
from dsagent.llm import LLMCache, LLMClient, ModelSpec

from .conftest import build_store, churn_frame
from .fakes import CRASHING, GOOD_LR, NO_BETTER, USES_OS, ExplodingBackend, ScriptedBackend, reply

CHAIN = [ModelSpec("mistral", "test-model")]


def _store_with_dummy_best(tmp_path, local, name="r"):
    """A run whose current best is the dummy model (AUC 0.5), so real models clearly win."""
    df = churn_frame(n=500)
    test = df.drop(columns=["churn"]).iloc[:40].reset_index(drop=True)
    store = build_store(tmp_path / name, df.iloc[40:].reset_index(drop=True), "churn", test=test)
    r = evaluate_cv(store, DUMMY, local, label="baseline_dummy")
    store.set_best(r, store.save_pipeline("baseline_dummy", DUMMY))
    return store


def _agent(store, local, backend, cache=None, mode="auto", **cfg):
    llm = LLMClient(CHAIN, cache=cache, mode=mode, backends={"mistral": backend}, sleep=lambda s: None)
    config = AgentConfig(**{"max_evals": 10, "patience": 2, "plan": False, **cfg})
    return Agent(store, llm, local, config, log=lambda m: None, allow_unsafe_local=True)


def test_requires_sandbox_for_llm_code(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    llm = LLMClient(CHAIN, backends={"mistral": ExplodingBackend()})
    with pytest.raises(ValueError, match="Docker sandbox"):
        Agent(store, llm, local)


def test_keeps_improvement_reverts_worse_and_stops_on_patience(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend([
        reply("Logistic regression with one-hot categories.", GOOD_LR),
        reply("Predict the majority class.", NO_BETTER),
        reply("Majority class again but written differently.", NO_BETTER + "\n# v2\n"),
    ])
    s = _agent(store, local, backend, patience=2).run()

    assert s.stop_reason == "patience"
    assert s.kept == 1 and s.evals_used == 3
    assert s.best_label == "iter1" and s.best_mean > 0.6 > s.start_mean
    rows = store.rows("iterations")
    assert [r["decision"] for r in rows] == ["keep", "revert", "revert"]
    assert (store.root / "pipelines" / "iter1.py").read_text().strip() == GOOD_LR.strip()
    best, path = store.get_best()
    assert best.label == "iter1" and path.name == "iter1.py"


def test_crash_is_repaired_with_traceback(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend([
        reply("Custom logistic regression.", CRASHING),
        reply("Custom logistic regression (fixed).", GOOD_LR),
        reply("Majority class.", NO_BETTER),
    ])
    s = _agent(store, local, backend, patience=1).run()
    rows = store.rows("iterations")
    assert [(r["iteration"], r["attempt"], r["decision"]) for r in rows] == [
        (1, 0, "failed"), (1, 1, "keep"), (2, 0, "revert")]
    repair_request = backend.calls[1][-1]["content"]
    assert "deliberate failure in fit" in repair_request and "fit:fold0" in repair_request
    assert backend.calls[1][-2]["role"] == "assistant"  # the model sees its own previous answer
    assert s.kept == 1


def test_rejected_answer_costs_no_evaluation(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend([
        reply("Read a helper file from disk.", USES_OS),
        reply("Logistic regression instead.", GOOD_LR),
        reply("Majority class.", NO_BETTER),
    ])
    s = _agent(store, local, backend, patience=1).run()
    rows = store.rows("iterations")
    assert rows[0]["status"] == "rejected" and rows[0]["eval_id"] is None
    assert "'os'" in backend.calls[1][-1]["content"]
    assert s.evals_used == 2  # the rejected answer was never run


def test_duplicate_code_is_not_evaluated_twice(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend([
        reply("Logistic regression.", GOOD_LR),
        reply("Logistic regression, again.", GOOD_LR),
        reply("Majority class.", NO_BETTER),
    ])
    s = _agent(store, local, backend, patience=1).run()
    rows = store.rows("iterations")
    assert rows[1]["status"] == "rejected" and "identical" in rows[1]["reason"]
    assert "already evaluated" in backend.calls[2][-1]["content"]
    assert s.evals_used == 2


def test_eval_budget_is_hard(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend(lambda msgs: reply("Same idea.", NO_BETTER + f"\n# {len(msgs)}\n"))
    s = _agent(store, local, backend, max_evals=2, patience=99).run()
    assert s.stop_reason == "max_evals" and s.evals_used == 2


def test_llm_outage_stops_cleanly(tmp_path, local):
    from dsagent.llm import FatalError
    store = _store_with_dummy_best(tmp_path, local)
    s = _agent(store, local, ScriptedBackend([FatalError("invalid api key")])).run()
    assert s.stop_reason == "llm_unavailable"
    assert any("invalid api key" in (c["error"] or "") for c in store.rows("llm_calls"))


def test_prompt_shows_history_and_never_holdout_or_test_rows(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend([
        reply("Logistic regression.", GOOD_LR),
        reply("Majority class.", NO_BETTER),
    ])
    _agent(store, local, backend, patience=1).run()
    second_prompt = backend.calls[1][1]["content"]
    assert "1. Logistic regression." in second_prompt and "KEEP" in second_prompt
    assert "Current best pipeline: iter1" in second_prompt

    everything = json.dumps(backend.calls)
    hold_ids = pd.read_parquet(store.host_dir / "holdout.parquet")["customer_id"]
    test_ids = store.load_test()["customer_id"]
    dev_ids = pd.read_parquet(store.shared_dir / "dev.parquet")["customer_id"]
    for cid in list(hold_ids) + list(test_ids) + list(dev_ids):
        assert cid not in everything  # no raw rows at all, only aggregates
    assert f"dev set): {len(store.plan.dev_idx)}" in everything


def test_baselines_run_automatically_when_missing(tmp_path, local):
    store = build_store(tmp_path, churn_frame(n=400), "churn")
    backend = ScriptedBackend([reply("Majority class.", NO_BETTER)])
    s = _agent(store, local, backend, patience=1).run()
    assert s.start_label == "baseline_lightgbm"
    assert "lightgbm:" in backend.calls[0][1]["content"]  # baselines shown to the model


def test_replay_reproduces_a_run_with_zero_live_calls(tmp_path, local):
    cache = LLMCache(tmp_path / "cache.sqlite")
    script = [reply("Logistic regression.", GOOD_LR), reply("Majority class.", NO_BETTER)]

    first = _store_with_dummy_best(tmp_path, local, "first")
    s1 = _agent(first, local, ScriptedBackend(list(script)), cache=cache, patience=1).run()

    second = _store_with_dummy_best(tmp_path, local, "second")
    agent = _agent(second, local, ExplodingBackend(), cache=cache, mode="replay", patience=1)
    s2 = agent.run()

    assert s2.stop_reason == s1.stop_reason == "patience"
    assert agent.llm.live_calls == 0
    strip = lambda rows: [(r["hypothesis"], r["decision"], round(r["mean"], 6)) for r in rows]
    assert strip(second.rows("iterations")) == strip(first.rows("iterations"))
    assert all(c["cached"] for c in second.rows("llm_calls"))


def test_resume_continues_numbering_and_avoids_repeats(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    _agent(store, local, ScriptedBackend([reply("Logistic regression.", GOOD_LR),
                                          reply("Majority.", NO_BETTER)]), patience=1).run()
    backend = ScriptedBackend([reply("Logistic regression again.", GOOD_LR), reply("Majority v2.", NO_BETTER + "#2\n")])
    _agent(store, local, backend, patience=1).run()
    rows = store.rows("iterations")
    assert rows[-2]["iteration"] == 3 and "identical" in rows[-2]["reason"]


def test_system_prompt_lists_sandbox_versions(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend([reply("Majority class.", NO_BETTER)])
    _agent(store, local, backend, patience=1).run()
    system = backend.calls[0][0]["content"]
    assert "scikit-learn" in system and "sparse_output" in system and "allow_writing_files=False" in system
    assert "ID columns are already removed" in system


PLAN_REPLY = """<findings>
- Contract type carries the strongest signal.
- signup_date has no signal on its own.
</findings>
<ideas>
1. Switch to logistic regression with one-hot categories, since the signal looks additive.
2. Regularize LightGBM more strongly
   because the data set is small.
3. Add class weights for the minority class.
</ideas>"""


def test_plan_is_made_once_and_shown_in_every_prompt(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend([PLAN_REPLY, reply("Logistic regression.", GOOD_LR), reply("Majority.", NO_BETTER)])
    s = _agent(store, local, backend, plan=True, patience=1).run()
    plan = store.state["plan"]
    assert plan["ideas"][1] == "Regularize LightGBM more strongly because the data set is small."
    assert len(plan["findings"]) == 2 and plan["provider"] == "mistral"
    plan_prompt = backend.calls[0][1]["content"]
    assert "Data findings" in plan_prompt and "## Baselines" in plan_prompt
    assert backend.calls[0][0]["content"].startswith("You are an expert machine-learning engineer planning")
    for call in backend.calls[1:]:
        user = call[1]["content"]
        assert "Your experiment plan" in user and "1. Switch to logistic regression" in user
        assert "Data findings (automatic checks" in user
    assert [c["purpose"] for c in store.rows("llm_calls")][0] == "plan"
    assert s.kept == 1

    # the loop works through the plan in order: the first proposal is told to implement idea 1
    assert "Implement idea 1 of your plan now" in backend.calls[1][1]["content"]
    assert "Implement idea 2 of your plan now" in backend.calls[2][1]["content"]
    assert store.state["plan_next"] == 2

    # a second run on the same store reuses the plan instead of asking again
    backend2 = ScriptedBackend([reply("Majority v2.", NO_BETTER + "#v2\n")])
    _agent(store, local, backend2, plan=True, patience=1).run()
    assert len(backend2.calls) == 1


def test_unusable_plan_does_not_stop_the_loop(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend(["I would try some things.", reply("Logistic regression.", GOOD_LR),
                               reply("Majority.", NO_BETTER)])
    s = _agent(store, local, backend, plan=True, patience=1).run()
    assert "plan" not in store.state or not store.state.get("plan")
    assert s.kept == 1 and "Your experiment plan" not in backend.calls[1][1]["content"]


def test_refuses_to_search_after_holdout_was_scored(tmp_path, local):
    from dsagent.evaluate import score_holdout
    store = _store_with_dummy_best(tmp_path, local)
    score_holdout(store, DUMMY, local, n_boot=50)
    s = _agent(store, local, ExplodingBackend()).run()
    assert s.stop_reason == "holdout_already_scored"


TREE_PLAN = """<findings>
- Small data.
</findings>
<ideas>
1. Replace LightGBM with CatBoost.
2. Regularize LightGBM more strongly.
3. Add class weights.
4. Try XGBoost.
</ideas>"""


def test_plan_without_a_non_tree_model_gets_one_early_and_free_choice_after(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    replies = [TREE_PLAN] + [reply(f"Idea {i}.", NO_BETTER + f"#{i}\n") for i in range(6)]
    backend = ScriptedBackend(replies)
    _agent(store, local, backend, plan=True, patience=6, max_evals=6).run()
    plan = store.state["plan"]
    assert len(plan["ideas"]) == 5 and plan["ideas"][2].startswith("(added by the harness)")
    assert "added a linear-model idea at position 3" in plan["adjusted"]
    proposes = [c[1]["content"] for c in backend.calls[1:]]
    assert "Implement idea 3 of your plan now:\n3. (added by the harness)" in proposes[2]
    assert "Implement idea 5 of your plan now" in proposes[4]
    assert proposes[5].endswith("Propose the next experiment.")


def test_follow_plan_can_be_switched_off(tmp_path, local):
    store = _store_with_dummy_best(tmp_path, local)
    backend = ScriptedBackend([PLAN_REPLY, reply("Majority.", NO_BETTER)])
    _agent(store, local, backend, plan=True, follow_plan=False, patience=1).run()
    assert backend.calls[1][1]["content"].endswith("Propose the next experiment.")


def test_token_counts_and_budget_are_per_run_with_a_shared_client(tmp_path, local):
    backend = ScriptedBackend([reply(f"Idea {i}.", NO_BETTER + f"#{i}\n") for i in range(4)])
    llm = LLMClient(CHAIN, backends={"mistral": backend}, sleep=lambda s: None)
    cfg = AgentConfig(max_evals=10, patience=2, plan=False)
    runs = []
    for k in range(2):
        store = _store_with_dummy_best(tmp_path / f"r{k}", local)
        runs.append(Agent(store, llm, local, cfg, log=lambda m: None, allow_unsafe_local=True).run())
    assert [r.llm_live_calls for r in runs] == [2, 2] and [r.llm_tokens for r in runs] == [300, 300]
    # a budget that one run fits in must not stop the second run
    store = _store_with_dummy_best(tmp_path / "r2", local)
    backend.replies += [reply("More.", NO_BETTER + "#x\n"), reply("More 2.", NO_BETTER + "#y\n")]
    tight = AgentConfig(max_evals=10, patience=2, plan=False, max_tokens=350)
    assert Agent(store, llm, local, tight, log=lambda m: None, allow_unsafe_local=True).run().stop_reason == "patience"
