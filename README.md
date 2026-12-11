# Data Analysis Agent

An LLM agent that takes a CSV and a target column, runs ML experiments the way a
data scientist would, and reports a score you can trust.

**Status (week 2):** the honest evaluation harness (week 1) plus the LLM improve loop
(week 2), running on free-tier LLMs.

```
train.csv ─► intake ─► split & lock ─► baselines ─┐
                          │                       ▼
                          │        ┌─► LLM proposes ONE change (hypothesis + pipeline.py)
                          │        │        │ static check (rejects cost no evaluation)
                          │        │        ▼
                          │        │   sandboxed CV ─► host-side scoring ─► keep / revert
                          │        └────────────────────────────────────────────┘
                          └── holdout (labels never leave the host) ◄── best pipeline, scored ONCE
test.csv  ─────────────────────────────────────────────► refit on all rows ─► submission.csv
```

## Why this design

An agent that tunes against its own validation data will eventually report a fake
score. Here the agent never controls its own evaluation:

| Guarantee | How |
|---|---|
| No preprocessing leakage | The agent writes `build_pipeline(task)`, which returns an **unfitted** estimator. The harness fits it on each training fold, so scalers and encoders only ever see training rows. |
| Holdout stays honest | 20% of `train.csv` is carved off before any modelling. Its labels stay on the host, and it can be scored **once** per run (a second attempt is refused). |
| Scores can't be faked | The sandbox returns predictions only. Metrics are computed on the host, from the host's own copy of the labels. |
| Agent code is contained | The Docker sandbox runs with no network, a read-only filesystem, dropped capabilities, CPU/RAM/process limits and a non-root user, and is created fresh for every evaluation. |
| No lucky "improvements" | A change is kept only if it beats the current best on at least 4 of 5 folds **and** improves the mean (paired comparison on the same folds). |
| Secrets aren't inherited | Sandboxed code starts with a stripped environment, so API keys in your shell are not visible to it. |
| LLM code only runs sandboxed | The agent refuses to start with the local executor (tests opt in explicitly). |
| The LLM never sees rows | Prompts contain only aggregates computed on the dev rows; holdout and test rows never reach the LLM. |

Every row of this table has a test in `tests/` (see `tests/test_isolation.py`, `tests/test_docker.py` and `tests/test_agent.py`).

**Known gap (acceptable for v1):** inside one CV run, the candidate's code could in principle
read the validation labels of other folds, because the dev file holds them. The holdout score
and the CV-vs-holdout gap check catch this. One container per fold would close it completely
(planned stretch goal).

## Setup (Windows, Miniconda)

```powershell
cd "D:\PROJECT\PROJECT - AI Agent\Code"
conda create -n dsagent python=3.11 -y
conda activate dsagent
pip install -e ".[dev]"
python -m pytest -q
```

The Docker tests are skipped until the sandbox image exists.

### Docker sandbox (needed before any LLM-written code runs, i.e. week 2)

1. Install Docker Desktop (free for personal and educational use; it uses WSL 2).
2. Start Docker Desktop, then build the image once (this downloads about 1 GB):

   ```powershell
   docker build -t dsagent-sandbox:0.1 -f docker/Dockerfile.sandbox docker
   python -m dsagent check-docker
   python -m pytest -q tests/test_docker.py
   ```

By default the sandbox gets 2 CPUs and 4 GB of RAM. On an 8 GB laptop, use `--memory 2g`.

## Try it

```powershell
python scripts/make_demo_data.py
python -m dsagent init --train data/demo/train.csv --target churn --test data/demo/test.csv
```

`init` prints the run folder (e.g. `runs\20261211-113731-cd9834`). Then:

```powershell
$RUN = "runs\<the folder init printed>"
python -m dsagent baseline --run $RUN            # dummy + LightGBM; uses Docker
python -m dsagent baseline --run $RUN --executor local   # without Docker (trusted code only!)
python -m dsagent eval     --run $RUN --pipeline my_pipeline.py --executor local
python -m dsagent holdout  --run $RUN --executor local   # once per run
python -m dsagent predict  --run $RUN --executor local   # writes runs\...\submission.csv
python -m dsagent show     --run $RUN
```

On the demo data, the LightGBM baseline scores about 0.76 AUC in CV, 0.76 on the holdout
and 0.77 on the hidden test labels (`data/demo/test_labels.csv`). When the harness is honest,
those three numbers should agree.

## Run the agent (week 2)

1. Get free API keys: **Groq** (console.groq.com) and **Gemini** (aistudio.google.com,
   "Get API key"). Mistral is supported too, but its API now needs pay-as-you-go billing
   even on the free plan, so it is not part of the zero-cost setup.
2. Copy `.env.example` to `.env` and paste the keys. `.env` is git-ignored.
3. Check them:

   ```powershell
   python -m dsagent llm-check --list-models
   ```

4. Run the loop on a run folder (Docker must be running):

   ```powershell
   python -m dsagent agent --run $RUN                      # Groq first, Gemini as fallback
   python -m dsagent agent --run $RUN --llm gemini         # or pick one provider
   python -m dsagent show  --run $RUN                      # every experiment, kept or reverted
   python -m dsagent holdout --run $RUN                    # honest score of the final best
   ```

Each iteration the model sees the data profile, the current best pipeline with its fold
scores, and the full experiment history, then proposes ONE change. The harness checks the
code, runs it in the sandbox, and keeps it only if it wins on at least 4 of 5 folds and
improves the mean. Crashes are sent back with the traceback for up to 2 fixes.

| Option | Default | Meaning |
|---|---|---|
| `--llm` | `groq,gemini` | Provider chain; on rate limits or errors the next one is used. `provider:model` picks a model. |
| `--max-evals` | 10 | Sandbox evaluations of LLM code (fixes count too). |
| `--patience` | 3 | Stop after this many ideas in a row without improvement. |
| `--time-limit` | 30 | Minutes. |
| `--max-tokens` | 400000 | Live LLM tokens per run (cached replies are free). |
| `--cache-mode` | `auto` | `auto`: reuse identical requests. `replay`: never call a provider; reproduce a recorded run for free. `live`: always call. |

**Record and replay.** Every LLM reply is stored in `cache/llm_cache.sqlite`, keyed by the
exact request. Re-running the same data with `--cache-mode replay` reproduces the whole run,
decision for decision, with zero API calls. The tests and the public demo rely on this.

**Free tiers and privacy.** Free tiers are rate-limited (the client paces requests:
Groq about 30/min with an 8K tokens/minute cap, Gemini about 5/min) and providers may use free-tier prompts to improve their
models. Prompts contain only column names and aggregate statistics, but use public datasets
only.

On the demo data, a scripted three-step session (date features, regularized LightGBM,
logistic regression) went from 0.764 to 0.802 AUC in CV, with 0.810 on the holdout and
0.795 on the hidden test labels. The date-feature idea was correctly reverted: those dates
are noise in the demo generator.

### `init` options

| Option | Meaning |
|---|---|
| `--test`, `--sample-submission` | Optional. With a test file, `predict` writes `submission.csv`; a sample submission fixes its format. |
| `--task` | `binary`, `multiclass` or `regression` (guessed if omitted). |
| `--metric` | Binary: `roc_auc` (default), `log_loss`, `accuracy`, `balanced_accuracy`, `f1`. Multiclass: `roc_auc_ovr` (default), `log_loss`, `accuracy`, `balanced_accuracy`, `f1_macro`. Regression: `rmse` (default), `mae`, `r2`. |
| `--time-col` | Rows are ordered in time: the holdout is the latest period and every fold trains only on the past. |
| `--group-col` | Rows share an entity (e.g. a customer): no group appears on both sides of a split. |
| `--id-col` | ID column used in the submission (auto-detected when possible). |
| `--holdout-frac`, `--folds`, `--seed` | Default 0.2, 5, 42. |

For binary probability metrics, `submission.csv` holds the probability of the second class in
sorted order (`init` prints the class order; `yes` in the demo).

## The pipeline contract

This is the only thing the agent will write:

```python
def build_pipeline(task: dict):
    """Return an UNFITTED scikit-learn compatible estimator.
    All feature engineering must live inside it."""
```

`task` holds the task type, metric, `n_classes`, `seed` and the column lists by role
(`task["columns"]["numeric"]`, `["categorical"]`, `["datetime"]`, `["text"]`, `["id"]`).
See `dsagent/baselines.py` for examples. The target arrives encoded: classes as 0..K-1.

## Project layout

```
dsagent/
  intake.py          load + validate files, detect column roles, encode the target
  splits.py          holdout + CV folds (random / group / time)
  store.py           run folder layout: host/ (trusted) vs shared/ (may enter a sandbox)
  sandbox_runner.py  runs INSIDE the sandbox: fit per fold, write predictions only
  executors.py       DockerExecutor (sandbox) and LocalExecutor (trusted code only)
  evaluate.py        stage inputs, run sandbox, validate + score predictions on the host
  compare.py         paired keep/revert decision
  metrics.py         metric registry + bootstrap confidence intervals
  baselines.py       dummy and LightGBM pipelines
  llm.py             free-tier providers, fallback, pacing, record/replay cache
  profile.py         compact data profile for prompts (dev rows only, aggregates only)
  prompts.py         prompt templates
  proposal.py        parse LLM replies + static code checks
  agent.py           the improve loop and its budgets
  env.py             .env loader
  cli.py             command line interface
docker/              sandbox image definition (pinned library versions)
scripts/             demo data generator
tests/               82 tests (offline: scripted LLM + fake HTTP server); run with `python -m pytest -q`
```

A run folder looks like this:

```
runs/<run_id>/
  host/      task.json, split.json, dev_y, holdout (with labels), test, state.json
  shared/    dev.parquet, folds.json, public task.json    <- only this may enter a sandbox
  evals/<id>/in, out                                    <- fresh per evaluation
  pipelines/ saved pipeline files (baselines, every kept iteration)
  run.db     SQLite: events, LLM calls (tokens, latency, cache hits), agent iterations
```

## Roadmap

- [x] **Week 1:** harness (intake, split/lock, folds, Docker runner, host-side scoring, baselines, tests)
- [x] **Week 2:** LLM layer (free tiers via the OpenAI-compatible API, fallback, record/replay cache), improve loop, SQLite log
- [ ] **Week 3:** EDA bundle and ideas list, finalize stage, report
- [ ] **Week 4:** benchmark vs. dummy, default LightGBM and FLAML on OpenML datasets
- [ ] **Week 5:** Streamlit UI (live + replay), Hugging Face Space, demo video
