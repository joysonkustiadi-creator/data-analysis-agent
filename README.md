# Data Analysis Agent

An LLM agent that takes a CSV and a target column, runs ML experiments the way a
data scientist would, and reports a score you can trust.

**▶ [Live demo: replay the benchmark runs](https://data-analysis-agent-joypro.streamlit.app/)**
(step through every experiment, its p-value, decision and code diff; for example
[kc1, run 0](https://data-analysis-agent-joypro.streamlit.app/?run=kc1-run0), where a logistic
regression beats LightGBM). The app may take a moment to wake up if nobody has opened it recently.

**Status (week 4):** honest evaluation harness, automatic data checks, an LLM that plans
and then runs experiments on free-tier models, a self-contained HTML report, and a benchmark
on six public datasets. One command goes from a CSV to the report.

**Benchmark in one line:** on six OpenML datasets the agent's final model beat or tied default
LightGBM every time (5 better, 1 tie), but a 2-minute AutoML search (FLAML) still scored higher
on 5 of 6. Details, and what that means, are in [Benchmark](#benchmark).

```
train.csv ─► intake ─► split & lock ─► baselines ─► data checks (EDA) ─► LLM plan (ranked ideas)
                          │                                                   │
                          │        ┌─► LLM proposes ONE change (hypothesis + pipeline.py)
                          │        │        │ static check (rejects cost no evaluation)
                          │        │        ▼
                          │        │   sandboxed CV ─► host-side scoring ─► keep / revert
                          │        └────────────────────────────────────────────┘
                          └── holdout (labels never leave the host) ◄── best pipeline, scored ONCE
test.csv  ─────────────────────────────────────────────► refit on all rows ─► submission.csv
                                                                              report.html
```

### Result of a real run (demo churn data, Groq gpt-oss-120b, free tier, original keep rule)

| | CV AUC (5 folds) | Holdout AUC (480 untouched rows) | Hidden test AUC (600 rows) |
|---|---|---|---|
| Baseline: default LightGBM | 0.762 | 0.755 | 0.767 |
| After the agent: CatBoost + days since signup | 0.792 | 0.805 | 0.795 |

The model proposed four ideas; the harness kept one (better on 4 of 5 folds) and reverted
three, including one whose mean was higher but which won on only 2 of 5 folds (noise). All
three independent estimates rose by about 0.03, and the CV score lies inside the holdout's
95% interval: the gain is real, not overfitting to the folds.

### A weakness found in a real run, and fixed

A later run kept three changes under the original rule ("better on at least 4 of 5 folds").
The paired t-statistics of two of them were 0.24 and 0.47: noise. With 5 folds, a change that
does nothing still wins 4 of them about 19% of the time, so over 9 comparisons one or two
false "keeps" are expected. The rule was replaced and calibrated on the demo data:

| Keep rule | False keeps among 110 comparisons with no real difference (same model, different seeds) | Real gains kept (3 known) |
|---|---|---|
| Old: better on at least 4 of 5 folds | 12.7% | 3 of 3 |
| New: 2 x 5-fold CV, corrected paired t-test, p < 0.10 | 0.0% | 3 of 3 (p = 0.015, 0.003, 0.003) |


## Why this design

An agent that tunes against its own validation data will eventually report a fake
score. Here the agent never controls its own evaluation:

| Guarantee | How |
|---|---|
| No preprocessing leakage | The agent writes `build_pipeline(task)`, which returns an **unfitted** estimator. The harness fits it on each training fold, so scalers and encoders only ever see training rows. |
| Holdout stays honest | 20% of `train.csv` is carved off before any modelling. Its labels stay on the host, and it can be scored **once** per run (a second attempt is refused). |
| Scores can't be faked | The sandbox returns predictions only. Metrics are computed on the host, from the host's own copy of the labels. |
| Agent code is contained | The Docker sandbox runs with no network, a read-only filesystem, dropped capabilities, CPU/RAM/process limits and a non-root user, and is created fresh for every evaluation. |
| No lucky "improvements" | Every candidate is scored on the same 2 x 5 repeated folds. A change is kept only if it improves the mean **and** the corrected resampled paired t-test (Nadeau & Bengio, 2003) gives p < 0.10. The correction accounts for overlapping training sets, which make a plain t-test on CV folds too optimistic. |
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

## Quick start: CSV to report in one command

```powershell
python scripts/make_demo_data.py
python -m dsagent run --train data/demo/train.csv --target churn --test data/demo/test.csv
```

This creates a run, evaluates the baselines, runs the data checks, asks the LLM for a plan,
runs the improve loop, scores the holdout once, writes `submission.csv`, and finally prints
the path of `report.html` (open it in a browser). It needs Docker running and the API keys
from the LLM setup section below.

## Step by step

```powershell
python -m dsagent init --train data/demo/train.csv --target churn --test data/demo/test.csv
$RUN = (Get-ChildItem runs -Directory | Sort-Object Name | Select-Object -Last 1).FullName
python -m dsagent baseline --run $RUN            # dummy + LightGBM (optional: agent does it too)
python -m dsagent eda      --run $RUN            # automatic data checks (optional: agent does it too)
python -m dsagent agent    --run $RUN            # plan + improve loop
python -m dsagent show     --run $RUN            # every experiment, kept or reverted
python -m dsagent finalize --run $RUN            # holdout once + submission.csv + report.html
python -m dsagent report   --run $RUN            # rebuild the report (never re-scores the holdout)
```

Older building blocks still work: `eval --pipeline my_pipeline.py` scores your own pipeline
against the current best, `holdout` and `predict` do the finalize steps separately.
`--executor local` runs without Docker, for trusted code only (the agent refuses it).

## LLM setup and the agent loop

1. Get free API keys: **Groq** (console.groq.com) and **Gemini** (aistudio.google.com,
   "Get API key"). Mistral is supported too, but its API now needs pay-as-you-go billing
   even on the free plan, so it is not part of the zero-cost setup.
2. Copy `.env.example` to `.env` and paste the keys. `.env` is git-ignored.
3. Check them:

   ```powershell
   python -m dsagent llm-check --list-models
   ```

4. Set the Gemini fallback to a responsive model in `.env`: `DSAGENT_GEMINI_MODEL=gemini-3.5-flash`.

Before the loop, the automatic data checks run and the model writes a short analysis and a
ranked plan of ideas (one call). Each iteration it then sees the data profile, the data
findings, its plan, the current best pipeline with its fold scores, and the full experiment
history, and proposes ONE change. The harness checks the
code, runs it in the sandbox, and keeps it only if it improves the mean and the corrected
paired t-test across the repeated folds gives p < 0.10. Crashes are sent back with the traceback for up to 2 fixes.

| Option | Default | Meaning |
|---|---|---|
| `--llm` | `groq,gemini` | Provider chain; on rate limits or errors the next one is used. `provider:model` picks a model. |
| `--max-evals` | 10 | Sandbox evaluations of LLM code (fixes count too). |
| `--alpha` | 0.10 | Keep threshold for the corrected paired t-test (lower = stricter). |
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

After the holdout of a run has been scored, the agent refuses to search further on that run:
more search followed by another holdout look would make the holdout dishonest. Start a new
run instead.

## Data checks (EDA)

Computed on the dev rows only (plus unlabelled test features for drift), deterministic, and
shown to the LLM as aggregates:

| Check | What it flags |
|---|---|
| Quality | missing values, near-constant columns, duplicate rows and duplicates with conflicting labels, high-cardinality categories, strong skew, extreme outliers, almost collinear pairs |
| Target | class imbalance, skewed positive regression targets |
| Signal | single-feature strength (univariate AUC, \|Spearman\|, or normalized mutual information); categories are scored out-of-fold so high cardinality cannot fake signal |
| Leakage | a feature that predicts the target almost perfectly on its own (critical) |
| Drift | adversarial validation: if a model can tell dev rows from test rows, CV may overestimate test performance |

## The report

`report.html` is one self-contained file (no external resources, light and dark mode):
headline scores with a consistency verdict, a summary, the data checks with charts, the LLM's
analysis and plan, every experiment (chart and table, including failed attempts), the final
pipeline code, how the scores were protected, LLM usage, reproducibility details and
limitations. The summary may be written by the LLM, but it is accepted only if every decimal
number in it appears in the run data; otherwise a summary generated from the data is used.

### `init` options

| Option | Meaning |
|---|---|
| `--test`, `--sample-submission` | Optional. With a test file, `predict` writes `submission.csv`; a sample submission fixes its format. |
| `--task` | `binary`, `multiclass` or `regression` (guessed if omitted). |
| `--metric` | Binary: `roc_auc` (default), `log_loss`, `accuracy`, `balanced_accuracy`, `f1`. Multiclass: `roc_auc_ovr` (default), `log_loss`, `accuracy`, `balanced_accuracy`, `f1_macro`. Regression: `rmse` (default), `mae`, `r2`. |
| `--time-col` | Rows are ordered in time: the holdout is the latest period and every fold trains only on the past. |
| `--group-col` | Rows share an entity (e.g. a customer): no group appears on both sides of a split. |
| `--id-col` | ID column used in the submission (auto-detected when possible). |
| `--holdout-frac`, `--folds`, `--repeats`, `--seed` | Default 0.2, 5, 2, 42. Repeats apply to random and group splits; time splits use one. |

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

## Benchmark

How good is the agent, compared with a do-nothing model, default LightGBM and an AutoML tool
(FLAML)? Six public OpenML datasets were each split once: 75% to `train.csv`, 25% to a hidden
test set whose labels only the scorer reads. Every method gets the same `train.csv` and is
scored the same way on the hidden test set. The agent ran twice per dataset (seeds 42 and 43)
with a budget of 8 evaluations and patience 4, on free tiers (Groq gpt-oss-120b, Gemini as
fallback) and a laptop CPU.

### Results (agent version 2, hidden test set)

| Dataset | Task | Metric | Dummy | Default LightGBM | FLAML (120 s) | Agent, mean of 2 runs |
|---|---|---|---|---|---|---|
| abalone | regression | RMSE (lower is better) | 3.2438 | 2.2046 | **2.1421** | 2.2000 |
| cmc | 3 classes | ROC AUC (one-vs-rest) | 0.5000 | 0.7106 | **0.7523** | 0.7267 |
| credit-g | binary | ROC AUC | 0.5000 | 0.8114 | **0.8381** | 0.8182 |
| kc1 | binary | ROC AUC | 0.5000 | 0.7833 | **0.8369** | 0.7982 |
| phoneme | binary | ROC AUC | 0.5000 | 0.9536 | **0.9667** | 0.9536 |
| vehicle | 4 classes | ROC AUC (one-vs-rest) | 0.5000 | 0.9213 | 0.9138 | **0.9352** |

- **Against default LightGBM:** 5 better, 1 tie, 0 worse. The keep rule only accepts changes
  that are significantly better in cross-validation, so the agent never finished below the
  model it started from.
- **Against FLAML:** 1 better (vehicle), 5 worse, by 0.013 to 0.058.
- **Cost:** about 25,000 LLM tokens per run (15,000 to 38,000; 303,000 for all 12) and a
  median of 3.6 minutes. A few runs took 17 to 38 minutes because of slow fallbacks and one
  laptop sleep. (A first version of this table said 77,000 tokens per run: the result files had
  stored a running total across the runs of a session. Counts now come from each run's own log.)

Per-run details (start and best CV, holdout, test, what was kept) are in
[`bench/RESULTS.md`](bench/RESULTS.md); every run's HTML report is reproducible from the
cached LLM replies.

### What the results show

**Where the agent does well:**
- **It tests more than one model family.** A linear model was the first experiment in all 12
  runs, and one was kept on four of six datasets. On kc1, logistic regression beat LightGBM by
  +0.056 CV AUC (p = 0.012, better on 10 of 10 folds). On cmc, logistic regression with pairwise
  interactions beat it by +0.043 (p = 0.002, 10 of 10). On credit-g and vehicle, a logistic
  regression was kept in one of the two runs (p = 0.093 and 0.089). Of the 7 runs that kept a
  change, 5 ended with a linear model.
- **It rejects what doesn't help.** On phoneme, linear models scored 0.81 to 0.87 against
  LightGBM's 0.94, and the agent kept LightGBM. Across the 12 runs, 63 candidates were
  evaluated: 7 kept, 52 reverted (most were worse; some had a small gain that was not
  significant) and 4 crashed.
- **Every decision can be checked.** Each keep or revert comes with its fold scores and
  p-value, in the log and the report.

**Where it falls short:**
- **It has no hyperparameter search.** The agent makes one change per evaluation and stops
  after 4 to 8. FLAML tries hundreds of tuned configurations in 2 minutes. A model family
  chosen without tuning can look much worse than it is: an ElasticNet with default settings
  scored about as badly as the do-nothing model on abalone.
- **Results depend on the plan.** cmc scored 0.743 in one run and 0.711 in the other, because
  only the first run's plan included the logistic regression with interactions. Two runs per
  dataset show this variance; they do not average it away.
- **The LLM's library knowledge is sometimes out of date.** It used scikit-learn's removed
  `base_estimator` argument twice; the repair step fixed both on the next try.

**The honest summary:** the agent is a careful, auditable experimenter that reliably improves
on a default model, but it does not beat a dedicated AutoML tool on raw score. The obvious
next step is a tuning step for the kept model (for example a short Optuna search inside the
sandbox), which would be measured on this same benchmark as version 3.

### What the first benchmark runs showed, and the fix

The first four runs (credit-g and vehicle, agent version 1) never tested a linear model. In
every run the plan listed a logistic regression, but the agent picked another tree booster
(CatBoost, XGBoost) instead. It also once log-transformed a feature for a tree model twice,
which cannot change a tree's splits. Version 2 changes the loop rather than the wording:

- the loop works through the plan in order, telling the model which idea to implement next
  (free choice only after the plan is used up);
- the harness checks the plan and makes sure a model that is not a tree ensemble is among the
  first three ideas (moving one forward, or adding a regularized linear model);
- the prompts state that monotonic transforms do not change tree models.

On the two datasets both versions ran:

| Dataset | Version 1 (free choice) | Version 2 (follows the plan) |
|---|---|---|
| credit-g | 0.8170 | 0.8182 |
| vehicle | 0.9213 (nothing kept in either run) | 0.9352 (logistic regression kept in one run) |

Version 1 results are kept in [`bench/results-v1/`](bench/results-v1/). Each result file
records its agent version, and `RESULTS.md` warns if versions are mixed.

### Caveats

- The test sets have 212 to 1,351 rows, so differences below about 0.01 are within noise.
- These datasets are public and well known, so the LLM may have seen them during training.
  The agent only sees column names and aggregate statistics, never rows.
- FLAML gets a fixed time budget and the agent a fixed number of evaluations, so they are
  compared on outcome, not on equal compute.
- Two runs per dataset is the minimum to show run-to-run variance, not enough to estimate it
  well.

### Running it

```
pip install "flaml[automl]"                 # host side only, never inside the sandbox
python -m dsagent bench prepare             # download + split (needs internet)
python -m dsagent bench baselines           # dummy, LightGBM, FLAML (120 s each)
python -m dsagent bench agent --runs 2      # 2 agent runs per dataset, 8 evaluations each
python -m dsagent bench report              # writes bench/RESULTS.md
```

The free LLM quota may run out partway. Runs are resumable: when the quota runs out, the
current run stops cleanly (exit code 2), and running the same command later replays every
LLM reply already received from the cache and continues where it stopped. Finished runs are
never redone. `--datasets credit-g,kc1` limits the set.

## Replay app

A Streamlit app replays finished runs step by step: the benchmark overview, then for each run
the plan, every experiment with its score, p-value, decision and code diff, the data checks, the
final pipeline and the full HTML report. It reads exported bundles only (JSON and HTML, no data
rows), makes no LLM calls and runs no code, so it is safe to host publicly.

```
python -m dsagent export --bench bench                  # bundle every finished benchmark run into demo_runs/
python -m dsagent export --run runs/<id> --name churn-demo   # or bundle a single run
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Links can point straight at a run: `?run=vehicle-run1`.

**Hosting it for free:** the app is [deployed on Streamlit Community Cloud](https://data-analysis-agent-joypro.streamlit.app/) straight from this
repository (entry point `app/streamlit_app.py`, dependencies from `app/requirements.txt`). It
reads `demo_runs/`, so re-exporting and pushing updates the live app.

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
  eda.py             automatic data checks
  report.py          the HTML report (charts as inline SVG) and the number-checked summary
  finalize.py        holdout once + refit + submission + report
  bench.py           benchmark: prepare datasets, baselines, agent runs, RESULTS.md
  export.py          replay bundles for the app (no data rows)
  env.py             .env loader
  cli.py             command line interface
app/                 Streamlit replay app (reads demo_runs/ only)
demo_runs/           exported replay bundles shown by the app
docker/              sandbox image definition (pinned library versions)
scripts/             demo data generator
tests/               131 tests (offline: scripted LLM + fake HTTP server); run with `python -m pytest -q`
```

A run folder looks like this:

```
runs/<run_id>/
  host/      task.json, split.json, dev_y, holdout (with labels), test, state.json
  shared/    dev.parquet, folds.json, public task.json    <- only this may enter a sandbox
  evals/<id>/in, out                                    <- fresh per evaluation
  pipelines/ saved pipeline files (baselines, every kept iteration)
  run.db     SQLite: events, LLM calls (tokens, latency, cache hits), agent iterations
  eda.json   data check results
  report.html, submission.csv
```

## Roadmap

- [x] **Week 1:** harness (intake, split/lock, folds, Docker runner, host-side scoring, baselines, tests)
- [x] **Week 2:** LLM layer (free tiers via the OpenAI-compatible API, fallback, record/replay cache), improve loop, SQLite log
- [x] **Week 3:** data checks (EDA) and LLM plan, finalize stage, HTML report, one-command `run`
- [x] **Week 4:** statistically sound keep rule; benchmark vs. dummy, default LightGBM and FLAML on 6 OpenML datasets; agent v2 (follows its plan, tests a non-tree model early)
- [ ] **Week 5:** Streamlit replay app and free hosting (done, [live](https://data-analysis-agent-joypro.streamlit.app/)); live mode, demo video
