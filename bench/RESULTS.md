# Benchmark results

Scores on a hidden test set (25% of each dataset) that neither the agent nor the baselines saw. Baselines are fitted on all training rows; the agent runs its full loop (baselines, data checks, plan, experiments with the corrected t-test keep rule) and refits its final pipeline on all training rows. Higher is better for AUC, lower for RMSE.

Agent version: 2

| Dataset | Task | Metric | Dummy | LightGBM | FLAML | Agent (mean ± sd) | Runs | Agent vs LightGBM | Agent vs FLAML |
|---|---|---|---|---|---|---|---|---|---|
| credit-g | binary | roc_auc | 0.5000 | 0.8114 | 0.8381 | 0.8264 ± 0.0000 | 1 | +0.0151 | -0.0117 |
| vehicle | multiclass | roc_auc_ovr | 0.5000 | 0.9213 | 0.9138 | - | 0 | - | - |

Positive differences mean the agent is better (sign flipped for RMSE). Differences within ±0.002 count as ties.

- Agent vs default LightGBM: 1 better, 0 tied, 0 worse
- Agent vs FLAML: 0 better, 0 tied, 1 worse
- Per agent run: 27,182 LLM tokens and 17 minutes on average (free tiers, laptop CPU)

## Per run

| Dataset | Run | Start CV | Best CV | Holdout | Test | Kept / evals | Stop | Final pipeline |
|---|---|---|---|---|---|---|---|---|
| credit-g | 0 | 0.7284 | 0.7627 | 0.8091 | 0.8264 | 1 / 6 | patience | iter2 |

## Caveats

- Test sets have a few hundred to about 1,400 rows, so differences below roughly 0.01 are within noise.
- These OpenML datasets are public and well known; the LLM may have seen them during training. The agent only sees column names and aggregate statistics, never rows.
- FLAML gets a fixed time budget; the agent gets a fixed number of evaluations. They are compared on outcome, not on equal compute.
