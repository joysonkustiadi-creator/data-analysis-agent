# Benchmark results

Scores on a hidden test set (25% of each dataset) that neither the agent nor the baselines saw. Baselines are fitted on all training rows; the agent runs its full loop (baselines, data checks, plan, experiments with the corrected t-test keep rule) and refits its final pipeline on all training rows. Higher is better for AUC, lower for RMSE.

Agent version: 2

| Dataset | Task | Metric | Dummy | LightGBM | FLAML | Agent (mean ± sd) | Runs | Agent vs LightGBM | Agent vs FLAML |
|---|---|---|---|---|---|---|---|---|---|
| abalone | regression | rmse | 3.2438 | 2.2046 | 2.1421 | 2.2000 ± 0.0066 | 2 | +0.0046 | -0.0579 |
| cmc | multiclass | roc_auc_ovr | 0.5000 | 0.7106 | 0.7523 | 0.7267 ± 0.0228 | 2 | +0.0162 | -0.0256 |
| credit-g | binary | roc_auc | 0.5000 | 0.8114 | 0.8381 | 0.8182 ± 0.0116 | 2 | +0.0069 | -0.0199 |
| kc1 | binary | roc_auc | 0.5000 | 0.7833 | 0.8369 | 0.7982 ± 0.0000 | 2 | +0.0149 | -0.0387 |
| phoneme | binary | roc_auc | 0.5000 | 0.9536 | 0.9667 | 0.9536 ± 0.0000 | 2 | 0.0000 | -0.0131 |
| vehicle | multiclass | roc_auc_ovr | 0.5000 | 0.9213 | 0.9138 | 0.9352 ± 0.0197 | 2 | +0.0139 | +0.0214 |

Positive differences mean the agent is better (sign flipped for RMSE). Differences within ±0.002 count as ties.

- Agent vs default LightGBM: 5 better, 1 tied, 0 worse
- Agent vs FLAML: 1 better, 0 tied, 5 worse
- Per agent run: 25,261 LLM tokens on average (303,128 in total) and a median of 3.6 minutes (free tiers, laptop CPU)

## Per run

| Dataset | Run | Start CV | Best CV | Holdout | Test | Kept / evals | Stop | Final pipeline |
|---|---|---|---|---|---|---|---|---|
| abalone | 0 | 2.2432 | 2.2279 | 2.0939 | 2.1953 | 1 / 8 | max_evals | iter4 |
| abalone | 1 | 2.2423 | 2.2423 | 2.0995 | 2.2046 | 0 / 4 | patience | baseline_lightgbm |
| cmc | 0 | 0.6867 | 0.7294 | 0.7294 | 0.7429 | 1 / 6 | patience | iter2 |
| cmc | 1 | 0.7110 | 0.7110 | 0.6754 | 0.7106 | 0 / 5 | patience | baseline_lightgbm |
| credit-g | 0 | 0.7284 | 0.7627 | 0.8091 | 0.8264 | 1 / 6 | patience | iter2 |
| credit-g | 1 | 0.7246 | 0.7535 | 0.7513 | 0.8100 | 1 / 5 | patience | iter1 |
| kc1 | 0 | 0.7492 | 0.8051 | 0.7810 | 0.7982 | 1 / 5 | patience | iter1 |
| kc1 | 1 | 0.7572 | 0.7829 | 0.8568 | 0.7982 | 1 / 5 | patience | iter1 |
| phoneme | 0 | 0.9425 | 0.9425 | 0.9554 | 0.9536 | 0 / 4 | patience | baseline_lightgbm |
| phoneme | 1 | 0.9415 | 0.9415 | 0.9455 | 0.9536 | 0 / 5 | patience | baseline_lightgbm |
| vehicle | 0 | 0.9327 | 0.9327 | 0.9148 | 0.9213 | 0 / 4 | patience | baseline_lightgbm |
| vehicle | 1 | 0.9192 | 0.9345 | 0.9391 | 0.9492 | 1 / 6 | patience | iter1_fix1 |

## Caveats

- Test sets have a few hundred to about 1,400 rows, so differences below roughly 0.01 are within noise.
- These OpenML datasets are public and well known; the LLM may have seen them during training. The agent only sees column names and aggregate statistics, never rows.
- FLAML gets a fixed time budget; the agent gets a fixed number of evaluations. They are compared on outcome, not on equal compute.
