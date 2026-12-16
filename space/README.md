---
title: Data Analysis Agent - replay
emoji: 📊
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 8501
pinned: false
short_description: Replays an LLM agent's ML experiments, step by step
tags:
  - streamlit
  - agents
  - automl
  - tabular
---

# Data Analysis Agent: replay

An LLM agent takes a CSV and a target column, plans experiments, writes scikit-learn
pipelines, and keeps a change only if a corrected paired t-test across cross-validation
folds says it is a real improvement. A locked holdout is scored once at the end.

This Space **replays recorded runs**: the benchmark against default LightGBM and FLAML on
six OpenML datasets, and every experiment of every run with its score, p-value, decision
and code diff. It makes no LLM calls and runs no code; live runs need the Docker sandbox
and API keys, so they run on your own machine.

Source code, design and full results: https://github.com/joysonkustiadi-creator/data-analysis-agent
