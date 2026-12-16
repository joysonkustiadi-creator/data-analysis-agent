"""Global defaults and hard limits for the harness."""

from __future__ import annotations

from dataclasses import dataclass

# Name of the (encoded) target column inside every file that a sandbox sees.
TARGET_COL = "__target__"

# Default experiment settings.
DEFAULT_SEED = 42
DEFAULT_HOLDOUT_FRAC = 0.2
DEFAULT_N_FOLDS = 5
DEFAULT_N_REPEATS = 2  # repeated CV: more paired comparisons for the keep decision
DEFAULT_ALPHA = 0.10   # keep a change only if the corrected paired t-test gives p below this

# Docker image used by DockerExecutor (built from docker/Dockerfile.sandbox).
DOCKER_IMAGE = "dsagent-sandbox:0.1"


@dataclass(frozen=True)
class Limits:
    """Hard limits that keep a run cheap and predictable on a laptop."""

    max_file_mb: float = 100.0
    max_rows: int = 200_000
    max_cols: int = 500
    min_rows: int = 50
    max_classes: int = 100
    eval_timeout_s: int = 300


DEFAULT_LIMITS = Limits()

# Bumped whenever the agent's behaviour changes, so benchmark results from different versions are not mixed.
# 1: free choice of the next idea (week 4a). 2: works through the plan in order; a non-tree model early.
# (2 also covers the later fix that counts LLM tokens per run; it changed no decisions.)
AGENT_VERSION = 2
