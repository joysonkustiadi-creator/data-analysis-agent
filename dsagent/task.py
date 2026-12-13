"""Task specification shared by every stage of the harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Optional

from .config import TARGET_COL

TaskType = Literal["binary", "multiclass", "regression"]
SplitStrategy = Literal["random", "group", "time"]


@dataclass
class ColumnRoles:
    """How each input column is treated. Only feature roles reach the model."""

    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    datetime: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    id: list[str] = field(default_factory=list)
    constant: list[str] = field(default_factory=list)

    def features(self) -> list[str]:
        """Columns a pipeline may use as inputs (IDs and constants excluded)."""
        return self.numeric + self.categorical + self.datetime + self.text

    def all_columns(self) -> list[str]:
        return self.features() + self.id + self.constant

    def to_dict(self) -> dict[str, list[str]]:
        return asdict(self)


@dataclass
class TaskSpec:
    """Everything the harness knows about the prediction task."""

    target: str
    task_type: TaskType
    metric: str
    roles: ColumnRoles
    split_strategy: SplitStrategy = "random"
    id_col: Optional[str] = None
    time_col: Optional[str] = None
    group_col: Optional[str] = None
    class_labels: Optional[list[Any]] = None  # original label for each encoded class
    seed: int = 42
    holdout_frac: float = 0.2
    n_folds: int = 5
    n_repeats: int = 2

    @property
    def n_classes(self) -> Optional[int]:
        return None if self.class_labels is None else len(self.class_labels)

    @property
    def is_classification(self) -> bool:
        return self.task_type in ("binary", "multiclass")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["roles"] = self.roles.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TaskSpec":
        d = dict(d)
        d["roles"] = ColumnRoles(**d["roles"])
        return cls(**d)

    def public_dict(self) -> dict[str, Any]:
        """The view of the task that sandboxed code receives.

        It contains no data, only what a pipeline needs to build itself.
        """
        from .metrics import get_metric

        m = get_metric(self.metric)
        return {
            "task_type": self.task_type,
            "metric": self.metric,
            "greater_is_better": m.greater_is_better,
            "needs_proba": m.needs_proba,
            "n_classes": self.n_classes,
            "target_col": TARGET_COL,
            "columns": self.roles.to_dict(),
            "features": self.roles.features(),
            "id_col": self.id_col,
            "time_col": self.time_col,
            "group_col": self.group_col,
            "seed": self.seed,
        }
