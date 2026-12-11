"""Scripted stand-ins for LLM providers, so the agent can be tested offline."""

from __future__ import annotations

from typing import Callable, Union

from dsagent.llm import Completion, FatalError, RateLimited

Reply = Union[str, Exception]


class ScriptedBackend:
    """Returns the scripted replies in order; records every request."""

    def __init__(self, replies: list[Reply] | Callable[[list[dict]], str]):
        self.replies = replies
        self.calls: list[list[dict]] = []

    def complete(self, model, messages, temperature, max_tokens) -> Completion:
        self.calls.append(messages)
        if callable(self.replies):
            return Completion(self.replies(messages), 100, 50)
        if not self.replies:
            raise AssertionError("ScriptedBackend ran out of replies")
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return Completion(r, 100, 50)


class ExplodingBackend:
    """Fails the test if anything tries a live call."""

    def complete(self, *a, **k):
        raise AssertionError("unexpected live LLM call")


def reply(hypothesis: str, code: str, rationale: str = "because the profile suggests it") -> str:
    return (f"<hypothesis>{hypothesis}</hypothesis>\n<rationale>{rationale}</rationale>\n"
            f"<code>\n```python\n{code.strip()}\n```\n</code>")


GOOD_LR = '''
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(task):
    cols = task["columns"]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]), cols["numeric"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cols["categorical"]),
    ])
    return Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=1000))])
'''

NO_BETTER = '''
from sklearn.dummy import DummyClassifier


def build_pipeline(task):
    return DummyClassifier(strategy="most_frequent")
'''

CRASHING = '''
from sklearn.linear_model import LogisticRegression


def build_pipeline(task):
    class Broken(LogisticRegression):
        def fit(self, X, y):
            raise ValueError("deliberate failure in fit")
    return Broken()
'''

USES_OS = '''
import os
from sklearn.dummy import DummyClassifier


def build_pipeline(task):
    return DummyClassifier()
'''

__all__ = ["ScriptedBackend", "ExplodingBackend", "reply", "GOOD_LR", "NO_BETTER", "CRASHING", "USES_OS",
           "RateLimited", "FatalError"]
