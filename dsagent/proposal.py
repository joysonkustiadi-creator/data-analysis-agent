"""Parse an LLM reply into a proposal and check its code before running it.

The static check is NOT the security boundary (the Docker sandbox is). It
exists to catch obvious mistakes early, so a bad proposal costs one cheap LLM
round-trip instead of a sandbox evaluation from the budget.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass, field

ALLOWED_MODULES = {
    # data science stack available in the sandbox image
    "numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "catboost",
    # harmless standard library
    "math", "re", "itertools", "functools", "collections", "dataclasses", "typing",
    "warnings", "statistics", "numbers", "copy", "operator", "enum", "abc", "__future__",
}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "vars"}

_TAG = r"<{0}>\s*(.*?)\s*</{0}>"
_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


@dataclass
class Proposal:
    hypothesis: str
    rationale: str
    code: str
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def code_hash(self) -> str:
        normalized = "\n".join(line.rstrip() for line in self.code.strip().splitlines())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


_TEMPLATE_ECHO = re.compile(r"^(one sentence|one or two sentences)\s*[:\-]\s*", re.I)


def _tag(text: str, name: str) -> str:
    m = re.search(_TAG.format(name), text, re.S | re.I)
    return _TEMPLATE_ECHO.sub("", m.group(1).strip()) if m else ""


def extract_code(text: str) -> str:
    block = _tag(text, "code") or text
    fences = _FENCE.findall(block)
    if fences:
        return max(fences, key=len).strip() + "\n"
    if _tag(text, "code"):
        return block.strip() + "\n"
    return ""


def parse_reply(text: str) -> Proposal:
    hypothesis = " ".join(_tag(text, "hypothesis").split())
    rationale = " ".join(_tag(text, "rationale").split())
    code = extract_code(text)
    p = Proposal(hypothesis, rationale, code)
    if not code:
        p.problems.append("no code found: put the complete pipeline.py inside <code> ```python ... ``` </code>")
    else:
        p.problems.extend(check_code(code))
    if not hypothesis:
        p.problems.append("missing <hypothesis>: state in one sentence what you changed and why")
    return p


def check_code(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error on line {e.lineno}: {e.msg}"]
    problems: list[str] = []

    builds = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_pipeline"]
    if not builds:
        problems.append("the file must define a top-level function build_pipeline(task)")
    elif not builds[0].args.args:
        problems.append("build_pipeline must accept one argument: task")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [node.module or ""] if node.level == 0 else ["<relative import>"]
        else:
            mods = []
        for mod in mods:
            if mod.split(".")[0] not in ALLOWED_MODULES:
                problems.append(f"import of {mod!r} is not allowed (allowed: {', '.join(sorted(ALLOWED_MODULES))})")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            problems.append(f"call to {node.func.id}() is not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in ("__init__", "__name__"):
            problems.append(f"dunder attribute access {node.attr!r} is not allowed")
    return sorted(set(problems))


_BULLET = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+(.*\S)\s*$")


def _items(block: str, limit: int) -> list[str]:
    out = []
    for line in block.splitlines():
        m = _BULLET.match(line)
        if m:
            out.append(" ".join(m.group(1).split())[:400])
        elif out and line.strip() and not line.lstrip().startswith("<"):
            out[-1] = (out[-1] + " " + " ".join(line.split()))[:400]  # wrapped continuation line
    return out[:limit]


def parse_plan(text: str) -> tuple[list[str], list[str]]:
    """(findings, ideas) from a planning reply; empty lists if the format was not followed."""
    return _items(_tag(text, "findings"), 6), _items(_tag(text, "ideas"), 8)


# A plan idea counts as "not a tree ensemble" if it names one of these model families.
_NON_TREE = re.compile(
    r"(?<!non-)(?<!non )\b(logistic|ridge|lasso|elastic ?net|linear (model|regression|classifier|svm|svc)"
    r"|sgd|svm|svc|svr|support vector|discriminant|lda|naive bayes|k-?nearest|knn|mlp|neural)", re.I)
LINEAR_IDEA = ("(added by the harness) Try a regularized linear model (logistic regression for "
               "classification, ridge for regression) with imputed, standardized numerics and one-hot "
               "categoricals, to test whether a simpler model family does better than tree ensembles.")


def is_non_tree(idea: str) -> bool:
    return bool(_NON_TREE.search(idea))


def ensure_non_tree_early(ideas: list[str], within: int = 3) -> tuple[list[str], str]:
    """Make sure a non-tree model is among the first `within` ideas: move the first one the
    plan has forward, or insert a generic linear-model idea. Returns (ideas, note)."""
    if not ideas or any(is_non_tree(i) for i in ideas[:within]):
        return ideas, ""
    pos = min(within, len(ideas)) - 1 if len(ideas) >= within else len(ideas)
    for j, idea in enumerate(ideas):
        if is_non_tree(idea):
            out = ideas[:j] + ideas[j + 1:]
            out.insert(pos, idea)
            return out, f"moved plan idea {j + 1} (a non-tree model) to position {pos + 1}"
    out = list(ideas)
    out.insert(pos, LINEAR_IDEA)
    return out, f"the plan had no non-tree model; added a linear-model idea at position {pos + 1}"
