"""Docker sandbox tests.

The command-construction tests always run. The integration tests run only
when Docker is running and the sandbox image has been built; otherwise they
are skipped (build it with the command in the README).
"""

from pathlib import Path

import pytest

from dsagent.baselines import DUMMY, LIGHTGBM
from dsagent.evaluate import evaluate_cv
from dsagent.executors import DockerExecutor

NETWORK_PROBE = '''
import socket
from sklearn.dummy import DummyClassifier
try:
    socket.create_connection(("1.1.1.1", 53), timeout=3)
    raise RuntimeError("network reachable from sandbox")
except OSError:
    pass
def build_pipeline(task):
    return DummyClassifier(strategy="prior")
'''

WRITE_PROBE = '''
from pathlib import Path
from sklearn.dummy import DummyClassifier
for target in ["/sandbox/in/train.parquet", "/sandbox/runner.py", "/usr/evil.txt"]:
    try:
        Path(target).write_text("x")
        raise RuntimeError(f"could write {target}")
    except OSError:
        pass
def build_pipeline(task):
    return DummyClassifier(strategy="prior")
'''


def test_command_is_locked_down(tmp_path):
    cmd = DockerExecutor(cpus=1.5, memory="2g").build_command(tmp_path / "in", tmp_path / "out", "cv", "c1")
    s = " ".join(cmd)
    for flag in ["--network none", "--read-only", "--cap-drop ALL", "--memory 2g", "--cpus 1.5",
                 "no-new-privileges", "--pids-limit"]:
        assert flag in s
    mounts = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--mount"]
    assert any("target=/sandbox/in,readonly" in m for m in mounts)
    assert any("target=/sandbox/runner.py,readonly" in m for m in mounts)
    assert any(m.endswith("target=/sandbox/out") for m in mounts)  # only out is writable


def _docker_ready():
    ok, _ = DockerExecutor().check()
    return ok


docker_only = pytest.mark.skipif(not _docker_ready(), reason="Docker or the sandbox image is not available")


@docker_only
@pytest.mark.docker
def test_docker_baselines_match_local(churn_store, local):
    dock = DockerExecutor(cpus=1, memory="2g")
    for code in (DUMMY, LIGHTGBM):
        d, l = evaluate_cv(churn_store, code, dock), evaluate_cv(churn_store, code, local)
        assert d.ok, (d.error, d.traceback_tail, d.stderr_tail)
        assert d.mean == pytest.approx(l.mean, abs=0.02)


@docker_only
@pytest.mark.docker
def test_docker_blocks_network_and_writes(churn_store):
    dock = DockerExecutor(cpus=1, memory="2g")
    for code in (NETWORK_PROBE, WRITE_PROBE):
        r = evaluate_cv(churn_store, code, dock)
        assert r.ok, (r.error, r.traceback_tail, r.stderr_tail)


@docker_only
@pytest.mark.docker
def test_docker_runs_llm_style_pipelines(churn_store):
    from .test_evaluate import CATBOOST_LIKE_THE_LLM, ONLY_FEATURES, WRITES_TO_CWD

    dock = DockerExecutor(cpus=1, memory="2g")
    for code in (ONLY_FEATURES, WRITES_TO_CWD):
        r = evaluate_cv(churn_store, code, dock)
        assert r.ok, (r.error, r.traceback_tail, r.stderr_tail)
    r = evaluate_cv(churn_store, CATBOOST_LIKE_THE_LLM, dock)
    if r.error and "No module named 'catboost'" in r.error:
        pytest.skip("this sandbox image has no CatBoost")
    assert r.ok, (r.error, r.traceback_tail)
