"""Where pipeline code runs.

* DockerExecutor - the real sandbox. No network, read-only root filesystem,
  CPU/RAM/process limits, inputs mounted read-only. Use it for any code an
  LLM wrote.
* LocalExecutor  - a plain subprocess on this machine. It strips environment
  variables (so API keys are not inherited) but is NOT a security boundary.
  Use it only for code you trust: the baselines and the test suite.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .config import DOCKER_IMAGE

RUNNER_PATH = Path(__file__).with_name("sandbox_runner.py")

# Environment variables a Python subprocess needs to start on Windows/Linux/macOS.
_SAFE_ENV = {
    "PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "TMPDIR",
    "HOME", "USERPROFILE", "LANG", "LC_ALL", "PROCESSOR_ARCHITECTURE",
    "NUMBER_OF_PROCESSORS", "SYSTEMDRIVE",
}


@dataclass
class ExecResult:
    returncode: int | None
    timed_out: bool
    duration_s: float
    stdout_tail: str
    stderr_tail: str


class Executor(Protocol):
    name: str

    def run(self, in_dir: Path, out_dir: Path, mode: str, timeout_s: int) -> ExecResult: ...


def _tail(b: bytes | str | None, n: int = 4000) -> str:
    if b is None:
        return ""
    if isinstance(b, bytes):
        b = b.decode("utf-8", errors="replace")
    return b[-n:]


class LocalExecutor:
    """Subprocess runner for trusted code. Not a sandbox."""

    name = "local"
    is_sandbox = False

    def __init__(self, python: str | None = None):
        self.python = python or sys.executable

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k.upper() in _SAFE_ENV}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return env

    def run(self, in_dir: Path, out_dir: Path, mode: str, timeout_s: int) -> ExecResult:
        cmd = [self.python, "-B", str(RUNNER_PATH), "--in-dir", str(in_dir), "--out-dir", str(out_dir), "--mode", mode]
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, cwd=out_dir, env=self._env(), capture_output=True, timeout=timeout_s)
            return ExecResult(p.returncode, False, time.perf_counter() - t0, _tail(p.stdout), _tail(p.stderr))
        except subprocess.TimeoutExpired as e:
            return ExecResult(None, True, time.perf_counter() - t0, _tail(e.stdout), _tail(e.stderr))


class DockerExecutor:
    """Runs the runner in a locked-down, throwaway Docker container."""

    name = "docker"
    is_sandbox = True

    def __init__(
        self,
        image: str = DOCKER_IMAGE,
        cpus: float = 2.0,
        memory: str = "4g",
        pids_limit: int = 512,
        docker_bin: str = "docker",
    ):
        self.image = image
        self.cpus = cpus
        self.memory = memory
        self.pids_limit = pids_limit
        self.docker_bin = docker_bin

    def build_command(self, in_dir: Path, out_dir: Path, mode: str, container_name: str) -> list[str]:
        return [
            self.docker_bin, "run", "--rm",
            "--name", container_name,
            "--network", "none",
            "--cpus", str(self.cpus),
            "--memory", self.memory,
            "--memory-swap", self.memory,
            "--pids-limit", str(self.pids_limit),
            "--read-only",
            "--tmpfs", "/tmp:rw,size=1g",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--mount", f"type=bind,source={Path(in_dir).resolve()},target=/sandbox/in,readonly",
            "--mount", f"type=bind,source={Path(out_dir).resolve()},target=/sandbox/out",
            "--mount", f"type=bind,source={RUNNER_PATH.resolve()},target=/sandbox/runner.py,readonly",
            "-w", "/tmp",
            "-e", "HOME=/tmp",
            "-e", "TMPDIR=/tmp",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            self.image,
            "python", "-B", "/sandbox/runner.py",
            "--in-dir", "/sandbox/in", "--out-dir", "/sandbox/out", "--mode", mode,
        ]

    def check(self) -> tuple[bool, str]:
        """Is Docker running and is the sandbox image built?"""
        if shutil.which(self.docker_bin) is None:
            return False, "docker command not found; install Docker Desktop"
        try:
            p = subprocess.run(
                [self.docker_bin, "image", "inspect", self.image], capture_output=True, timeout=30
            )
        except subprocess.TimeoutExpired:
            return False, "docker did not answer; is Docker Desktop running?"
        if p.returncode != 0:
            err = _tail(p.stderr, 500)
            if "daemon" in err.lower() or "pipe" in err.lower():
                return False, "Docker is installed but not running; start Docker Desktop"
            return False, f"image {self.image!r} not found; build it with: docker build -t {self.image} -f docker/Dockerfile.sandbox docker"
        return True, f"docker ready, image {self.image}"

    def run(self, in_dir: Path, out_dir: Path, mode: str, timeout_s: int) -> ExecResult:
        name = f"dsagent-{uuid.uuid4().hex[:12]}"
        cmd = self.build_command(in_dir, out_dir, mode, name)
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, timeout=timeout_s)
            return ExecResult(p.returncode, False, time.perf_counter() - t0, _tail(p.stdout), _tail(p.stderr))
        except subprocess.TimeoutExpired as e:
            subprocess.run([self.docker_bin, "rm", "-f", name], capture_output=True, timeout=60)
            return ExecResult(None, True, time.perf_counter() - t0, _tail(e.stdout), _tail(e.stderr))


def get_executor(name: str) -> Executor:
    if name == "docker":
        return DockerExecutor()
    if name == "local":
        return LocalExecutor()
    raise ValueError(f"unknown executor {name!r} (use 'docker' or 'local')")
