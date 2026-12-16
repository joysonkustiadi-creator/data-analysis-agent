"""Assemble the Hugging Face Space folder for the replay app.

    python scripts/build_space.py              # writes space_build/
    hf upload <user>/<space> space_build . --repo-type space --delete "*"

space_build/ holds: README.md (Space card), Dockerfile, requirements.txt,
src/streamlit_app.py and demo_runs/ (run `python -m dsagent export --bench bench` first).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build(out: Path, demo_dir: Path) -> Path:
    index = demo_dir / "index.json"
    if not index.exists():
        sys.exit(f"error: {index} not found. Run `python -m dsagent export --bench bench` first.")
    runs = json.loads(index.read_text(encoding="utf-8"))["runs"]
    if out.exists():
        shutil.rmtree(out)
    (out / "src").mkdir(parents=True)
    for name in ("README.md", "Dockerfile", "requirements.txt"):
        shutil.copyfile(ROOT / "space" / name, out / name)
    shutil.copyfile(ROOT / "app" / "streamlit_app.py", out / "src" / "streamlit_app.py")
    shutil.copytree(demo_dir, out / "demo_runs", ignore=shutil.ignore_patterns("*.parquet", "*.db", "*.sqlite"))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{out}: {len(runs)} runs, {size / 1e6:.1f} MB")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "space_build"))
    ap.add_argument("--demo", default=str(ROOT / "demo_runs"))
    a = ap.parse_args()
    build(Path(a.out), Path(a.demo))
