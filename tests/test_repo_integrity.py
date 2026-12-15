"""Guard against source files silently missing from git (e.g. an ignore rule that matches cra/data/)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("cra", "tests", "scripts", "slurm", "configs", "prereg")
SUFFIXES = {".py", ".sh", ".sbatch", ".yaml", ".yml", ".md", ".toml", ".txt"}


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)


@pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(), reason="not a git checkout")
def test_no_source_file_is_git_ignored():
    files = [p.relative_to(REPO).as_posix() for d in SOURCE_DIRS for p in (REPO / d).rglob("*")
             if p.is_file() and p.suffix in SUFFIXES and "__pycache__" not in p.parts]
    assert files
    r = _git("check-ignore", "--no-index", *files)
    ignored = [l for l in r.stdout.splitlines() if l.strip()]
    assert not ignored, f"source files ignored by .gitignore: {ignored}"


def test_every_package_has_init():
    for d in (REPO / "cra").rglob("*"):
        if d.is_dir() and d.name != "__pycache__" and any(d.glob("*.py")):
            assert (d / "__init__.py").exists(), f"{d} is missing __init__.py"
    import cra.analysis.g0  # noqa: F401  (imports every subpackage transitively)
    import cra.data.download  # noqa: F401
    import cra.runner.run_cells  # noqa: F401
