"""Tests for non-destructive Git checkpointing and restoration."""

from __future__ import annotations

import subprocess
from pathlib import Path

from stopcast.checkpoint import (
    create_checkpoint,
    diff_checkpoint,
    list_checkpoints,
    restore_checkpoint,
)


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return res.stdout.strip()


def test_non_destructive_checkpoint_and_restore(tmp_path: Path) -> None:
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "commit.gpgsign", "false")

    app_py = repo / "app.py"
    app_py.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "initial")
    head_before = _git(repo, "rev-parse", "HEAD")

    # Agent writes working fix + untracked helper, WITHOUT staging
    app_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    helper_py = repo / "helper.py"
    helper_py.write_text("OK = True\n", encoding="utf-8")

    rec = create_checkpoint(repo, step_idx=12, reason="tests_green")
    assert rec is not None
    assert rec.parent_sha == head_before

    # Verify HEAD and staging index were NOT touched
    assert _git(repo, "rev-parse", "HEAD") == head_before
    assert _git(repo, "diff", "--cached") == ""

    # Agent later self-sabotages app.py
    app_py.write_text("def add(a, b):\n    raise RuntimeError('broken')\n", encoding="utf-8")
    assert "app.py" in diff_checkpoint(repo, rec.sha)

    # Restore recovers the green fix cleanly
    restore_checkpoint(repo, rec.sha)
    assert app_py.read_text(encoding="utf-8") == "def add(a, b):\n    return a + b\n"
    assert helper_py.read_text(encoding="utf-8") == "OK = True\n"
    assert len(list_checkpoints(repo)) == 1
