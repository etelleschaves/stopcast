"""Non-destructive Git checkpointing using an isolated temporary index.

Creates immutable Git commit objects (capturing both tracked and untracked files)
without modifying HEAD, branches, the user's staging index, or the working tree.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(slots=True)
class CheckpointRecord:
    sha: str
    tree_sha: str
    parent_sha: str
    created_at: str
    step_idx: int
    reason: str
    repo_root: str


def _run_git(
    repo: Path, args: list[str], *, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def find_git_root(path: str | Path) -> Path | None:
    p = Path(path).resolve()
    res = _run_git(p, ["rev-parse", "--show-toplevel"])
    if res.returncode != 0:
        return None
    root = res.stdout.strip()
    return Path(root) if root else None


def _log_path(repo_root: Path) -> Path:
    res = _run_git(repo_root, ["rev-parse", "--git-dir"])
    git_dir = Path(res.stdout.strip())
    if not git_dir.is_absolute():
        git_dir = repo_root / git_dir
    return git_dir / "stopcast-checkpoints.jsonl"


def create_checkpoint(
    repo_path: str | Path,
    *,
    step_idx: int,
    reason: str = "tests_green",
) -> CheckpointRecord | None:
    """Snapshot the current working tree (tracked + untracked) into a dangling Git commit.

    Never touches the user's staging area, HEAD, branches, or working directory.
    Returns None if not a Git repository or if HEAD does not exist yet.
    """
    root = find_git_root(repo_path)
    if root is None:
        return None

    head_res = _run_git(root, ["rev-parse", "HEAD"])
    if head_res.returncode != 0:
        return None
    parent_sha = head_res.stdout.strip()

    git_dir_res = _run_git(root, ["rev-parse", "--git-dir"])
    git_dir = Path(git_dir_res.stdout.strip())
    if not git_dir.is_absolute():
        git_dir = root / git_dir
    real_index = git_dir / "index"

    with tempfile.TemporaryDirectory(prefix="stopcast-idx-") as tmpdir:
        tmp_index = Path(tmpdir) / "index"
        if real_index.exists():
            shutil.copy2(real_index, tmp_index)

        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(tmp_index)

        add_res = _run_git(root, ["add", "-A"], env=env)
        if add_res.returncode != 0:
            return None

        tree_res = _run_git(root, ["write-tree"], env=env)
        if tree_res.returncode != 0:
            return None
        tree_sha = tree_res.stdout.strip()

        now_iso = datetime.now(UTC).isoformat()
        msg = f"stopcast checkpoint step={step_idx} reason={reason} at={now_iso}"
        commit_res = _run_git(root, ["commit-tree", tree_sha, "-p", parent_sha, "-m", msg])
        if commit_res.returncode != 0:
            return None
        commit_sha = commit_res.stdout.strip()

    rec = CheckpointRecord(
        sha=commit_sha,
        tree_sha=tree_sha,
        parent_sha=parent_sha,
        created_at=now_iso,
        step_idx=step_idx,
        reason=reason,
        repo_root=str(root),
    )
    lp = _log_path(root)
    with lp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(rec)) + "\n")
    return rec


def list_checkpoints(repo_path: str | Path) -> list[CheckpointRecord]:
    """List all non-destructive stopcast checkpoints recorded in this Git repo."""
    root = find_git_root(repo_path)
    if root is None:
        return []
    lp = _log_path(root)
    if not lp.exists():
        return []
    out: list[CheckpointRecord] = []
    for line in lp.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
            out.append(CheckpointRecord(**d))
        except Exception:
            continue
    return out


def diff_checkpoint(repo_path: str | Path, sha: str) -> str:
    """Return `git diff --stat` between current working tree and checkpoint commit."""
    root = find_git_root(repo_path)
    if root is None:
        raise ValueError(f"Not a git repository: {repo_path}")
    res = _run_git(root, ["diff", "--stat", sha])
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or f"Failed to diff against {sha}")
    return res.stdout


def restore_checkpoint(repo_path: str | Path, sha: str) -> None:
    """Restore files from a saved checkpoint commit into the working tree."""
    root = find_git_root(repo_path)
    if root is None:
        raise ValueError(f"Not a git repository: {repo_path}")
    res = _run_git(root, ["checkout", sha, "--", "."])
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or f"Failed to restore {sha}")
