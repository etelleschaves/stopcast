"""Tests for v2 features: repo-clustered conformal, Claude Code hook, and swarm collision guard."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from stopcast.cli import app
from stopcast.conformal import ConformalAbortCalibrator, weighted_conformal_quantile
from stopcast.hooks import claude_hook_settings_snippet, handle_claude_post_tool_use
from stopcast.model import TwoSidedStopcastBundle
from stopcast.swarm import (
    WorkerSnapshot,
    detect_transcript_collisions,
    detect_worktree_collisions,
    snapshot_swarm,
    swarm_snapshot_to_dict,
)


def _git(repo: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return res.stdout.strip()


def test_weighted_conformal_quantile_equalizes_clusters() -> None:
    """One giant cluster with low scores must not drown out small clusters with higher scores."""
    # 100 trajectories in giant_repo (score 0.1) + 9 small repos (1 traj each, score 0.9)
    scores = np.array([0.1] * 100 + [0.9] * 9)
    groups = ["giant_repo"] * 100 + [f"small_{i}" for i in range(9)]

    cal_pooled = ConformalAbortCalibrator(alpha=0.10, min_step=0, ema_beta=1.0).fit(
        [np.array([s]) for s in scores], np.ones(len(scores), dtype=bool)
    )
    cal_weighted = ConformalAbortCalibrator(alpha=0.10, min_step=0, ema_beta=1.0).fit(
        [np.array([s]) for s in scores],
        np.ones(len(scores), dtype=bool),
        cal_groups=groups,
        group_weighting="inverse_size",
    )
    # Pooled 90th percentile of 109 items is dominated by the 100 low scores (0.1)
    assert cal_pooled.threshold == 0.1
    # Weighted gives each of the 10 repos weight 1.0 (+1.0 for unseen repo = 11 total -> target 9.9 -> 0.9)
    assert cal_weighted.threshold == 0.9
    assert weighted_conformal_quantile(np.array([0.5]), np.array([1.0]), alpha=0.05) == float("inf")


def test_claude_post_tool_use_hook_checkpoints_on_green_tests(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-m", "init")
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")

    transcript = tmp_path / "session.jsonl"
    events = [
        {
            "sessionId": "s1",
            "type": "assistant",
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu1",
                        "name": "Bash",
                        "input": {"command": "pytest"},
                    }
                ],
            },
        },
        {
            "sessionId": "s1",
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu1",
                        "content": "=== 4 passed in 0.1s ===",
                    }
                ],
            },
        },
    ]
    transcript.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    resp = handle_claude_post_tool_use(
        {"transcript_path": str(transcript), "cwd": str(repo)},
        bundle=None,
        checkpoint=True,
    )
    assert "Saved non-destructive Git checkpoint" in resp.get("systemMessage", "")
    snippet = claude_hook_settings_snippet(checkpoint=True)
    assert "PostToolUse" in snippet["hooks"]


def test_swarm_transcript_and_worktree_collision_detection(tmp_path: Path) -> None:
    # 1. Transcript collision test
    t1 = tmp_path / "w1.jsonl"
    t2 = tmp_path / "w2.jsonl"
    for p, sid in ((t1, "w1"), (t2, "w2")):
        rows = [
            {
                "sessionId": sid,
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "u1",
                            "name": "Edit",
                            "input": {
                                "file_path": "/workspace/src/core.py",
                                "old_string": "a",
                                "new_string": "b",
                            },
                        }
                    ],
                },
            },
            {
                "sessionId": sid,
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "u1", "content": "ok"}],
                },
            },
        ]
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    snaps, cols = snapshot_swarm([t1, t2], bundle=None)
    assert len(snaps) == 2
    assert len(cols) == 1
    assert cols[0].path == "src/core.py"
    assert len(detect_transcript_collisions(snaps)) == 1

    # 2. Real Git worktree collision test
    main_wt = tmp_path / "wt_main"
    main_wt.mkdir()
    _git(main_wt, "init", "-b", "main")
    _git(main_wt, "config", "user.name", "Test")
    _git(main_wt, "config", "user.email", "test@example.com")
    _git(main_wt, "config", "commit.gpgsign", "false")
    (main_wt / "shared.py").write_text("v = 0\n", encoding="utf-8")
    _git(main_wt, "add", "shared.py")
    _git(main_wt, "commit", "-m", "init")

    side_wt = tmp_path / "wt_agent_b"
    _git(main_wt, "worktree", "add", "-b", "agent-b", str(side_wt))
    (main_wt / "shared.py").write_text("v = 1\n", encoding="utf-8")
    (side_wt / "shared.py").write_text("v = 2\n", encoding="utf-8")

    wt_cols = detect_worktree_collisions(main_wt)
    assert len(wt_cols) == 1
    assert wt_cols[0].path == "shared.py"
    assert wt_cols[0].source == "git-worktrees"
    assert isinstance(snaps[0], WorkerSnapshot)
    assert TwoSidedStopcastBundle is not None


def test_swarm_snapshot_to_dict_and_cli_json(tmp_path: Path) -> None:
    t1 = tmp_path / "w1.jsonl"
    t2 = tmp_path / "w2.jsonl"
    for p, sid in ((t1, "worker-alpha"), (t2, "worker-beta")):
        rows = [
            {
                "sessionId": sid,
                "type": "assistant",
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "u1",
                            "name": "Edit",
                            "input": {
                                "file_path": "/workspace/src/shared_mod.py",
                                "old_string": "x",
                                "new_string": "y",
                            },
                        }
                    ],
                },
            },
            {
                "sessionId": sid,
                "type": "user",
                "message": {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "u1", "content": "ok"}],
                },
            },
        ]
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    snaps, cols = snapshot_swarm([t1, t2], bundle=None)
    payload = swarm_snapshot_to_dict(snaps, cols)
    assert len(payload["workers"]) == 2
    assert {w["worker_id"] for w in payload["workers"]} == {"w1", "w2"}
    for worker in payload["workers"]:
        assert set(worker.keys()) == {
            "worker_id",
            "harness",
            "n_steps",
            "total_est_tokens",
            "fail_score",
            "fail_threshold",
            "fail_p_value",
            "status",
            "rollback_step",
            "edited_files",
        }
        assert worker["harness"] == "claude-code"
        assert worker["status"] in {"abort", "ready", "healthy"}
        assert worker["edited_files"] == ["src/shared_mod.py"]

    assert payload["collisions"] == [
        {
            "path": "src/shared_mod.py",
            "workers": ["w1", "w2"],
            "source": "transcripts",
        }
    ]

    runner = CliRunner()
    result = runner.invoke(app, ["swarm", str(t1), str(t2), "--json"])
    assert result.exit_code == 0, result.output
    cli_data = json.loads(result.output)
    assert {w["worker_id"] for w in cli_data["workers"]} == {"w1", "w2"}
    assert len(cli_data["collisions"]) == 1
    assert cli_data["collisions"][0]["path"] == "src/shared_mod.py"
    assert cli_data["collisions"][0]["workers"] == ["w1", "w2"]
    assert cli_data["collisions"][0]["source"] == "transcripts"
