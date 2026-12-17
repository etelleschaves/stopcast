"""Multi-agent / multi-worktree swarm monitor with live file-edit collision detection."""

from __future__ import annotations

import math
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from stopcast.model import TwoSidedStopcastBundle
from stopcast.parsers import detect_format, load_trajectory_file
from stopcast.watcher import TrajectoryAnalysis, analyze_trajectory


@dataclass(slots=True)
class WorkerSnapshot:
    worker_id: str
    source_path: Path
    harness: str
    analysis: TrajectoryAnalysis
    edited_files: set[str] = field(default_factory=set)


@dataclass(slots=True)
class FileCollision:
    path: str
    workers: list[str]
    source: str  # "transcripts" or "git-worktrees"


def find_recent_antigravity_transcripts(limit: int = 4) -> list[Path]:
    root = Path.home() / ".gemini" / "antigravity" / "brain"
    if not root.exists():
        return []
    candidates = sorted(
        root.glob("*/.system_generated/logs/transcript.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[:limit]


def find_recent_claude_transcripts(limit: int = 4) -> list[Path]:
    root = Path.home() / ".claude" / "projects"
    if not root.exists():
        return []
    candidates = sorted(
        root.glob("*/*.jsonl"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[:limit]


def detect_transcript_collisions(snapshots: list[WorkerSnapshot]) -> list[FileCollision]:
    """Identify source files edited concurrently by 2+ monitored agent sessions."""
    owners: dict[str, list[str]] = defaultdict(list)
    for snap in snapshots:
        for fpath in snap.edited_files:
            owners[fpath].append(snap.worker_id)
    return [
        FileCollision(path=p, workers=sorted(ws), source="transcripts")
        for p, ws in sorted(owners.items())
        if len(ws) >= 2
    ]


def detect_worktree_collisions(repo_path: str | Path) -> list[FileCollision]:
    """Scan all linked Git worktrees of a repo for overlapping modified/untracked files."""
    repo = Path(repo_path).resolve()
    wt_res = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if wt_res.returncode != 0:
        return []

    worktrees: list[Path] = []
    for line in wt_res.stdout.splitlines():
        if line.startswith("worktree "):
            worktrees.append(Path(line.split(" ", 1)[1].strip()))

    if len(worktrees) < 2:
        return []

    owners: dict[str, list[str]] = defaultdict(list)
    for wt in worktrees:
        st_res = subprocess.run(
            ["git", "-C", str(wt), "status", "--porcelain", "-uall"],
            capture_output=True,
            text=True,
            check=False,
        )
        if st_res.returncode != 0:
            continue
        label = wt.name
        for line in st_res.stdout.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip()
            if " -> " in rel:
                rel = rel.split(" -> ", 1)[1].strip()
            if rel:
                owners[rel].append(label)

    return [
        FileCollision(path=p, workers=sorted(ws), source="git-worktrees")
        for p, ws in sorted(owners.items())
        if len(ws) >= 2
    ]


def snapshot_swarm(
    paths: list[Path],
    *,
    bundle: TwoSidedStopcastBundle | None = None,
    alpha_abort: float | None = None,
    latest_turn_only: bool = True,
    worktree_repo: Path | None = None,
) -> tuple[list[WorkerSnapshot], list[FileCollision]]:
    """Load and score all worker transcripts and compute cross-worker file collisions."""
    snaps: list[WorkerSnapshot] = []
    for p in paths:
        if not p.exists():
            continue
        fmt = detect_format(p)
        if fmt == "unknown":
            continue
        traj = load_trajectory_file(p, fmt=fmt, latest_turn_only=latest_turn_only)
        an = analyze_trajectory(traj, bundle=bundle, alpha_abort=alpha_abort)
        edited = {s.target_path for s in traj.steps if s.action_kind == "edit" and s.target_path}
        snaps.append(
            WorkerSnapshot(
                worker_id=traj.trajectory_id[:16],
                source_path=p,
                harness=traj.harness,
                analysis=an,
                edited_files=edited,
            )
        )

    collisions = detect_transcript_collisions(snaps)
    if worktree_repo is not None:
        collisions.extend(detect_worktree_collisions(worktree_repo))
    return snaps, collisions


def swarm_snapshot_to_dict(
    snaps: list[WorkerSnapshot],
    collisions: list[FileCollision],
) -> dict[str, Any]:
    """Serialize a swarm snapshot and collision list into a clean JSON-ready dictionary."""
    workers: list[dict[str, Any]] = []
    for snap in snaps:
        an = snap.analysis
        last_d = an.decisions[-1] if an.decisions else None
        if an.first_abort_step is not None:
            status = "abort"
        elif an.first_checkpoint_step is not None:
            status = "ready"
        else:
            status = "healthy"
        fail_threshold: float | None = None
        if last_d is not None and math.isfinite(last_d.fail_threshold):
            fail_threshold = round(float(last_d.fail_threshold), 4)
        workers.append(
            {
                "worker_id": snap.worker_id,
                "harness": snap.harness,
                "n_steps": an.n_steps,
                "total_est_tokens": round(float(an.total_est_tokens), 1),
                "fail_score": round(float(last_d.fail_score), 4) if last_d else None,
                "fail_threshold": fail_threshold,
                "fail_p_value": round(float(last_d.fail_p_value), 4) if last_d else None,
                "status": status,
                "rollback_step": an.rollback_step,
                "edited_files": sorted(snap.edited_files),
            }
        )

    return {
        "workers": workers,
        "collisions": [
            {
                "path": c.path,
                "workers": list(c.workers),
                "source": c.source,
            }
            for c in collisions
        ],
    }


def render_swarm_panel(
    snaps: list[WorkerSnapshot],
    collisions: list[FileCollision],
) -> Panel:
    table = Table(title="Active Agent Workers", expand=True)
    table.add_column("Worker", style="bold")
    table.add_column("Harness")
    table.add_column("Steps", justify="right")
    table.add_column("Est. Tokens", justify="right")
    table.add_column("Fail Risk", justify="right")
    table.add_column("p-value", justify="right")
    table.add_column("Status")
    table.add_column("Edited Files", justify="right")

    for snap in snaps:
        an = snap.analysis
        last_d = an.decisions[-1] if an.decisions else None
        risk_str = f"{last_d.fail_score:.3f}/{last_d.fail_threshold:.2f}" if last_d else "-"
        pval_str = f"{last_d.fail_p_value:.3f}" if last_d else "-"
        if an.first_abort_step is not None:
            status = (
                f"[bold red]ABORT (step {an.first_abort_step}, rb->{an.rollback_step})[/bold red]"
            )
        elif an.first_checkpoint_step is not None:
            status = f"[bold cyan]READY (step {an.first_checkpoint_step})[/bold cyan]"
        else:
            status = "[green]HEALTHY[/green]"
        table.add_row(
            escape(snap.worker_id),
            snap.harness,
            str(an.n_steps),
            f"{an.total_est_tokens:,.0f}",
            risk_str,
            pval_str,
            status,
            str(len(snap.edited_files)),
        )

    grid = Table.grid(expand=True)
    grid.add_row(table)
    if collisions:
        col_lines = [
            f"[bold yellow]COLLISION[/bold yellow] ({c.source}): [bold]{escape(c.path)}[/bold] touched by {', '.join(escape(w) for w in c.workers)}"
            for c in collisions[:10]
        ]
        grid.add_row("")
        grid.add_row("\n".join(col_lines))
    else:
        grid.add_row("")
        grid.add_row("[green]No cross-worker file-edit collisions detected.[/green]")

    return Panel(grid, title="[bold]stopcast swarm monitor[/bold]", border_style="magenta")


def watch_swarm(
    paths: list[Path],
    *,
    bundle: TwoSidedStopcastBundle | None = None,
    alpha_abort: float | None = None,
    worktree_repo: Path | None = None,
    latest_turn_only: bool = True,
    poll_seconds: float = 2.0,
    max_polls: int | None = None,
) -> None:
    """Live-monitor multiple agent transcripts and Git worktrees simultaneously."""
    console = Console()
    polls = 0
    with Live(console=console, refresh_per_second=1) as live:
        while True:
            snaps, collisions = snapshot_swarm(
                paths,
                bundle=bundle,
                alpha_abort=alpha_abort,
                latest_turn_only=latest_turn_only,
                worktree_repo=worktree_repo,
            )
            live.update(render_swarm_panel(snaps, collisions))
            polls += 1
            if max_polls is not None and polls >= max_polls:
                break
            time.sleep(poll_seconds)
