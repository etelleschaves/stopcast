"""Live JSONL transcript watcher and post-mortem trajectory analyzer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.live import Live
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from stopcast.baselines import baseline_heuristic_loop_killer, baseline_positive_heuristic
from stopcast.checkpoint import CheckpointRecord, create_checkpoint
from stopcast.conformal import StepDecision
from stopcast.features import FEATURE_NAMES, PrefixTracker, extract_trajectory_features
from stopcast.model import TwoSidedStopcastBundle
from stopcast.parsers import detect_format, load_trajectory_file
from stopcast.schema import Trajectory


def find_latest_antigravity_transcript() -> Path | None:
    """Locate the most recently modified Antigravity transcript.jsonl on this machine."""
    root = Path.home() / ".gemini" / "antigravity" / "brain"
    if not root.exists():
        return None
    candidates = list(root.glob("*/.system_generated/logs/transcript.jsonl"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def find_latest_claude_code_transcript() -> Path | None:
    """Locate the most recently modified Claude Code session JSONL on this machine."""
    root = Path.home() / ".claude" / "projects"
    if not root.exists():
        return None
    candidates = list(root.glob("*/*.jsonl"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


@dataclass
class TrajectoryAnalysis:
    trajectory: Trajectory
    n_steps: int
    total_est_tokens: float
    decisions: list[StepDecision]
    first_abort_step: int | None
    first_checkpoint_step: int | None
    rollback_step: int | None
    divergence_step: int | None
    peak_fail_score: float
    peak_ready_score: float
    final_reasons: list[str]
    mode: str  # "conformal-ml" or "heuristic"
    metadata: dict[str, Any] = field(default_factory=dict)


def analyze_trajectory(
    traj: Trajectory,
    *,
    bundle: TwoSidedStopcastBundle | None = None,
    alpha_abort: float | None = None,
    alpha_positive: float | None = None,
) -> TrajectoryAnalysis:
    """Evaluate a trajectory step-by-step causally with two-sided conformal or heuristic rules."""
    X, _ = extract_trajectory_features(traj, exclude_finish=False)
    T = len(X)
    if T == 0:
        return TrajectoryAnalysis(
            trajectory=traj,
            n_steps=0,
            total_est_tokens=0.0,
            decisions=[],
            first_abort_step=None,
            first_checkpoint_step=None,
            rollback_step=None,
            divergence_step=None,
            peak_fail_score=0.0,
            peak_ready_score=0.0,
            final_reasons=[],
            mode="conformal-ml" if bundle is not None else "heuristic",
        )

    # Rebuild causal reasons per step via PrefixTracker
    tracker = PrefixTracker()
    reasons_by_step: list[list[str]] = []
    for step in traj.steps:
        tracker.update(step)
        reasons_by_step.append(tracker.explain_signals())

    decisions: list[StepDecision] = []
    first_abort: int | None = None
    first_ckpt: int | None = None
    rollback_step: int | None = None
    divergence_step: int | None = None

    if bundle is not None:
        fail_probs = bundle.predict_fail_probs(X)
        ready_probs = bundle.predict_ready_probs(X)
        abort_cal = bundle.abort_calibrator
        pos_cal = bundle.positive_calibrator

        # Allow overriding alpha on the fly if calibration scores were stored
        fail_thresh = abort_cal.threshold
        if alpha_abort is not None and len(abort_cal.cal_max_scores) > 0:
            n = len(abort_cal.cal_max_scores)
            k = int(np.ceil((1.0 - alpha_abort) * (n + 1)))
            fail_thresh = (
                float("inf")
                if k > n
                else float(np.partition(abort_cal.cal_max_scores, k - 1)[k - 1])
            )

        ready_thresh = pos_cal.threshold
        if alpha_positive is not None and len(pos_cal.cal_unready_max_scores) > 0:
            n = len(pos_cal.cal_unready_max_scores)
            k = int(np.ceil((1.0 - alpha_positive) * (n + 1)))
            ready_thresh = (
                float("inf")
                if k > n
                else float(np.partition(pos_cal.cal_unready_max_scores, k - 1)[k - 1])
            )

        fail_scores = abort_cal.score_trajectory(fail_probs)
        ready_scores = pos_cal.score_trajectory(ready_probs)

        running_max_fail = float("-inf")
        for t in range(T):
            fs = float(fail_scores[t])
            rs = float(ready_scores[t])
            if t >= abort_cal.min_step and fs > running_max_fail:
                running_max_fail = fs
            p_val = (
                abort_cal.conformal_p_value(running_max_fail) if t >= abort_cal.min_step else 1.0
            )

            dec: Any = "continue"
            rb: int | None = None
            div: int | None = None
            if t >= abort_cal.min_step and fs > fail_thresh:
                dec = "abort"
                attr = abort_cal.attribute_rollback_step(fail_probs, t)
                rb = attr["rollback_step"]
                div = attr["divergence_step"]
                if first_abort is None:
                    first_abort = t
                    rollback_step = rb
                    divergence_step = div
            elif t >= pos_cal.min_step and rs > ready_thresh:
                dec = "checkpoint"
                if first_ckpt is None:
                    first_ckpt = t

            decisions.append(
                StepDecision(
                    step_idx=t,
                    decision=dec,
                    fail_prob=float(fail_probs[t]),
                    fail_score=fs,
                    fail_threshold=float(fail_thresh),
                    fail_p_value=p_val,
                    ready_prob=float(ready_probs[t]),
                    ready_score=rs,
                    ready_threshold=float(ready_thresh),
                    rollback_step=rb,
                    divergence_step=div,
                    reasons=reasons_by_step[t],
                )
            )

        return TrajectoryAnalysis(
            trajectory=traj,
            n_steps=T,
            total_est_tokens=traj.total_est_tokens,
            decisions=decisions,
            first_abort_step=first_abort,
            first_checkpoint_step=first_ckpt,
            rollback_step=rollback_step,
            divergence_step=divergence_step,
            peak_fail_score=float(np.max(fail_scores)),
            peak_ready_score=float(np.max(ready_scores)),
            final_reasons=reasons_by_step[-1],
            mode="conformal-ml",
            metadata={
                "fail_threshold": fail_thresh,
                "ready_threshold": ready_thresh,
                "alpha_abort": alpha_abort or abort_cal.alpha,
                "alpha_positive": alpha_positive or pos_cal.alpha,
            },
        )

    # Heuristic fallback mode (no trained bundle required)
    h_abort = baseline_heuristic_loop_killer(X)
    h_ckpt = baseline_positive_heuristic(X)
    idx_err = FEATURE_NAMES.index("recent8_error_rate")
    idx_pass = FEATURE_NAMES.index("last_test_state")
    for t in range(T):
        fs = float(X[t, idx_err])
        rs = 1.0 if X[t, idx_pass] > 0 else 0.0
        dec = "continue"
        if h_abort is not None and t >= h_abort:
            dec = "abort"
        elif h_ckpt is not None and t >= h_ckpt:
            dec = "checkpoint"
        decisions.append(
            StepDecision(
                step_idx=t,
                decision=dec,
                fail_prob=fs,
                fail_score=fs,
                fail_threshold=1.0,
                fail_p_value=1.0,
                ready_prob=rs,
                ready_score=rs,
                ready_threshold=1.0,
                reasons=reasons_by_step[t],
            )
        )

    return TrajectoryAnalysis(
        trajectory=traj,
        n_steps=T,
        total_est_tokens=traj.total_est_tokens,
        decisions=decisions,
        first_abort_step=h_abort,
        first_checkpoint_step=h_ckpt,
        rollback_step=max(0, h_abort - 4) if h_abort is not None else None,
        divergence_step=h_abort,
        peak_fail_score=float(np.max(X[:, idx_err])),
        peak_ready_score=float(np.max(X[:, idx_pass] > 0)),
        final_reasons=reasons_by_step[-1],
        mode="heuristic",
    )


def render_live_panel(
    path: Path,
    analysis: TrajectoryAnalysis,
    checkpoints: list[CheckpointRecord],
) -> Panel:
    """Build a crisp Rich status panel for the live terminal watcher."""
    traj = analysis.trajectory
    last_dec = analysis.decisions[-1] if analysis.decisions else None
    status = "[bold green]HEALTHY[/bold green]"
    if analysis.first_abort_step is not None:
        status = (
            f"[bold red]ABORT / ESCALATE RECOMMENDED (step {analysis.first_abort_step})[/bold red]"
        )
    elif analysis.first_checkpoint_step is not None:
        status = f"[bold cyan]LOCK & CHECKPOINT READY (step {analysis.first_checkpoint_step})[/bold cyan]"

    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("Metric", style="bold dim", width=22)
    table.add_column("Value")

    table.add_row("Transcript", f"{path.name} ({traj.harness})")
    table.add_row("Controller Mode", analysis.mode)
    table.add_row("Status", status)
    table.add_row(
        "Steps / Est. Tokens",
        f"{analysis.n_steps} steps  |  {analysis.total_est_tokens:,.0f} est. tokens",
    )

    if last_dec is not None:
        table.add_row(
            "Failure Risk Score",
            f"{last_dec.fail_score:.3f} / thresh {last_dec.fail_threshold:.3f}  (conformal p={last_dec.fail_p_value:.3f})",
        )
        table.add_row(
            "Post-Solution Score",
            f"{last_dec.ready_score:.3f} / thresh {last_dec.ready_threshold:.3f}",
        )

    if analysis.rollback_step is not None:
        rb_step = (
            traj.steps[analysis.rollback_step] if analysis.rollback_step < len(traj.steps) else None
        )
        rb_desc = f"step {analysis.rollback_step}"
        if rb_step and rb_step.command_sig:
            rb_desc += f" ({escape(rb_step.command_sig)})"
        table.add_row("Rollback Target", f"[yellow]{rb_desc}[/yellow]")

    if analysis.final_reasons:
        table.add_row("Active Signals", escape("; ".join(analysis.final_reasons)))
    else:
        table.add_row("Active Signals", "None")

    if checkpoints:
        latest_ck = checkpoints[-1]
        table.add_row(
            "Git Checkpoints",
            f"{len(checkpoints)} saved — latest {latest_ck.sha[:10]} (step {latest_ck.step_idx}, {escape(latest_ck.reason)})",
        )

    # Show last 5 steps compactly
    if traj.steps:
        tail_lines: list[str] = []
        for s in traj.steps[-5:]:
            flag = (
                "[red]ERR[/red]"
                if s.has_error
                else ("[green]PASS[/green]" if s.test_outcome == "pass" else "ok")
            )
            sig = escape((s.command_sig or s.tool_name)[:62])
            tail_lines.append(f"  #{s.step_idx:<3d} \\[{s.action_kind:<5s}] {flag}  {sig}")
        table.add_row("Recent Steps", "\n".join(tail_lines))

    return Panel(table, title="[bold]stopcast live monitor[/bold]", border_style="blue")


def watch_transcript(
    path: str | Path,
    *,
    bundle: TwoSidedStopcastBundle | None = None,
    repo_path: str | Path | None = None,
    poll_seconds: float = 1.0,
    alpha_abort: float | None = None,
    alpha_positive: float | None = None,
    latest_turn_only: bool = True,
    max_polls: int | None = None,
) -> None:
    """Tail a live agent JSONL transcript and optionally create non-destructive Git checkpoints."""
    p = Path(path)
    console = Console()
    fmt = detect_format(p)
    checkpoints: list[CheckpointRecord] = []
    last_ckpt_step = -1
    last_mtime = -1.0
    last_size = -1
    polls = 0

    with Live(console=console, refresh_per_second=2) as live:
        while True:
            if p.exists():
                st = p.stat()
                if st.st_mtime != last_mtime or st.st_size != last_size:
                    last_mtime = st.st_mtime
                    last_size = st.st_size
                    if fmt == "unknown":
                        fmt = detect_format(p)
                    if fmt != "unknown":
                        traj = load_trajectory_file(p, fmt=fmt, latest_turn_only=latest_turn_only)
                        analysis = analyze_trajectory(
                            traj,
                            bundle=bundle,
                            alpha_abort=alpha_abort,
                            alpha_positive=alpha_positive,
                        )
                        # Non-destructive Git checkpoint on green tests or positive conformal trigger
                        if repo_path is not None and traj.steps:
                            cur_idx = traj.steps[-1].step_idx
                            last_step = traj.steps[-1]
                            should_ckpt_reason: str | None = None
                            if cur_idx > last_ckpt_step:
                                if last_step.test_outcome == "pass":
                                    should_ckpt_reason = "tests_green"
                                elif (
                                    analysis.decisions
                                    and analysis.decisions[-1].decision == "checkpoint"
                                ):
                                    should_ckpt_reason = "conformal_positive_ready"
                            if should_ckpt_reason is not None:
                                rec = create_checkpoint(
                                    repo_path, step_idx=cur_idx, reason=should_ckpt_reason
                                )
                                if rec is not None:
                                    checkpoints.append(rec)
                                    last_ckpt_step = cur_idx

                        live.update(render_live_panel(p, analysis, checkpoints))

            polls += 1
            if max_polls is not None and polls >= max_polls:
                break
            time.sleep(poll_seconds)
