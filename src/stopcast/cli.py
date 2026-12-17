"""Command-line interface for stopcast."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from stopcast import __version__
from stopcast.benchmark import run_full_benchmark
from stopcast.checkpoint import diff_checkpoint, list_checkpoints, restore_checkpoint
from stopcast.conformal import ConformalAbortCalibrator
from stopcast.features import extract_trajectory_features
from stopcast.hooks import claude_hook_settings_snippet, run_claude_hook_stdin
from stopcast.model import TwoSidedStopcastBundle
from stopcast.parsers import detect_format, load_trajectory_file
from stopcast.parsers.antigravity import iter_antigravity_turns
from stopcast.parsers.claude_code import iter_claude_code_turns
from stopcast.plots import generate_all_plots
from stopcast.swarm import (
    find_recent_antigravity_transcripts,
    find_recent_claude_transcripts,
    render_swarm_panel,
    snapshot_swarm,
    swarm_snapshot_to_dict,
    watch_swarm,
)
from stopcast.watcher import (
    analyze_trajectory,
    find_latest_antigravity_transcript,
    find_latest_claude_code_transcript,
    render_live_panel,
    watch_transcript,
)

app = typer.Typer(
    name="stopcast",
    help="Selection-safe conformal stopping, rollback attribution, and git checkpointing for coding agents.",
    no_args_is_help=True,
)
console = Console()

DEFAULT_BUNDLE = Path("artifacts/stopcast_openhands.joblib")
DEFAULT_JSON_BUNDLE = Path("artifacts/stopcast_default_conformal.json")
USER_CONFIG_DIR = Path.home() / ".stopcast"


def _load_optional_bundle(
    bundle_path: Path | None, *, harness: str | None = None
) -> TwoSidedStopcastBundle | None:
    if bundle_path is not None:
        return TwoSidedStopcastBundle.load(bundle_path) if bundle_path.exists() else None
    candidates: list[Path] = []
    if harness:
        candidates.append(USER_CONFIG_DIR / f"{harness}.json")
    candidates.extend(
        [
            DEFAULT_BUNDLE,
            DEFAULT_JSON_BUNDLE,
            Path(__file__).resolve().parents[2] / DEFAULT_JSON_BUNDLE,
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return TwoSidedStopcastBundle.load(candidate)
    try:
        pkg_file = resources.files("stopcast.data").joinpath("default_conformal.json")
        if pkg_file.is_file():
            return TwoSidedStopcastBundle.load(Path(str(pkg_file)))
    except Exception:
        pass
    return None


def _resolve_transcript_path(
    path: Path | None,
    latest_antigravity: bool,
    latest_claude: bool,
) -> Path:
    if path is not None:
        return path
    if latest_antigravity:
        found = find_latest_antigravity_transcript()
        if found is None:
            raise typer.BadParameter(
                "No Antigravity transcript.jsonl found under ~/.gemini/antigravity/brain"
            )
        return found
    if latest_claude:
        found = find_latest_claude_code_transcript()
        if found is None:
            raise typer.BadParameter("No Claude Code session JSONL found under ~/.claude/projects")
        return found
    raise typer.BadParameter(
        "Provide a transcript path, or pass --latest-antigravity / --latest-claude"
    )


@app.command()
def analyze(
    path: Path | None = typer.Argument(None, help="Path to an agent transcript (.jsonl or .json)."),
    latest_antigravity: bool = typer.Option(
        False, "--latest-antigravity", help="Use latest local Antigravity transcript."
    ),
    latest_claude: bool = typer.Option(
        False, "--latest-claude", help="Use latest local Claude Code session."
    ),
    latest_turn: bool = typer.Option(
        False, "--latest-turn", help="Analyze only the latest user turn in a multi-turn session."
    ),
    bundle: Path | None = typer.Option(
        None, "--bundle", help="Trained stopcast .joblib or .json bundle."
    ),
    alpha: float | None = typer.Option(
        None, "--alpha", help="Override target false-abort rate alpha."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print machine-readable JSON summary."),
) -> None:
    """Run causal post-mortem analysis, conformal scoring, and rollback attribution on a transcript."""
    target = _resolve_transcript_path(path, latest_antigravity, latest_claude)
    traj = load_trajectory_file(target, latest_turn_only=latest_turn)
    loaded_bundle = _load_optional_bundle(bundle, harness=traj.harness)
    analysis = analyze_trajectory(traj, bundle=loaded_bundle, alpha_abort=alpha)

    if as_json:
        last_d = analysis.decisions[-1] if analysis.decisions else None
        payload = {
            "path": str(target),
            "harness": traj.harness,
            "model": traj.model,
            "mode": analysis.mode,
            "n_steps": analysis.n_steps,
            "total_est_tokens": round(analysis.total_est_tokens, 1),
            "first_abort_step": analysis.first_abort_step,
            "first_checkpoint_step": analysis.first_checkpoint_step,
            "rollback_step": analysis.rollback_step,
            "divergence_step": analysis.divergence_step,
            "peak_fail_score": round(analysis.peak_fail_score, 4),
            "peak_ready_score": round(analysis.peak_ready_score, 4),
            "final_fail_p_value": round(last_d.fail_p_value, 4) if last_d else 1.0,
            "active_signals": analysis.final_reasons,
        }
        console.print_json(json.dumps(payload))
        return

    console.print(render_live_panel(target, analysis, []))


@app.command()
def watch(
    path: Path | None = typer.Argument(None, help="Path to live agent transcript (.jsonl)."),
    latest_antigravity: bool = typer.Option(
        False, "--latest-antigravity", help="Tail latest Antigravity transcript."
    ),
    latest_claude: bool = typer.Option(
        False, "--latest-claude", help="Tail latest Claude Code transcript."
    ),
    repo: Path | None = typer.Option(
        None, "--repo", help="Git repo to snapshot non-destructively on green tests / ready state."
    ),
    bundle: Path | None = typer.Option(
        None, "--bundle", help="Trained stopcast .joblib or .json bundle."
    ),
    alpha: float | None = typer.Option(
        None, "--alpha", help="Override target false-abort rate alpha."
    ),
    full_session: bool = typer.Option(
        False,
        "--full-session",
        help="Monitor full multi-turn session instead of only the latest user turn.",
    ),
    poll: float = typer.Option(1.0, "--poll", help="Polling interval in seconds."),
) -> None:
    """Monitor a live coding-agent session with real-time conformal alerts and git checkpointing."""
    target = _resolve_transcript_path(path, latest_antigravity, latest_claude)
    fmt = detect_format(target)
    loaded_bundle = _load_optional_bundle(bundle, harness=None if fmt == "unknown" else fmt)
    watch_transcript(
        target,
        bundle=loaded_bundle,
        repo_path=repo,
        poll_seconds=poll,
        alpha_abort=alpha,
        latest_turn_only=not full_session,
    )


@app.command()
def benchmark(
    openhands_parquet: Path = typer.Option(
        ..., "--openhands", help="Path to nebius/SWE-rebench-openhands-trajectories Parquet."
    ),
    swe_smith: list[Path] = typer.Option(
        [], "--swe-smith", help="Optional SWE-smith Parquet shard(s) for OOD shift evaluation."
    ),
    openhands_limit: int | None = typer.Option(
        None, "--openhands-limit", help="Optional cap on OpenHands trajectories."
    ),
    swe_smith_limit: int | None = typer.Option(
        None, "--swe-smith-limit", help="Optional cap on SWE-smith trajectories."
    ),
    save_bundle: Path = typer.Option(
        DEFAULT_BUNDLE, "--save-bundle", help="Where to save calibrated .joblib bundle."
    ),
    save_json_bundle: Path = typer.Option(
        DEFAULT_JSON_BUNDLE,
        "--save-json-bundle",
        help="Where to save zero-pickle JSON conformal bundle.",
    ),
    save_report: Path = typer.Option(
        Path("artifacts/benchmark_report.json"), "--save-report", help="Where to save JSON report."
    ),
) -> None:
    """Train on repo-grouped OpenHands trajectories and run unseen-repo + OOD benchmarks."""
    report = run_full_benchmark(
        openhands_parquet,
        swe_smith_parquets=swe_smith or None,
        openhands_limit=openhands_limit,
        swe_smith_limit=swe_smith_limit,
        save_bundle_path=save_bundle,
        save_json_bundle_path=save_json_bundle,
        save_report_path=save_report,
    )
    table = Table(title="Unseen-Repo Negative Stopping Benchmark (SWE-rebench OpenHands)")
    table.add_column("Policy")
    table.add_column("Target a", justify="right")
    table.add_column("False Abort", justify="right")
    table.add_column("Fail Recall", justify="right")
    table.add_column("Fail Steps Saved", justify="right")
    table.add_column("Total Tokens Saved", justify="right")
    for row in report["unseen_repo_negative_policies"]:
        ta = f"{row['target_alpha']:.2f}" if row["target_alpha"] is not None else "-"
        table.add_row(
            row["policy"],
            ta,
            f"{100 * row['false_abort_rate']:.2f}%",
            f"{100 * row['true_abort_recall']:.1f}%",
            f"{row['failed_steps_saved_pct']:.1f}%",
            f"{row['total_tokens_saved_pct']:.1f}%",
        )
    console.print(table)
    generate_all_plots(save_report, save_report.parent)
    console.print(f"[green]Saved bundle -> {save_bundle}  |  Report -> {save_report}[/green]")


@app.command()
def checkpoints(
    repo: Path = typer.Argument(Path("."), help="Git repository path."),
) -> None:
    """List non-destructive stopcast checkpoints recorded in a Git repository."""
    recs = list_checkpoints(repo)
    if not recs:
        console.print("[yellow]No stopcast checkpoints found in this repository.[/yellow]")
        return
    table = Table(title=f"stopcast Git Checkpoints ({repo})")
    table.add_column("SHA")
    table.add_column("Step", justify="right")
    table.add_column("Reason")
    table.add_column("Created At")
    for r in recs:
        table.add_row(r.sha[:12], str(r.step_idx), r.reason, r.created_at)
    console.print(table)


@app.command()
def restore(
    sha: str = typer.Argument(..., help="Checkpoint commit SHA from `stopcast checkpoints`."),
    repo: Path = typer.Option(Path("."), "--repo", help="Git repository path."),
    apply: bool = typer.Option(
        False, "--apply", help="Apply restore to working tree (default: dry-run diff stat)."
    ),
) -> None:
    """Inspect diff or restore files from a non-destructive stopcast Git checkpoint."""
    if not apply:
        console.print(diff_checkpoint(repo, sha) or "(working tree matches checkpoint)")
        console.print("[dim]Pass --apply to restore this checkpoint into your working tree.[/dim]")
        return
    restore_checkpoint(repo, sha)
    console.print(f"[green]Restored working tree from checkpoint {sha[:12]}[/green]")


@app.command()
def recalibrate(
    antigravity: bool = typer.Option(
        False, "--antigravity", help="Recalibrate on local Antigravity transcripts."
    ),
    claude: bool = typer.Option(
        False, "--claude", help="Recalibrate on local Claude Code session logs."
    ),
    paths: list[Path] = typer.Option(
        [], "--path", help="Explicit transcript file(s) to recalibrate on."
    ),
    alpha: float = typer.Option(0.05, "--alpha", help="Target false-abort rate alpha."),
    coding_only: bool = typer.Option(
        True,
        "--coding-only/--all-turns",
        help="Include only turns that edited files or ran tests (avoids pure chat/web turns).",
    ),
    min_steps: int = typer.Option(8, "--min-steps", help="Minimum step count per turn."),
    base_bundle: Path | None = typer.Option(
        None, "--base-bundle", help="Base JSON bundle whose weights stay frozen."
    ),
    out: Path | None = typer.Option(
        None, "--out", help="Output path (defaults to ~/.stopcast/<harness>.json)."
    ),
) -> None:
    """1-parameter selection-safe threshold recalibration on your local agent logs."""
    harness = "custom"
    turns = []

    if antigravity:
        harness = "antigravity"
        root = Path.home() / ".gemini" / "antigravity" / "brain"
        for f in sorted(root.glob("*/.system_generated/logs/transcript.jsonl")):
            turns.extend(iter_antigravity_turns(f, min_steps=min_steps))
    elif claude:
        harness = "claude-code"
        root = Path.home() / ".claude" / "projects"
        for f in sorted(root.glob("*/*.jsonl")):
            turns.extend(iter_claude_code_turns(f, min_steps=min_steps))
    elif paths:
        for p in paths:
            fmt = detect_format(p)
            if fmt == "antigravity":
                turns.extend(iter_antigravity_turns(p, min_steps=min_steps))
                harness = "antigravity"
            elif fmt == "claude-code":
                turns.extend(iter_claude_code_turns(p, min_steps=min_steps))
                harness = "claude-code"
            else:
                t = load_trajectory_file(p)
                if t.n_steps >= min_steps:
                    turns.append(t)
    else:
        raise typer.BadParameter("Pass --antigravity, --claude, or at least one --path")

    if coding_only:
        turns = [t for t in turns if any(s.action_kind in ("edit", "test") for s in t.steps)]

    if len(turns) < 10:
        raise typer.BadParameter(
            f"Need at least 10 calibration turns for alpha={alpha}; found only {len(turns)}."
        )

    bundle = _load_optional_bundle(base_bundle)
    if bundle is None:
        raise typer.BadParameter("Could not load base conformal bundle.")

    old_thresh = bundle.abort_calibrator.threshold
    probs_list = []
    for t in turns:
        X, _ = extract_trajectory_features(t, exclude_finish=False)
        probs_list.append(bundle.predict_fail_probs(X))

    new_cal = ConformalAbortCalibrator(
        alpha=alpha,
        min_step=bundle.abort_calibrator.min_step,
        ema_beta=bundle.abort_calibrator.ema_beta,
        early_damping=bundle.abort_calibrator.early_damping,
    ).fit(probs_list, np.ones(len(probs_list), dtype=bool))

    bundle.abort_calibrator = new_cal
    bundle.metadata["recalibrated_harness"] = harness
    bundle.metadata["recalibrated_n_turns"] = len(turns)
    bundle.metadata["recalibrated_alpha"] = alpha

    target_out = out or (USER_CONFIG_DIR / f"{harness}.json")
    bundle.save(target_out)
    console.print(
        f"[green]Recalibrated {harness} threshold on {len(turns)} local turns "
        f"(alpha={alpha:.2f}): {old_thresh:.3f} -> {new_cal.threshold:.3f}[/green]\n"
        f"Saved to [bold]{target_out}[/bold] (auto-loaded by `stopcast watch` & `analyze`)."
    )


@app.command()
def swarm(
    paths: list[Path] = typer.Argument(None, help="Transcript paths to monitor concurrently."),
    antigravity_recent: int = typer.Option(
        0, "--antigravity-recent", help="Monitor the N most recent Antigravity sessions."
    ),
    claude_recent: int = typer.Option(
        0, "--claude-recent", help="Monitor the N most recent Claude Code sessions."
    ),
    worktrees: Path | None = typer.Option(
        None,
        "--worktrees",
        help="Git repo to scan across all linked worktrees for file collisions.",
    ),
    bundle: Path | None = typer.Option(None, "--bundle", help="Conformal bundle path."),
    alpha: float | None = typer.Option(None, "--alpha", help="Override target alpha."),
    once: bool = typer.Option(False, "--once", help="Render a single snapshot and exit."),
    as_json: bool = typer.Option(
        False, "--json", help="Print machine-readable JSON snapshot (implies --once)."
    ),
    poll: float = typer.Option(2.0, "--poll", help="Polling interval in seconds."),
) -> None:
    """Monitor multiple parallel agent sessions and detect cross-worker file collisions."""
    targets: list[Path] = list(paths or [])
    harness_hint: str | None = None
    if antigravity_recent > 0:
        targets.extend(find_recent_antigravity_transcripts(limit=antigravity_recent))
        harness_hint = "antigravity"
    if claude_recent > 0:
        targets.extend(find_recent_claude_transcripts(limit=claude_recent))
        harness_hint = harness_hint or "claude-code"

    if not targets and worktrees is None:
        raise typer.BadParameter(
            "Provide transcript paths, --antigravity-recent N, --claude-recent N, or --worktrees <repo>"
        )

    if harness_hint is None and targets:
        detected = detect_format(targets[0])
        if detected != "unknown":
            harness_hint = detected

    loaded = _load_optional_bundle(bundle, harness=harness_hint)
    if once or as_json:
        snaps, cols = snapshot_swarm(
            targets, bundle=loaded, alpha_abort=alpha, worktree_repo=worktrees
        )
        if as_json:
            console.print_json(json.dumps(swarm_snapshot_to_dict(snaps, cols)))
        else:
            console.print(render_swarm_panel(snaps, cols))
        return

    watch_swarm(
        targets,
        bundle=loaded,
        alpha_abort=alpha,
        worktree_repo=worktrees,
        poll_seconds=poll,
    )


@app.command("hook-claude")
def hook_claude(
    checkpoint: bool = typer.Option(
        True,
        "--checkpoint/--no-checkpoint",
        help="Automatically snapshot Git working tree on green tests.",
    ),
    bundle: Path | None = typer.Option(None, "--bundle", help="Conformal bundle path."),
    alpha: float | None = typer.Option(None, "--alpha", help="Override target alpha."),
) -> None:
    """Claude Code PostToolUse hook entrypoint (reads event JSON from stdin)."""
    loaded = _load_optional_bundle(bundle, harness="claude-code")
    resp = run_claude_hook_stdin(bundle=loaded, checkpoint=checkpoint, alpha=alpha)
    if resp:
        typer.echo(json.dumps(resp))


@app.command("print-claude-hook")
def print_claude_hook(
    checkpoint: bool = typer.Option(True, "--checkpoint/--no-checkpoint"),
) -> None:
    """Print the ~/.claude/settings.json PostToolUse hook configuration snippet."""
    typer.echo(json.dumps(claude_hook_settings_snippet(checkpoint=checkpoint), indent=2))


@app.command()
def version() -> None:
    """Print the installed stopcast version."""
    typer.echo(f"stopcast {__version__}")
