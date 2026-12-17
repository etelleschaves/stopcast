"""Drop-in Claude Code PostToolUse hook integration for stopcast."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from stopcast.checkpoint import create_checkpoint, list_checkpoints
from stopcast.model import TwoSidedStopcastBundle
from stopcast.parsers import load_trajectory_file
from stopcast.watcher import analyze_trajectory


def claude_hook_settings_snippet(*, checkpoint: bool = True) -> dict[str, Any]:
    """Return a ready-to-paste ~/.claude/settings.json PostToolUse hook snippet."""
    cmd = "stopcast hook-claude --checkpoint" if checkpoint else "stopcast hook-claude"
    return {
        "hooks": {
            "PostToolUse": [
                {
                    "matcher": "Edit|MultiEdit|Write|Bash",
                    "hooks": [
                        {
                            "type": "command",
                            "command": cmd,
                        }
                    ],
                }
            ]
        }
    }


def handle_claude_post_tool_use(
    payload: dict[str, Any],
    *,
    bundle: TwoSidedStopcastBundle | None = None,
    checkpoint: bool = True,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Process one Claude Code PostToolUse JSON payload and return optional hook response.

    - Creates a non-destructive Git snapshot whenever the latest step passes tests
      or triggers the positive conformal checkpoint guard.
    - Emits a concise systemMessage warning if the selection-safe conformal abort
      threshold is crossed, including rollback step and latest checkpoint SHA.
    """
    transcript_raw = payload.get("transcript_path")
    cwd_raw = payload.get("cwd")
    if not transcript_raw:
        return {}

    transcript_path = Path(str(transcript_raw))
    if not transcript_path.exists():
        return {}

    traj = load_trajectory_file(transcript_path, fmt="claude-code", latest_turn_only=True)
    if traj.n_steps == 0:
        return {}

    analysis = analyze_trajectory(traj, bundle=bundle, alpha_abort=alpha)
    last_step = traj.steps[-1]
    last_dec = analysis.decisions[-1] if analysis.decisions else None

    created_sha: str | None = None
    if checkpoint and cwd_raw:
        reason: str | None = None
        if last_step.test_outcome == "pass":
            reason = "tests_green"
        elif last_dec is not None and last_dec.decision == "checkpoint":
            reason = "conformal_positive_ready"
        if reason is not None:
            rec = create_checkpoint(Path(str(cwd_raw)), step_idx=last_step.step_idx, reason=reason)
            if rec is not None:
                created_sha = rec.sha

    if last_dec is not None and last_dec.decision == "abort":
        notes = [
            f"[stopcast] Conformal abort signal at step {last_dec.step_idx} "
            f"(risk={last_dec.fail_score:.3f} > thresh={last_dec.fail_threshold:.3f}, "
            f"conformal p={last_dec.fail_p_value:.3f})."
        ]
        if analysis.rollback_step is not None:
            notes.append(f"Suggested rollback step: {analysis.rollback_step}.")
        if analysis.final_reasons:
            notes.append("Signals: " + "; ".join(analysis.final_reasons) + ".")
        if cwd_raw:
            cks = list_checkpoints(Path(str(cwd_raw)))
            if cks:
                latest_ck = cks[-1]
                notes.append(
                    f"Last green Git checkpoint: {latest_ck.sha[:12]} "
                    f"(step {latest_ck.step_idx}; restore with `stopcast restore {latest_ck.sha[:12]} --apply`)."
                )
        msg = " ".join(notes)
        return {
            "continue": True,
            "systemMessage": msg,
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": msg,
            },
        }

    if created_sha is not None:
        return {
            "continue": True,
            "systemMessage": f"[stopcast] Saved non-destructive Git checkpoint {created_sha[:12]} at step {last_step.step_idx}.",
        }
    return {}


def run_claude_hook_stdin(
    *,
    bundle: TwoSidedStopcastBundle | None = None,
    checkpoint: bool = True,
    alpha: float | None = None,
) -> dict[str, Any]:
    """Read Claude Code hook JSON from stdin and return response dict."""
    raw = sys.stdin.read().strip()
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}
    return handle_claude_post_tool_use(payload, bundle=bundle, checkpoint=checkpoint, alpha=alpha)
