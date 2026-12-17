"""Parser for Antigravity JSONL transcripts (~/.gemini/antigravity/brain/*/transcript.jsonl)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stopcast.parsers._common import (
    canonical_command_sig,
    classify_observation,
    is_read_shell_command,
    is_test_command,
    is_test_path,
    normalize_path,
)
from stopcast.schema import ActionKind, Trajectory, TrajectoryStep

_READ_TOOLS = {
    "read_file",
    "view_file",
    "list_dir",
    "find_by_name",
    "grep_search",
    "search_web",
    "list_resources",
    "read_resource",
}
_EDIT_TOOLS = {
    "edit_file",
    "write_file",
    "replace_file_content",
    "multi_replace_file_content",
}
_THINK_TOOLS = {
    "update_steps",
    "update_focus",
    "ask_question",
}


def _unquote_arg(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded.strip() or None
        except Exception:
            return s[1:-1].strip() or None
    return s or None


def _classify_ag_tool(tc: dict[str, Any]) -> tuple[ActionKind, str, str | None, str | None, int]:
    name = str(tc.get("name") or tc.get("tool") or "unknown")
    args = tc.get("arguments") or tc.get("args") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        args = {}

    path = normalize_path(
        _unquote_arg(args.get("Path") or args.get("path") or args.get("TargetFile"))
    )
    cmd = _unquote_arg(args.get("CommandLine") or args.get("command"))

    if name in _READ_TOOLS:
        return "read", name, path, None, 0
    if name in _EDIT_TOOLS:
        edit_chars = (
            len(str(args.get("Content") or ""))
            + len(str(args.get("Replacement") or ""))
            + len(str(args.get("Target") or ""))
        )
        return "edit", name, path, None, edit_chars
    if name == "run_command":
        if is_test_command(cmd):
            kind: ActionKind = "test"
        elif is_read_shell_command(cmd):
            kind = "read"
        else:
            kind = "exec"
        return kind, name, None, cmd, 0
    if name in _THINK_TOOLS:
        return "think", name, None, None, 0
    return "other", name, path, cmd, 0


def parse_antigravity_events(
    events: list[dict[str, Any]],
    *,
    trajectory_id: str = "antigravity",
    latest_turn_only: bool = False,
) -> Trajectory:
    """Convert Antigravity transcript.jsonl records into a normalized Trajectory."""
    if latest_turn_only and events:
        last_user_idx = -1
        for i, ev in enumerate(events):
            if isinstance(ev, dict) and ev.get("type") == "USER_INPUT":
                last_user_idx = i
        if last_user_idx >= 0:
            events = events[last_user_idx:]

    steps: list[TrajectoryStep] = []
    model_name: str | None = None
    # Queue of step indices emitted in the latest PLANNER_RESPONSE awaiting GENERIC observations
    pending_steps: list[int] = []

    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev_type = str(ev.get("type") or "")
        if ev.get("model") and not model_name:
            model_name = str(ev["model"])

        if ev_type == "PLANNER_RESPONSE":
            tcs = ev.get("tool_calls") or []
            tokens_in = ev.get("input_tokens")
            tokens_out = ev.get("output_tokens")
            thinking = str(ev.get("thinking") or "")
            content = str(ev.get("content") or "")
            base_chars = len(thinking) + len(content)

            if not tcs:
                if base_chars > 0:
                    steps.append(
                        TrajectoryStep(
                            step_idx=len(steps),
                            action_kind="finish" if content and not thinking else "think",
                            tool_name="planner_response",
                            command_sig="think:planner",
                            assistant_chars=base_chars,
                            tokens_in=int(tokens_in) if tokens_in is not None else None,
                            tokens_out=int(tokens_out) if tokens_out is not None else None,
                        )
                    )
                continue

            n_tcs = len(tcs)
            per_tc_out = int(tokens_out / n_tcs) if isinstance(tokens_out, (int, float)) else None
            for i, tc in enumerate(tcs):
                if not isinstance(tc, dict):
                    continue
                kind, tool_name, target_path, command, edit_chars = _classify_ag_tool(tc)
                is_t_edit = kind == "edit" and is_test_path(target_path)
                is_s_edit = kind == "edit" and not is_t_edit
                step_idx = len(steps)
                steps.append(
                    TrajectoryStep(
                        step_idx=step_idx,
                        action_kind=kind,
                        tool_name=tool_name,
                        target_path=target_path,
                        command=command,
                        command_sig=canonical_command_sig(kind, target_path, command),
                        is_source_edit=is_s_edit,
                        is_test_edit=is_t_edit,
                        edit_chars=edit_chars,
                        assistant_chars=(base_chars if i == 0 else 0) + len(json.dumps(tc)),
                        tokens_in=int(tokens_in) if (i == 0 and tokens_in is not None) else None,
                        tokens_out=per_tc_out,
                    )
                )
                pending_steps.append(step_idx)

        elif ev_type in ("GENERIC", "ERROR_MESSAGE"):
            obs = str(ev.get("content") or "")
            explicit_exit = ev.get("exit_code")
            if pending_steps:
                idx = pending_steps.pop(0)
                step = steps[idx]
                step.obs_chars += len(obs)
                exit_code, test_outcome, error_sig, has_error = classify_observation(
                    step.action_kind,
                    obs,
                    explicit_exit_code=int(explicit_exit) if explicit_exit is not None else None,
                )
                if ev_type == "ERROR_MESSAGE":
                    has_error = True
                    error_sig = error_sig or "ErrorMessage"
                step.exit_code = exit_code
                step.test_outcome = test_outcome
                step.error_sig = error_sig
                step.has_error = has_error

    return Trajectory(
        trajectory_id=trajectory_id,
        harness="antigravity",
        steps=steps,
        model=model_name,
    )


def parse_antigravity_jsonl(path: str | Path, *, latest_turn_only: bool = False) -> Trajectory:
    """Parse an Antigravity transcript.jsonl file on disk."""
    p = Path(path)
    events: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    conv_id = (
        p.parents[2].name
        if len(p.parents) >= 3 and p.parents[1].name == ".system_generated"
        else p.stem
    )
    return parse_antigravity_events(
        events,
        trajectory_id=conv_id,
        latest_turn_only=latest_turn_only,
    )


def iter_antigravity_turns(path: str | Path, *, min_steps: int = 4) -> list[Trajectory]:
    """Split a multi-turn Antigravity transcript.jsonl into individual user-turn Trajectories."""
    p = Path(path)
    events: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not events:
        return []
    conv_id = (
        p.parents[2].name
        if len(p.parents) >= 3 and p.parents[1].name == ".system_generated"
        else p.stem
    )
    starts = [
        i for i, ev in enumerate(events) if isinstance(ev, dict) and ev.get("type") == "USER_INPUT"
    ]
    if not starts:
        starts = [0]
    out: list[Trajectory] = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(events)
        traj = parse_antigravity_events(events[s:e], trajectory_id=f"{conv_id[:12]}#t{k}")
        if traj.n_steps >= min_steps:
            out.append(traj)
    return out
