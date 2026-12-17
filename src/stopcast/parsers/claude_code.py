"""Parser for Claude Code session JSONL logs (~/.claude/projects/*/*.jsonl)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stopcast.parsers._common import (
    canonical_command_sig,
    classify_observation,
    flatten_content,
    is_read_shell_command,
    is_test_command,
    is_test_path,
    normalize_path,
)
from stopcast.schema import ActionKind, Trajectory, TrajectoryStep

_CLAUDE_READ = {"Read", "Glob", "Grep", "LS", "WebFetch", "WebSearch"}
_CLAUDE_EDIT = {"Edit", "MultiEdit", "Write", "NotebookEdit"}


def _classify_claude_tool(
    name: str, tool_input: dict[str, Any]
) -> tuple[ActionKind, str | None, str | None, int]:
    path = normalize_path(
        tool_input.get("file_path") or tool_input.get("path") or tool_input.get("notebook_path")
    )
    if name in _CLAUDE_READ:
        return "read", path, None, 0
    if name in _CLAUDE_EDIT:
        edit_chars = (
            len(str(tool_input.get("new_string") or ""))
            + len(str(tool_input.get("old_string") or ""))
            + len(str(tool_input.get("content") or ""))
        )
        return "edit", path, None, edit_chars
    if name == "Bash":
        cmd = str(tool_input.get("command") or "").strip() or None
        if is_test_command(cmd):
            kind: ActionKind = "test"
        elif is_read_shell_command(cmd):
            kind = "read"
        else:
            kind = "exec"
        return kind, None, cmd, 0
    if name in ("TodoWrite", "Task", "Agent"):
        return "think", None, None, 0
    return "other", path, str(tool_input.get("command") or "") or None, 0


def _is_human_prompt_event(ev: dict[str, Any]) -> bool:
    msg = ev.get("message") if isinstance(ev.get("message"), dict) else ev
    role = msg.get("role") or ev.get("type")
    if role != "user":
        return False
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return True
    if isinstance(content, list):
        has_tool_result = any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        )
        has_text = any(isinstance(b, dict) and b.get("type") == "text" for b in content)
        return has_text and not has_tool_result
    return False


def parse_claude_code_events(
    events: list[dict[str, Any]],
    *,
    trajectory_id: str = "claude-code",
    latest_turn_only: bool = False,
) -> Trajectory:
    """Convert Claude Code session JSONL records into a normalized Trajectory."""
    if latest_turn_only and events:
        last_user_idx = -1
        for i, ev in enumerate(events):
            if isinstance(ev, dict) and _is_human_prompt_event(ev):
                last_user_idx = i
        if last_user_idx >= 0:
            events = events[last_user_idx:]

    steps: list[TrajectoryStep] = []
    pending_by_tool_use_id: dict[str, int] = {}
    model_name: str | None = None

    for ev in events:
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get("type")
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else ev
        role = msg.get("role") or ev_type
        content = msg.get("content")
        usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
        if msg.get("model") and not model_name:
            model_name = str(msg["model"])

        if role == "assistant" and isinstance(content, list):
            tokens_in = usage.get("input_tokens")
            tokens_out = usage.get("output_tokens")
            text_chars = sum(
                len(str(b.get("text") or b.get("thinking") or ""))
                for b in content
                if isinstance(b, dict) and b.get("type") in ("text", "thinking")
            )
            tool_blocks = [
                b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"
            ]
            if not tool_blocks:
                continue

            per_out = (
                int(tokens_out / len(tool_blocks)) if isinstance(tokens_out, (int, float)) else None
            )
            for i, block in enumerate(tool_blocks):
                name = str(block.get("name") or "unknown")
                tool_input = block.get("input") if isinstance(block.get("input"), dict) else {}
                kind, target_path, command, edit_chars = _classify_claude_tool(name, tool_input)
                is_t_edit = kind == "edit" and is_test_path(target_path)
                is_s_edit = kind == "edit" and not is_t_edit
                step_idx = len(steps)
                steps.append(
                    TrajectoryStep(
                        step_idx=step_idx,
                        action_kind=kind,
                        tool_name=name,
                        target_path=target_path,
                        command=command,
                        command_sig=canonical_command_sig(kind, target_path, command),
                        is_source_edit=is_s_edit,
                        is_test_edit=is_t_edit,
                        edit_chars=edit_chars,
                        assistant_chars=(text_chars if i == 0 else 0) + len(json.dumps(tool_input)),
                        tokens_in=int(tokens_in) if (i == 0 and tokens_in is not None) else None,
                        tokens_out=per_out,
                    )
                )
                tu_id = block.get("id")
                if tu_id:
                    pending_by_tool_use_id[str(tu_id)] = step_idx

        elif role == "user" and isinstance(content, list):
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                tu_id = str(block.get("tool_use_id") or "")
                idx = pending_by_tool_use_id.pop(tu_id, None)
                if idx is None or not (0 <= idx < len(steps)):
                    continue
                step = steps[idx]
                obs = flatten_content(block.get("content"))
                step.obs_chars += len(obs)
                exit_code, test_outcome, error_sig, has_error = classify_observation(
                    step.action_kind, obs
                )
                if block.get("is_error"):
                    has_error = True
                    error_sig = error_sig or "ToolResultError"
                step.exit_code = exit_code
                step.test_outcome = test_outcome
                step.error_sig = error_sig
                step.has_error = has_error

    return Trajectory(
        trajectory_id=trajectory_id,
        harness="claude-code",
        steps=steps,
        model=model_name,
    )


def parse_claude_code_jsonl(path: str | Path, *, latest_turn_only: bool = False) -> Trajectory:
    """Parse a Claude Code session JSONL file on disk."""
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
    return parse_claude_code_events(events, trajectory_id=p.stem, latest_turn_only=latest_turn_only)


def iter_claude_code_turns(path: str | Path, *, min_steps: int = 4) -> list[Trajectory]:
    """Split a multi-turn Claude Code session JSONL into individual user-turn Trajectories."""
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
    starts = [
        i for i, ev in enumerate(events) if isinstance(ev, dict) and _is_human_prompt_event(ev)
    ]
    if not starts:
        starts = [0]
    out: list[Trajectory] = []
    for k, s in enumerate(starts):
        e = starts[k + 1] if k + 1 < len(starts) else len(events)
        traj = parse_claude_code_events(events[s:e], trajectory_id=f"{p.stem[:12]}#t{k}")
        if traj.n_steps >= min_steps:
            out.append(traj)
    return out
