"""Parser for OpenHands trajectories (including nebius/SWE-rebench-openhands-trajectories)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from stopcast.parsers._common import (
    canonical_command_sig,
    classify_observation,
    flatten_content,
    is_read_shell_command,
    is_test_command,
    is_test_path,
    normalize_path,
    safe_json_loads,
)
from stopcast.schema import ActionKind, Trajectory, TrajectoryStep


def _classify_openai_tool_call(
    tool_name: str,
    args: dict[str, Any],
) -> tuple[ActionKind, str | None, str | None, int]:
    """Map an OpenHands / SWE-agent tool call to (action_kind, target_path, command, edit_chars)."""
    name_l = (tool_name or "").lower()

    if name_l in ("finish", "submit"):
        return "finish", None, None, 0

    if name_l in ("think", "task_tracker"):
        return "think", None, None, 0

    if name_l in ("str_replace_editor", "edit_file", "file_editor", "replace_file_content"):
        subcmd = str(args.get("command") or "").lower()
        path = normalize_path(args.get("path") or args.get("file_path"))
        if subcmd == "view":
            return "read", path, None, 0
        edit_chars = (
            len(str(args.get("new_str") or ""))
            + len(str(args.get("old_str") or ""))
            + len(str(args.get("file_text") or ""))
        )
        return "edit", path, None, edit_chars

    if name_l in ("execute_bash", "bash", "run_command", "terminal"):
        cmd = str(args.get("command") or args.get("cmd") or "").strip()
        if is_test_command(cmd):
            kind: ActionKind = "test"
        elif is_read_shell_command(cmd):
            kind = "read"
        else:
            kind = "exec"
        return kind, None, cmd, 0

    if name_l in ("read_file", "view_file", "search", "grep", "find_file"):
        path = normalize_path(args.get("path") or args.get("file_path"))
        return "read", path, None, 0

    return "other", normalize_path(args.get("path")), str(args.get("command") or "") or None, 0


def parse_openhands_messages(
    messages: list[dict[str, Any]],
    *,
    trajectory_id: str = "openhands",
    harness: str = "openhands",
    repo: str | None = None,
    instance_id: str | None = None,
    model: str | None = None,
    resolved: bool | None = None,
    exit_status: str | None = None,
) -> Trajectory:
    """Convert a sequence of OpenAI-style OpenHands/SWE-agent messages into a Trajectory."""
    steps: list[TrajectoryStep] = []
    # Map tool_call_id -> step index for attaching observations cleanly
    pending_by_id: dict[str, int] = {}
    last_pending_idx: int | None = None

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content_text = flatten_content(msg.get("content"))

        if role == "assistant":
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                # Pure assistant message without tool calls (rare)
                if content_text.strip():
                    step = TrajectoryStep(
                        step_idx=len(steps),
                        action_kind="think",
                        tool_name="assistant_text",
                        command_sig="think:text",
                        assistant_chars=len(content_text),
                    )
                    steps.append(step)
                continue

            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                tool_name = str(fn.get("name") or tc.get("name") or "unknown")
                raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
                args = safe_json_loads(raw_args)
                kind, target_path, command, edit_chars = _classify_openai_tool_call(tool_name, args)
                is_t_edit = kind == "edit" and is_test_path(target_path)
                is_s_edit = kind == "edit" and not is_t_edit

                step_idx = len(steps)
                step = TrajectoryStep(
                    step_idx=step_idx,
                    action_kind=kind,
                    tool_name=tool_name,
                    target_path=target_path,
                    command=command,
                    command_sig=canonical_command_sig(kind, target_path, command),
                    is_source_edit=is_s_edit,
                    is_test_edit=is_t_edit,
                    edit_chars=edit_chars,
                    assistant_chars=len(content_text) + len(str(raw_args or "")),
                )
                steps.append(step)
                tc_id = tc.get("id")
                if tc_id:
                    pending_by_id[str(tc_id)] = step_idx
                last_pending_idx = step_idx

        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            idx = pending_by_id.pop(str(tc_id), None) if tc_id else None
            if idx is None:
                idx = last_pending_idx
            if idx is not None and 0 <= idx < len(steps):
                step = steps[idx]
                step.obs_chars += len(content_text)
                exit_code, test_outcome, error_sig, has_error = classify_observation(
                    step.action_kind, content_text
                )
                step.exit_code = exit_code
                step.test_outcome = test_outcome
                step.error_sig = error_sig
                step.has_error = has_error

    return Trajectory(
        trajectory_id=trajectory_id,
        harness=harness,
        steps=steps,
        repo=repo,
        instance_id=instance_id,
        model=model,
        resolved=resolved,
        exit_status=exit_status,
    )


def iter_openhands_parquet(
    parquet_path: str | Path,
    *,
    limit: int | None = None,
    row_groups: list[int] | None = None,
    batch_size: int = 256,
) -> Iterator[Trajectory]:
    """Stream trajectories from nebius/SWE-rebench-openhands-trajectories Parquet."""
    pf = pq.ParquetFile(parquet_path)
    cols = ["trajectory_id", "instance_id", "repo", "trajectory", "exit_status", "resolved"]
    yielded = 0

    for batch in pf.iter_batches(batch_size=batch_size, columns=cols, row_groups=row_groups):
        t_ids = batch["trajectory_id"].to_pylist()
        i_ids = batch["instance_id"].to_pylist()
        repos = batch["repo"].to_pylist()
        trajs = batch["trajectory"].to_pylist()
        exits = batch["exit_status"].to_pylist()
        resolveds = batch["resolved"].to_pylist()

        for tid, iid, repo, msgs, ex, res in zip(
            t_ids, i_ids, repos, trajs, exits, resolveds, strict=True
        ):
            yield parse_openhands_messages(
                msgs or [],
                trajectory_id=str(tid),
                harness="openhands",
                repo=str(repo) if repo is not None else None,
                instance_id=str(iid) if iid is not None else None,
                model="Qwen3-Coder-480B-A35B-Instruct",
                resolved=bool(res) if res is not None else None,
                exit_status=str(ex) if ex is not None else None,
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                return
