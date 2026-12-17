"""Unit tests for OpenHands, SWE-agent, Antigravity, Claude Code, and auto-detection parsers."""

from __future__ import annotations

import json
from pathlib import Path

from stopcast.parsers import (
    detect_format,
    load_trajectory_file,
    parse_antigravity_jsonl,
    parse_claude_code_jsonl,
    parse_openhands_messages,
)


def test_openhands_message_parser() -> None:
    msgs = [
        {"role": "system", "content": "sys"},
        {
            "role": "assistant",
            "content": "viewing file",
            "tool_calls": [
                {
                    "id": "c1",
                    "function": {
                        "name": "str_replace_editor",
                        "arguments": json.dumps(
                            {"command": "view", "path": "/workspace/pkg/mod.py"}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "def f(): pass"},
        {
            "role": "assistant",
            "content": "editing",
            "tool_calls": [
                {
                    "id": "c2",
                    "function": {
                        "name": "str_replace_editor",
                        "arguments": json.dumps(
                            {
                                "command": "str_replace",
                                "path": "/workspace/pkg/mod.py",
                                "old_str": "pass",
                                "new_str": "return 1",
                            }
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "File edited successfully."},
        {
            "role": "assistant",
            "content": "testing",
            "tool_calls": [
                {
                    "id": "c3",
                    "function": {
                        "name": "execute_bash",
                        "arguments": json.dumps({"command": "pytest tests/test_mod.py"}),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c3", "content": "=== 3 passed in 0.12s ==="},
    ]
    traj = parse_openhands_messages(msgs, trajectory_id="t1", resolved=True)
    assert traj.n_steps == 3
    assert [s.action_kind for s in traj.steps] == ["read", "edit", "test"]
    assert traj.steps[1].target_path == "pkg/mod.py"
    assert traj.steps[1].is_source_edit is True
    assert traj.steps[2].test_outcome == "pass"
    assert traj.steps[2].has_error is False


def test_antigravity_jsonl_parser_and_autodetect(tmp_path: Path) -> None:
    p = tmp_path / "transcript.jsonl"
    records = [
        {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "Fix bug"},
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4",
            "input_tokens": 1200,
            "output_tokens": 150,
            "tool_calls": [
                {
                    "name": "edit_file",
                    "arguments": {"Path": "src/a.py", "Target": "x", "Replacement": "y"},
                }
            ],
        },
        {"step_index": 2, "source": "MODEL", "type": "GENERIC", "content": "Made 1 replacement"},
        {
            "step_index": 3,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4",
            "input_tokens": 1500,
            "output_tokens": 90,
            "tool_calls": [{"name": "run_command", "arguments": {"CommandLine": "pytest -q"}}],
        },
        {
            "step_index": 4,
            "source": "MODEL",
            "type": "GENERIC",
            "exit_code": 1,
            "content": "AssertionError: boom\n=== 1 failed in 0.2s ===",
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    assert detect_format(p) == "antigravity"
    traj = load_trajectory_file(p)
    assert traj.harness == "antigravity"
    assert traj.n_steps == 2
    assert traj.steps[0].action_kind == "edit"
    assert traj.steps[1].action_kind == "test"
    assert traj.steps[1].test_outcome == "fail"
    assert traj.steps[1].error_sig == "AssertionError"
    assert parse_antigravity_jsonl(p).n_steps == 2


def test_antigravity_latest_turn_and_quoted_args(tmp_path: Path) -> None:
    p = tmp_path / "transcript.jsonl"
    records = [
        {"step_index": 0, "type": "USER_INPUT", "content": "Old task"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": '"ls -la"'}}],
        },
        {"step_index": 2, "type": "GENERIC", "exit_code": 0, "content": "ok"},
        {"step_index": 3, "type": "USER_INPUT", "content": "New task"},
        {
            "step_index": 4,
            "type": "PLANNER_RESPONSE",
            "tool_calls": [{"name": "read_file", "args": {"Path": '"/workspace/src/main.py"'}}],
        },
        {"step_index": 5, "type": "GENERIC", "content": "print(1)"},
    ]
    p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    full = parse_antigravity_jsonl(p, latest_turn_only=False)
    latest = parse_antigravity_jsonl(p, latest_turn_only=True)
    assert full.n_steps == 2
    assert latest.n_steps == 1
    assert latest.steps[0].target_path == "src/main.py"


def test_claude_code_jsonl_parser_and_autodetect(tmp_path: Path) -> None:
    p = tmp_path / "session.jsonl"
    records = [
        {
            "sessionId": "abc-123",
            "type": "assistant",
            "message": {
                "role": "assistant",
                "model": "claude-sonnet-4",
                "usage": {"input_tokens": 2000, "output_tokens": 180},
                "content": [
                    {"type": "text", "text": "Running tests"},
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "Bash",
                        "input": {"command": "pytest"},
                    },
                ],
            },
        },
        {
            "sessionId": "abc-123",
            "type": "user",
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu_1",
                        "content": "=== 5 passed in 0.5s ===",
                        "is_error": False,
                    }
                ],
            },
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    assert detect_format(p) == "claude-code"
    traj = parse_claude_code_jsonl(p)
    assert traj.harness == "claude-code"
    assert traj.n_steps == 1
    assert traj.steps[0].action_kind == "test"
    assert traj.steps[0].test_outcome == "pass"


def test_detect_format_ignores_directories(tmp_path: Path) -> None:
    assert detect_format(tmp_path) == "unknown"
