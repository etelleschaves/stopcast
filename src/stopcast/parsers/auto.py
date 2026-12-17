"""Format auto-detection for coding-agent transcript files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from stopcast.parsers.antigravity import parse_antigravity_jsonl
from stopcast.parsers.claude_code import parse_claude_code_jsonl
from stopcast.parsers.openhands import parse_openhands_messages
from stopcast.schema import Trajectory

LogFormat = Literal["antigravity", "claude-code", "openhands", "unknown"]


def detect_format(path: str | Path) -> LogFormat:
    """Inspect the first few records of a JSON / JSONL transcript to identify its harness."""
    p = Path(path)
    if not p.is_file():
        return "unknown"

    with p.open("r", encoding="utf-8", errors="replace") as f:
        first_chunk = f.read(8192).lstrip()

    if not first_chunk:
        return "unknown"

    # Single JSON array / object (OpenHands / SWE-agent trace)
    if first_chunk.startswith("["):
        return "openhands"

    lines = [ln.strip() for ln in first_chunk.splitlines() if ln.strip()]
    for ln in lines[:10]:
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if "step_index" in obj and obj.get("type") in (
            "USER_INPUT",
            "PLANNER_RESPONSE",
            "GENERIC",
            "SYSTEM_MESSAGE",
            "ERROR_MESSAGE",
            "CHECKPOINT",
        ):
            return "antigravity"
        if "sessionId" in obj or (
            isinstance(obj.get("message"), dict) and obj.get("type") in ("assistant", "user")
        ):
            return "claude-code"
        if "role" in obj and obj["role"] in ("system", "user", "assistant", "tool"):
            return "openhands"
        if "trajectory" in obj and isinstance(obj["trajectory"], list):
            return "openhands"

    return "unknown"


def load_trajectory_file(
    path: str | Path,
    fmt: LogFormat | None = None,
    *,
    latest_turn_only: bool = False,
) -> Trajectory:
    """Load a local JSON or JSONL agent transcript into a normalized Trajectory."""
    p = Path(path)
    resolved_fmt = fmt or detect_format(p)
    if resolved_fmt == "antigravity":
        return parse_antigravity_jsonl(p, latest_turn_only=latest_turn_only)
    if resolved_fmt == "claude-code":
        return parse_claude_code_jsonl(p, latest_turn_only=latest_turn_only)
    if resolved_fmt == "openhands":
        raw_text = p.read_text(encoding="utf-8", errors="replace").strip()
        if raw_text.startswith("["):
            msgs = json.loads(raw_text)
            return parse_openhands_messages(msgs, trajectory_id=p.stem)
        # JSONL of OpenAI messages or single JSON object with "trajectory"
        try:
            obj = json.loads(raw_text)
            if isinstance(obj, dict) and isinstance(obj.get("trajectory"), list):
                return parse_openhands_messages(
                    obj["trajectory"],
                    trajectory_id=str(obj.get("trajectory_id") or p.stem),
                    repo=obj.get("repo"),
                    instance_id=obj.get("instance_id"),
                    resolved=bool(obj["resolved"]) if obj.get("resolved") is not None else None,
                )
        except json.JSONDecodeError:
            pass
        msgs = []
        for ln in raw_text.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                msgs.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        return parse_openhands_messages(msgs, trajectory_id=p.stem)

    raise ValueError(f"Could not detect transcript format for {p}")
