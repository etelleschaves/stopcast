"""CLI smoke tests for stopcast analyze and checkpoints commands."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from stopcast.cli import app

runner = CliRunner()


def test_cli_analyze_json(tmp_path: Path) -> None:
    log = tmp_path / "transcript.jsonl"
    rows = [
        {"step_index": 0, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "Fix tests"},
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4",
            "tool_calls": [{"name": "run_command", "arguments": {"CommandLine": "pytest"}}],
        },
        {
            "step_index": 2,
            "source": "MODEL",
            "type": "GENERIC",
            "exit_code": 0,
            "content": "=== 2 passed ===",
        },
    ]
    log.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    result = runner.invoke(app, ["analyze", str(log), "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["harness"] == "antigravity"
    assert data["n_steps"] == 1
