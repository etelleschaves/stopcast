"""Shared regex heuristics for normalizing commands, paths, test outcomes, and errors."""

from __future__ import annotations

import json
import re
from typing import Any

from stopcast.schema import ActionKind, TestOutcome

TEST_CMD_RE = re.compile(
    r"(?:^|[;&|(\s/])("
    r"pytest|py\.test|unittest|nose2?|tox|nox|ward|"
    r"python3?\s+-m\s+(?:pytest|unittest)|"
    r"manage\.py\s+test|runtests\.py|"
    r"cargo\s+test|go\s+test|npm\s+test|pnpm\s+test|yarn\s+test|"
    r"jest|vitest|mocha|rspec|phpunit|mvn\s+test|gradle\s+test|ctest|make\s+test"
    r")(?:\b|$)",
    re.IGNORECASE,
)

REPRO_SCRIPT_RE = re.compile(
    r"(?:^|[;&|(\s/])python3?[ \t]+\S*(?:repro|test_|_test|verify|edge_case)\S*\.py\b",
    re.IGNORECASE,
)

READ_SHELL_CMD_RE = re.compile(
    r"^\s*(?:cd\s+[^\s;&|]+\s*&&\s*)?(?:find|grep|egrep|fgrep|rg|ag|fd|ls|ll|tree|cat|head|tail|nl|sed\s+-n|wc|git\s+(?:status|log|diff|show|branch))\b",
    re.IGNORECASE,
)

TEST_PATH_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec)/|(?:^|/)test_[^/]+\.py$|_test\.py$|\.spec\.[jt]sx?$|\.test\.[jt]sx?$",
    re.IGNORECASE,
)

EXIT_CODE_RE = re.compile(
    r"(?:Command exited with (?:status|code)\s+(-?\d+)|\[Command finished with exit code\s+(-?\d+)\]|Exit code:\s*(-?\d+))",
    re.IGNORECASE,
)

PYTEST_SUMMARY_RE = re.compile(
    r"^={2,}[ \t]+([^\n=]{1,200})[ \t]+={2,}[ \t]*$",
    re.MULTILINE,
)
PYTEST_FAILED_RE = re.compile(r"\b(\d+)\s+(?:failed|error|errors)\b", re.IGNORECASE)
PYTEST_PASSED_RE = re.compile(r"\b(\d+)\s+passed\b", re.IGNORECASE)
UNITTEST_OK_RE = re.compile(r"^OK(?:\s+\([^)]+\))?\s*$", re.MULTILINE)
UNITTEST_FAIL_RE = re.compile(r"^FAILED\s+\((?:failures|errors)=\d+", re.MULTILINE)
EXC_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Warning|Failure))\b")
EDIT_ERR_RE = re.compile(
    r"(?:No replacement was performed|did not appear verbatim|Multiple occurrences of old_str|"
    r"ERROR:\s*Invalid|File already exists|PermissionError|IsADirectoryError|FileNotFoundError)",
    re.IGNORECASE,
)
WORKSPACE_PREFIX_RE = re.compile(r"^/(?:workspace|testbed|repo|app|src/repo)/")


def normalize_path(path: str | None) -> str | None:
    if not path:
        return None
    p = path.strip().replace("\\", "/")
    p = WORKSPACE_PREFIX_RE.sub("", p)
    p = re.sub(r"^\./+", "", p)
    return p or None


def is_test_path(path: str | None) -> bool:
    if not path:
        return False
    return bool(TEST_PATH_RE.search(path))


def is_test_command(cmd: str | None) -> bool:
    if not cmd:
        return False
    if TEST_CMD_RE.search(cmd):
        return True
    return "python" in cmd.lower() and bool(REPRO_SCRIPT_RE.search(cmd))


def is_read_shell_command(cmd: str | None) -> bool:
    if not cmd:
        return False
    return bool(READ_SHELL_CMD_RE.search(cmd))


def canonical_command_sig(
    action_kind: ActionKind, target_path: str | None, command: str | None
) -> str:
    if action_kind in ("read", "edit") and target_path:
        return f"{action_kind}:{target_path}"
    if command:
        compact = re.sub(r"\s+", " ", command.strip())
        return f"{action_kind}:{compact[:80]}"
    return action_kind


def parse_exit_code(obs: str, explicit_exit_code: int | None = None) -> int | None:
    if explicit_exit_code is not None:
        return int(explicit_exit_code)
    if not obs:
        return None
    tail = obs[-1500:] if len(obs) > 1500 else obs
    matches = EXIT_CODE_RE.findall(tail)
    if matches:
        last = matches[-1]
        for group in last:
            if group:
                try:
                    return int(group)
                except ValueError:
                    pass
    return None


def classify_observation(
    action_kind: ActionKind,
    obs: str,
    explicit_exit_code: int | None = None,
) -> tuple[int | None, TestOutcome, str | None, bool]:
    """Extract (exit_code, test_outcome, error_sig, has_error) causally from an observation."""
    if action_kind in ("think", "finish") and explicit_exit_code is None:
        return None, "none", None, False

    tail = obs[-3000:] if len(obs) > 3000 else obs
    head = obs[:600] if len(obs) > 600 else obs

    exit_code = parse_exit_code(tail, explicit_exit_code)
    test_outcome: TestOutcome = "none"
    error_sig: str | None = None
    has_error = False

    if action_kind == "edit" and head and EDIT_ERR_RE.search(head):
        has_error = True
        error_sig = "EditError"

    if exit_code is not None and exit_code != 0:
        has_error = True

    if tail:
        # Check pytest / unittest / generic test summaries in tail window
        if action_kind == "test" or "passed" in tail or "failed" in tail or "Ran " in tail:
            summary_matches = PYTEST_SUMMARY_RE.findall(tail)
            if summary_matches:
                tail_summary = summary_matches[-1]
                if PYTEST_FAILED_RE.search(tail_summary):
                    test_outcome = "fail"
                    has_error = True
                elif PYTEST_PASSED_RE.search(tail_summary):
                    test_outcome = "pass"
            elif UNITTEST_FAIL_RE.search(tail):
                test_outcome = "fail"
                has_error = True
            elif UNITTEST_OK_RE.search(tail) and "Ran " in tail:
                test_outcome = "pass"
            elif action_kind == "test" and exit_code is not None:
                if exit_code == 0 and "collected 0 items" not in tail.lower():
                    test_outcome = "pass"
                elif exit_code != 0:
                    test_outcome = "fail"
                    has_error = True

        # Detect exception signature from last traceback / error line
        if has_error or "Traceback (most recent call last)" in tail or "FAILED " in tail:
            excs = EXC_RE.findall(tail)
            if excs:
                non_warn = [e for e in excs if not e.endswith("Warning")]
                error_sig = non_warn[-1] if non_warn else excs[-1]
                if not error_sig.endswith("Warning"):
                    has_error = True

    if has_error and error_sig is None:
        if test_outcome == "fail":
            error_sig = "TestFailure"
        elif exit_code is not None and exit_code != 0:
            error_sig = f"ExitCode_{exit_code}"
        else:
            error_sig = "UnknownError"

    return exit_code, test_outcome, error_sig, has_error


def flatten_content(content: Any) -> str:
    """Convert OpenAI / Anthropic / structured message content into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text") or item.get("content") or ""
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    return str(content)


def safe_json_loads(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}
