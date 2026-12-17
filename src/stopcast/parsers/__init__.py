"""Parsers for OpenHands / SWE-rebench, SWE-agent / SWE-smith, Antigravity, and Claude Code."""

from stopcast.parsers.antigravity import parse_antigravity_jsonl
from stopcast.parsers.auto import detect_format, load_trajectory_file
from stopcast.parsers.claude_code import parse_claude_code_jsonl
from stopcast.parsers.openhands import iter_openhands_parquet, parse_openhands_messages
from stopcast.parsers.swe_agent import iter_swe_smith_parquet, parse_swe_agent_messages

__all__ = [
    "detect_format",
    "iter_openhands_parquet",
    "iter_swe_smith_parquet",
    "load_trajectory_file",
    "parse_antigravity_jsonl",
    "parse_claude_code_jsonl",
    "parse_openhands_messages",
    "parse_swe_agent_messages",
]
