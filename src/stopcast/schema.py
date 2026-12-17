"""Normalized harness-agnostic trajectory schema for coding agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ActionKind = Literal["read", "edit", "exec", "test", "think", "finish", "other"]
TestOutcome = Literal["pass", "fail", "none"]


@dataclass(slots=True)
class TrajectoryStep:
    """Single causal action-observation step in a coding-agent trajectory.

    Every field MUST be computable solely from events at or before step_idx.
    """

    step_idx: int
    action_kind: ActionKind
    tool_name: str
    target_path: str | None = None
    command: str | None = None
    command_sig: str | None = None
    is_source_edit: bool = False
    is_test_edit: bool = False
    edit_chars: int = 0
    assistant_chars: int = 0
    obs_chars: int = 0
    tokens_in: int | None = None
    tokens_out: int | None = None
    exit_code: int | None = None
    test_outcome: TestOutcome = "none"
    error_sig: str | None = None
    has_error: bool = False

    @property
    def est_step_tokens(self) -> float:
        """Estimated tokens added at this step (exact if available, else chars / 4)."""
        if self.tokens_out is not None and self.tokens_out > 0:
            return float(self.tokens_out + (self.obs_chars / 4.0))
        return float(self.assistant_chars + self.obs_chars) / 4.0


@dataclass(slots=True)
class Trajectory:
    """Normalized coding-agent trajectory across offline benchmarks and live logs."""

    trajectory_id: str
    harness: str
    steps: list[TrajectoryStep] = field(default_factory=list)
    repo: str | None = None
    instance_id: str | None = None
    model: str | None = None
    resolved: bool | None = None
    exit_status: str | None = None

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def total_est_tokens(self) -> float:
        return sum(s.est_step_tokens for s in self.steps)
