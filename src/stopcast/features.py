"""Strictly causal streaming prefix feature extraction for coding-agent trajectories.

Invariant:
    Features emitted at step t depend ONLY on steps[0..t].
    Truncating a trajectory at step t MUST produce bit-for-bit identical features at step t.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

from stopcast.schema import Trajectory, TrajectoryStep

FEATURE_NAMES: tuple[str, ...] = (
    # Horizon & token budget
    "step_num",
    "log_step",
    "cum_est_tokens",
    "log_cum_tokens",
    "recent5_tokens_per_step",
    "token_growth_ratio",
    "step_obs_chars_log",
    "step_assistant_chars_log",
    # Action mix (cumulative & recent-8 window)
    "frac_read",
    "frac_edit",
    "frac_test",
    "frac_exec",
    "frac_think",
    "recent8_frac_read",
    "recent8_frac_edit",
    "recent8_frac_test",
    "recent8_frac_exec",
    # Edit progress & source-code stability
    "has_edited_source",
    "n_source_edits",
    "n_test_edits",
    "n_unique_files_edited",
    "n_unique_files_read",
    "steps_since_first_source_edit",
    "steps_since_last_source_edit",
    "cum_edit_chars_log",
    "max_file_edit_count",
    "consec_same_file_edit",
    # Loop / thrashing dynamics
    "repeat_sig_ratio",
    "recent8_unique_sig_ratio",
    "consec_same_sig",
    "max_sig_repeat_count",
    # Error & test dynamics
    "cum_errors",
    "error_rate",
    "recent8_error_rate",
    "consec_errors",
    "max_consec_errors",
    "repeat_error_sig_max",
    "n_test_runs",
    "n_test_pass",
    "n_test_fail",
    "test_pass_rate",
    "consec_test_fails",
    "consec_test_passes",
    "last_test_state",
    "steps_since_last_test_pass",
    "edits_since_last_test_pass",
    "test_regressions",
    "post_pass_no_edit_steps",
)


@dataclass
class PrefixTracker:
    """O(1) incremental causal state machine over TrajectoryStep stream."""

    n_steps: int = 0
    cum_est_tokens: float = 0.0
    recent5_tokens: deque[float] = field(default_factory=lambda: deque(maxlen=5))

    kind_counts: Counter[str] = field(default_factory=Counter)
    recent8_kinds: deque[str] = field(default_factory=lambda: deque(maxlen=8))

    n_source_edits: int = 0
    n_test_edits: int = 0
    files_edited: Counter[str] = field(default_factory=Counter)
    files_read: set[str] = field(default_factory=set)
    first_source_edit_step: int | None = None
    last_source_edit_step: int | None = None
    cum_edit_chars: int = 0
    last_edited_file: str | None = None
    consec_same_file_edit: int = 0

    sig_counts: Counter[str] = field(default_factory=Counter)
    recent8_sigs: deque[str] = field(default_factory=lambda: deque(maxlen=8))
    n_repeat_sigs: int = 0
    last_sig: str | None = None
    consec_same_sig: int = 0

    cum_errors: int = 0
    recent8_errors: deque[int] = field(default_factory=lambda: deque(maxlen=8))
    consec_errors: int = 0
    max_consec_errors: int = 0
    error_sig_counts: Counter[str] = field(default_factory=Counter)

    n_test_runs: int = 0
    n_test_pass: int = 0
    n_test_fail: int = 0
    consec_test_fails: int = 0
    consec_test_passes: int = 0
    last_test_state: int = 0  # +1 pass, -1 fail, 0 none
    last_test_pass_step: int | None = None
    edits_since_last_test_pass: int = 0
    test_regressions: int = 0
    post_pass_no_edit_steps: int = 0

    def update(self, step: TrajectoryStep) -> np.ndarray:
        """Ingest one step causally and return its float32 feature vector."""
        idx = self.n_steps
        self.n_steps += 1
        n = float(self.n_steps)

        step_toks = step.est_step_tokens
        self.cum_est_tokens += step_toks
        self.recent5_tokens.append(step_toks)

        self.kind_counts[step.action_kind] += 1
        self.recent8_kinds.append(step.action_kind)

        if step.action_kind == "read" and step.target_path:
            self.files_read.add(step.target_path)

        if step.action_kind == "edit":
            self.cum_edit_chars += max(0, step.edit_chars)
            if step.is_source_edit:
                self.n_source_edits += 1
                if self.first_source_edit_step is None:
                    self.first_source_edit_step = idx
                self.last_source_edit_step = idx
            elif step.is_test_edit:
                self.n_test_edits += 1
            if step.target_path:
                self.files_edited[step.target_path] += 1
                if step.target_path == self.last_edited_file:
                    self.consec_same_file_edit += 1
                else:
                    self.last_edited_file = step.target_path
                    self.consec_same_file_edit = 1
            else:
                self.consec_same_file_edit = 0
            if self.last_test_pass_step is not None:
                self.edits_since_last_test_pass += 1
                self.post_pass_no_edit_steps = 0
        else:
            if step.action_kind not in ("think", "read"):
                self.consec_same_file_edit = 0
            if self.last_test_pass_step is not None and self.edits_since_last_test_pass == 0:
                self.post_pass_no_edit_steps += 1

        sig = step.command_sig or step.action_kind
        if self.sig_counts[sig] > 0:
            self.n_repeat_sigs += 1
        self.sig_counts[sig] += 1
        self.recent8_sigs.append(sig)
        if sig == self.last_sig:
            self.consec_same_sig += 1
        else:
            self.last_sig = sig
            self.consec_same_sig = 1

        if step.has_error:
            self.cum_errors += 1
            self.recent8_errors.append(1)
            self.consec_errors += 1
            if self.consec_errors > self.max_consec_errors:
                self.max_consec_errors = self.consec_errors
            if step.error_sig:
                self.error_sig_counts[step.error_sig] += 1
        else:
            self.recent8_errors.append(0)
            self.consec_errors = 0

        if step.action_kind == "test" or step.test_outcome != "none":
            self.n_test_runs += 1
            if step.test_outcome == "pass":
                self.n_test_pass += 1
                self.consec_test_passes += 1
                self.consec_test_fails = 0
                self.last_test_state = 1
                self.last_test_pass_step = idx
                self.edits_since_last_test_pass = 0
                self.post_pass_no_edit_steps = 0
            elif step.test_outcome == "fail":
                if self.last_test_state == 1:
                    self.test_regressions += 1
                self.n_test_fail += 1
                self.consec_test_fails += 1
                self.consec_test_passes = 0
                self.last_test_state = -1

        r5_mean = sum(self.recent5_tokens) / len(self.recent5_tokens)
        overall_mean = self.cum_est_tokens / n
        tok_growth = r5_mean / max(overall_mean, 1.0)

        r8_len = float(len(self.recent8_kinds))
        r8_read = sum(1 for k in self.recent8_kinds if k == "read") / r8_len
        r8_edit = sum(1 for k in self.recent8_kinds if k == "edit") / r8_len
        r8_test = sum(1 for k in self.recent8_kinds if k == "test") / r8_len
        r8_exec = sum(1 for k in self.recent8_kinds if k == "exec") / r8_len
        r8_uniq_sig = len(set(self.recent8_sigs)) / float(len(self.recent8_sigs))
        r8_err = sum(self.recent8_errors) / float(len(self.recent8_errors))

        steps_since_first_edit = (
            float(idx - self.first_source_edit_step)
            if self.first_source_edit_step is not None
            else -1.0
        )
        steps_since_last_edit = (
            float(idx - self.last_source_edit_step)
            if self.last_source_edit_step is not None
            else -1.0
        )
        steps_since_pass = (
            float(idx - self.last_test_pass_step) if self.last_test_pass_step is not None else -1.0
        )
        test_denom = self.n_test_pass + self.n_test_fail
        test_pass_rate = (self.n_test_pass / test_denom) if test_denom > 0 else -1.0

        return np.array(
            [
                n,
                math.log(n + 1.0),
                self.cum_est_tokens,
                math.log1p(max(self.cum_est_tokens, 0.0)),
                r5_mean,
                tok_growth,
                math.log1p(max(step.obs_chars, 0)),
                math.log1p(max(step.assistant_chars, 0)),
                self.kind_counts["read"] / n,
                self.kind_counts["edit"] / n,
                self.kind_counts["test"] / n,
                self.kind_counts["exec"] / n,
                self.kind_counts["think"] / n,
                r8_read,
                r8_edit,
                r8_test,
                r8_exec,
                1.0 if self.n_source_edits > 0 else 0.0,
                float(self.n_source_edits),
                float(self.n_test_edits),
                float(len(self.files_edited)),
                float(len(self.files_read)),
                steps_since_first_edit,
                steps_since_last_edit,
                math.log1p(self.cum_edit_chars),
                float(max(self.files_edited.values()) if self.files_edited else 0),
                float(self.consec_same_file_edit),
                self.n_repeat_sigs / n,
                r8_uniq_sig,
                float(self.consec_same_sig),
                float(max(self.sig_counts.values()) if self.sig_counts else 0),
                float(self.cum_errors),
                self.cum_errors / n,
                r8_err,
                float(self.consec_errors),
                float(self.max_consec_errors),
                float(max(self.error_sig_counts.values()) if self.error_sig_counts else 0),
                float(self.n_test_runs),
                float(self.n_test_pass),
                float(self.n_test_fail),
                test_pass_rate,
                float(self.consec_test_fails),
                float(self.consec_test_passes),
                float(self.last_test_state),
                steps_since_pass,
                float(self.edits_since_last_test_pass),
                float(self.test_regressions),
                float(self.post_pass_no_edit_steps),
            ],
            dtype=np.float32,
        )

    def explain_signals(self) -> list[str]:
        """Return concise human-readable diagnostic cues for the live watcher."""
        reasons: list[str] = []
        if self.consec_test_fails >= 3:
            reasons.append(f"{self.consec_test_fails} consecutive test failures")
        if self.consec_errors >= 3:
            reasons.append(f"{self.consec_errors} consecutive command/tool errors")
        if self.consec_same_sig >= 3:
            reasons.append(f"repeated action '{self.last_sig}' ({self.consec_same_sig}x)")
        if self.files_edited:
            top_file, top_cnt = self.files_edited.most_common(1)[0]
            if top_cnt >= 5:
                reasons.append(f"heavy churn on {top_file} ({top_cnt} edits)")
        if self.test_regressions >= 1:
            reasons.append(f"{self.test_regressions} test regression(s) after green state")
        if self.n_steps >= 25 and self.n_source_edits == 0:
            reasons.append(f"{self.n_steps} steps with zero source edits")
        if (
            self.last_test_state == 1
            and self.n_source_edits > 0
            and self.post_pass_no_edit_steps >= 3
        ):
            reasons.append(
                f"tests green with {self.post_pass_no_edit_steps} idle/redundant steps since last edit"
            )
        return reasons


def extract_trajectory_features(
    traj: Trajectory,
    *,
    exclude_finish: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract (X, step_tokens) arrays for every decision step in a trajectory.

    If exclude_finish=True, stops before any explicit 'finish'/'submit' step so
    the model never peeks at the agent's own termination call.
    """
    tracker = PrefixTracker()
    rows: list[np.ndarray] = []
    tokens: list[float] = []

    for step in traj.steps:
        if exclude_finish and step.action_kind == "finish":
            break
        rows.append(tracker.update(step))
        tokens.append(step.est_step_tokens)

    if not rows:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return np.vstack(rows), np.asarray(tokens, dtype=np.float32)


def last_source_edit_index(traj: Trajectory, *, exclude_finish: bool = True) -> int | None:
    """Return the step index of the final source-code edit (for offline Termination Lag truth)."""
    last_idx: int | None = None
    for idx, step in enumerate(traj.steps):
        if exclude_finish and step.action_kind == "finish":
            break
        if step.is_source_edit:
            last_idx = idx
    return last_idx
