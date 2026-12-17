"""Selection-safe two-sided conformal stopping, online ACI recalibration, and rollback attribution.

Mathematical Guarantee (Selection-Safe Conformal Early Exit):
    For any causal step score s_t(X_{0:t}) evaluated across arbitrary adaptive checkpoints
    t in T_eval = {t >= min_step}, a trajectory triggers an abort if and only if its running
    maximum M_i = max_{t in T_eval, t < T_i} s_t(X_{i,0:t}) exceeds the threshold q.

    Calibrating q as the finite-sample conformal quantile of {M_i} over exchangeable
    resolved calibration trajectories (Y_i = 1, count n_1):
        q_hat = Quantile({M_i : Y_i = 1} U {+inf}, ceil((1 - alpha) * (n_1 + 1)) / (n_1 + 1))
    guarantees:
        P(False Abort | Y_new = 1) = P(M_new > q_hat | Y_new = 1) <= alpha
    in finite samples, eliminating the optional-stopping / peeking bias of per-step thresholds.

    The exact same theorem applies symmetrically to the positive side ("Lock & Ship"):
    calibrating over trajectories/prefixes where the patch is NOT yet ready (Y_i = 0 or
    t < last_source_edit_step) bounds the premature-lock probability <= alpha_pos.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample upper conformal quantile at miscoverage level alpha.

    Returns +inf when ceil((1 - alpha) * (n + 1)) > n (honest abstention under tiny n).
    """
    arr = np.asarray(scores, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0 or alpha <= 0.0:
        return float("inf")
    if alpha >= 1.0:
        return float("-inf")
    k = int(np.ceil((1.0 - alpha) * (n + 1)))
    if k > n:
        return float("inf")
    # 1-indexed k-th order statistic -> 0-indexed k - 1
    return float(np.partition(arr, k - 1)[k - 1])


def weighted_conformal_quantile(
    scores: np.ndarray,
    weights: np.ndarray,
    alpha: float,
    *,
    new_point_weight: float = 1.0,
) -> float:
    """Compute exact finite-sample weighted conformal quantile (including +inf mass).

    Used for repo-clustered / hierarchical conformal calibration (Dunn et al., 2022),
    where each trajectory i in repo r gets weight w_i = 1 / n_r so every repository
    contributes total weight 1.0 and the unseen test repo contributes +1.0 at +inf.
    """
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if len(s) == 0 or len(s) != len(w) or alpha <= 0.0:
        return float("inf")
    if alpha >= 1.0:
        return float("-inf")
    total_weight = float(np.sum(w)) + float(new_point_weight)
    target = (1.0 - alpha) * total_weight
    if float(np.sum(w)) < target:
        return float("inf")
    order = np.argsort(s, kind="mergesort")
    cum_w = np.cumsum(w[order])
    idx = int(np.searchsorted(cum_w, target, side="left"))
    if idx >= len(order):
        return float("inf")
    return float(s[order[idx]])


def smooth_ema(probs: np.ndarray, beta: float = 0.55) -> np.ndarray:
    """Strictly causal exponential moving average over step probabilities."""
    arr = np.asarray(probs, dtype=np.float64)
    if len(arr) == 0:
        return arr.copy()
    if beta <= 0.0 or beta >= 1.0:
        return arr.copy()
    out = np.empty_like(arr)
    out[0] = arr[0]
    one_m = 1.0 - beta
    for t in range(1, len(arr)):
        out[t] = beta * arr[t] + one_m * out[t - 1]
    return out


def compute_selection_safe_scores(
    raw_probs: np.ndarray,
    *,
    ema_beta: float = 0.55,
    early_damping: float = 0.0,
) -> np.ndarray:
    """Map raw per-step probabilities into causal stopping scores."""
    s = smooth_ema(raw_probs, beta=ema_beta)
    if early_damping > 0.0 and len(s) > 0:
        steps = np.arange(1, len(s) + 1, dtype=np.float64)
        s = s - early_damping / np.sqrt(steps)
    return s


@dataclass
class ConformalAbortCalibrator:
    """Negative-side Selection-Safe Conformal Early-Exit controller (Abort / Escalate)."""

    alpha: float = 0.05
    min_step: int = 8
    ema_beta: float = 0.55
    early_damping: float = 0.0
    threshold: float = float("inf")
    safe_prefix_threshold: float = 0.5
    n_cal_resolved: int = 0
    cal_max_scores: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    def score_trajectory(self, fail_probs: np.ndarray) -> np.ndarray:
        return compute_selection_safe_scores(
            fail_probs, ema_beta=self.ema_beta, early_damping=self.early_damping
        )

    def fit(
        self,
        cal_fail_probs: list[np.ndarray],
        cal_resolved: np.ndarray,
        *,
        cal_groups: list[str] | None = None,
        group_weighting: Literal["none", "inverse_size"] = "none",
    ) -> ConformalAbortCalibrator:
        """Calibrate trajectory-level max score strictly on resolved calibration trajectories.

        When group_weighting="inverse_size" and cal_groups (e.g., repo names) are supplied,
        each resolved trajectory in group r receives weight 1 / n_r so every repository has
        unit total weight—giving exact finite-sample coverage under repo-level exchangeability.
        """
        resolved_mask = np.asarray(cal_resolved, dtype=bool)
        max_scores: list[float] = []
        median_scores: list[float] = []
        resolved_groups: list[str] = []

        for idx, (probs, is_res) in enumerate(zip(cal_fail_probs, resolved_mask, strict=True)):
            if not is_res:
                continue
            if cal_groups is not None:
                resolved_groups.append(cal_groups[idx])
            scores = self.score_trajectory(probs)
            if len(scores) <= self.min_step:
                # Never evaluated in the stopping region -> max score is -inf (never falsely aborted)
                max_scores.append(float("-inf"))
                continue
            eval_scores = scores[self.min_step :]
            max_scores.append(float(np.max(eval_scores)))
            median_scores.append(float(np.median(eval_scores)))

        self.cal_max_scores = np.asarray(max_scores, dtype=np.float64)
        self.n_cal_resolved = len(self.cal_max_scores)
        n = self.n_cal_resolved
        if n == 0:
            self.threshold = float("inf")
        elif (
            group_weighting == "inverse_size"
            and cal_groups is not None
            and len(resolved_groups) == n
        ):
            counts: dict[str, int] = {}
            for g in resolved_groups:
                counts[g] = counts.get(g, 0) + 1
            weights = np.asarray([1.0 / counts[g] for g in resolved_groups], dtype=np.float64)
            self.threshold = weighted_conformal_quantile(
                self.cal_max_scores, weights, self.alpha, new_point_weight=1.0
            )
        else:
            k = int(np.ceil((1.0 - self.alpha) * (n + 1)))
            if k > n:
                self.threshold = float("inf")
            else:
                self.threshold = float(np.partition(self.cal_max_scores, k - 1)[k - 1])

        if median_scores:
            self.safe_prefix_threshold = float(np.quantile(median_scores, 0.75))
        return self

    def stop_step(self, fail_probs: np.ndarray) -> int | None:
        """Return first step index t >= min_step where s_t > threshold, else None."""
        scores = self.score_trajectory(fail_probs)
        if len(scores) <= self.min_step:
            return None
        hits = np.flatnonzero(scores[self.min_step :] > self.threshold)
        if len(hits) == 0:
            return None
        return int(self.min_step + hits[0])

    def conformal_p_value(self, running_max_score: float) -> float:
        """Finite-sample conformal p-value under H0: trajectory is solvable (Y=1)."""
        m = len(self.cal_max_scores)
        if m == 0:
            return 1.0
        ge_count = int(np.sum(self.cal_max_scores >= running_max_score))
        return float((1 + ge_count) / (m + 1))

    def attribute_rollback_step(self, fail_probs: np.ndarray, abort_step: int) -> dict[str, Any]:
        """Filtration-based rollback attribution (longest safe prefix & sharpest hazard jump).

        Returns:
            rollback_step: Latest step before abort_step still inside the safe resolved envelope.
            divergence_step: Step with largest positive hazard jump into the failure regime.
            score_at_abort: Score at abort_step.
            score_at_rollback: Score at rollback_step.
        """
        scores = self.score_trajectory(fail_probs)
        end = min(abort_step, len(scores) - 1)
        if end <= 0:
            return {
                "rollback_step": 0,
                "divergence_step": 0,
                "score_at_abort": float(scores[0]) if len(scores) else 0.0,
                "score_at_rollback": float(scores[0]) if len(scores) else 0.0,
            }

        prefix = scores[: end + 1]
        # Longest prefix still below the safe resolved-run envelope
        safe_candidates = np.flatnonzero(prefix[:end] <= self.safe_prefix_threshold)
        if len(safe_candidates) > 0:
            rollback_step = int(safe_candidates[-1])
        else:
            rollback_step = int(np.argmin(prefix[:end]))

        # Sharpest hazard jump between rollback_step and abort_step
        window_start = max(1, rollback_step + 1)
        diffs = np.diff(prefix)
        if window_start <= end:
            rel_idx = int(np.argmax(diffs[window_start - 1 : end]))
            divergence_step = window_start + rel_idx
        else:
            divergence_step = end

        return {
            "rollback_step": rollback_step,
            "divergence_step": divergence_step,
            "score_at_abort": float(prefix[end]),
            "score_at_rollback": float(prefix[rollback_step]),
        }


@dataclass
class ConformalPositiveCalibrator:
    """Positive-side Selection-Safe Termination-Lag Guard ("Lock & Ship / Checkpoint").

    Calibrates a selection-safe threshold on the predicted probability that the trajectory
    has ALREADY finished its final source edit and will resolve:
        Z_{i,t} = 1{Y_i = 1 and t >= last_source_edit_step_i}.

    To bound premature freezing at <= alpha_pos across an entire trajectory, we compute
    for every calibration trajectory i the maximum positive score over all UNREADY steps
    U_i = {t >= min_step : Z_{i,t} = 0}:
        M_i^+ = max_{t in U_i} s_t^+(X_{i,0:t})
    and take its (1 - alpha_pos) finite-sample conformal quantile.

    Guarantee:
        P(premature lock at any unready step t) <= alpha_pos  (in finite samples!).
    """

    alpha: float = 0.05
    min_step: int = 4
    ema_beta: float = 0.65
    threshold: float = float("inf")
    n_cal: int = 0
    cal_unready_max_scores: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )

    def score_trajectory(self, ready_probs: np.ndarray) -> np.ndarray:
        return smooth_ema(ready_probs, beta=self.ema_beta)

    def fit(
        self,
        cal_ready_probs: list[np.ndarray],
        cal_resolved: np.ndarray,
        cal_last_source_edit: list[int | None],
    ) -> ConformalPositiveCalibrator:
        resolved_mask = np.asarray(cal_resolved, dtype=bool)
        unready_max: list[float] = []

        for probs, is_res, last_edit in zip(
            cal_ready_probs, resolved_mask, cal_last_source_edit, strict=True
        ):
            scores = self.score_trajectory(probs)
            T = len(scores)
            if T <= self.min_step:
                unready_max.append(float("-inf"))
                continue

            if not is_res or last_edit is None:
                # Every step in a failed run (or no source edit) is unready
                unready_slice = scores[self.min_step :]
            else:
                # Steps strictly before last_source_edit are unready
                stop_u = min(last_edit, T)
                unready_slice = (
                    scores[self.min_step : stop_u] if stop_u > self.min_step else np.array([])
                )

            if len(unready_slice) == 0:
                unready_max.append(float("-inf"))
            else:
                unready_max.append(float(np.max(unready_slice)))

        self.cal_unready_max_scores = np.asarray(unready_max, dtype=np.float64)
        self.n_cal = len(self.cal_unready_max_scores)
        n = self.n_cal
        if n == 0:
            self.threshold = float("inf")
        else:
            k = int(np.ceil((1.0 - self.alpha) * (n + 1)))
            if k > n:
                self.threshold = float("inf")
            else:
                self.threshold = float(np.partition(self.cal_unready_max_scores, k - 1)[k - 1])
        return self

    def lock_step(self, ready_probs: np.ndarray) -> int | None:
        """Return first step index t >= min_step where ready score > threshold, else None."""
        scores = self.score_trajectory(ready_probs)
        if len(scores) <= self.min_step:
            return None
        hits = np.flatnonzero(scores[self.min_step :] > self.threshold)
        if len(hits) == 0:
            return None
        return int(self.min_step + hits[0])


@dataclass
class OnlineACIRecalibrator:
    """Adaptive Conformal Inference (Gibbs & Candes, 2021) for distribution shift.

    Updates effective miscoverage target alpha_t online as completed trajectories
    return ground-truth resolved outcomes (e.g., after deploying an OpenHands-trained
    controller onto a new agent harness like SWE-agent / Claude).
    """

    target_alpha: float = 0.05
    gamma: float = 0.02
    window_size: int = 200
    min_step: int = 8
    ema_beta: float = 0.55
    feedback_delay: int = 0
    alpha_t: float = 0.05
    recent_resolved_max: list[float] = field(default_factory=list)
    pending_feedback: deque[tuple[float, bool, bool]] = field(default_factory=deque)

    def __post_init__(self) -> None:
        if self.feedback_delay < 0:
            raise ValueError("feedback_delay must be >= 0")
        self.alpha_t = float(self.target_alpha)

    def current_threshold(self, fallback_threshold: float) -> float:
        if len(self.recent_resolved_max) < 10:
            return fallback_threshold
        eff_alpha = float(np.clip(self.alpha_t, 1e-4, 0.99))
        arr = np.asarray(self.recent_resolved_max[-self.window_size :], dtype=np.float64)
        n = len(arr)
        k = int(np.ceil((1.0 - eff_alpha) * (n + 1)))
        if k > n:
            return float("inf")
        return float(np.partition(arr, k - 1)[k - 1])

    def evaluate_and_update(
        self,
        fail_probs: np.ndarray,
        resolved: bool,
        fallback_threshold: float,
    ) -> tuple[int | None, float]:
        """Make a causal stopping decision, then observe outcome and update ACI state."""
        thresh = self.current_threshold(fallback_threshold)
        scores = compute_selection_safe_scores(fail_probs, ema_beta=self.ema_beta)
        stop_t: int | None = None
        if len(scores) > self.min_step:
            hits = np.flatnonzero(scores[self.min_step :] > thresh)
            if len(hits) > 0:
                stop_t = int(self.min_step + hits[0])

        scores_max = (
            float(np.max(scores[self.min_step :])) if len(scores) > self.min_step else float("-inf")
        )
        self.pending_feedback.append((scores_max, stop_t is not None, bool(resolved)))

        # Online update only on resolved trajectories (conditional false-abort control),
        # deferred by feedback_delay observations when feedback_delay > 0.
        if len(self.pending_feedback) > self.feedback_delay:
            obs_max, was_aborted, obs_resolved = self.pending_feedback.popleft()
            if obs_resolved:
                err_t = 1.0 if was_aborted else 0.0
                self.alpha_t = float(
                    np.clip(self.alpha_t + self.gamma * (self.target_alpha - err_t), 0.0, 1.0)
                )
                self.recent_resolved_max.append(obs_max)
                if len(self.recent_resolved_max) > self.window_size * 2:
                    self.recent_resolved_max = self.recent_resolved_max[-self.window_size :]

        return stop_t, thresh


DecisionKind = Literal["continue", "abort", "checkpoint"]


@dataclass
class StepDecision:
    step_idx: int
    decision: DecisionKind
    fail_prob: float
    fail_score: float
    fail_threshold: float
    fail_p_value: float
    ready_prob: float
    ready_score: float
    ready_threshold: float
    rollback_step: int | None = None
    divergence_step: int | None = None
    reasons: list[str] = field(default_factory=list)
