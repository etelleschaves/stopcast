"""Strong, honest non-ML and naive-ML stopping baselines for fair comparison."""

from __future__ import annotations

import numpy as np

from stopcast.features import FEATURE_NAMES

_FIDX = {name: i for i, name in enumerate(FEATURE_NAMES)}


def baseline_no_stop(X: np.ndarray) -> int | None:
    """Never stop early (upper bound on resolution rate, zero savings)."""
    return None


def baseline_fixed_step_cap(X: np.ndarray, max_steps: int) -> int | None:
    """Abort once trajectory reaches max_steps."""
    if len(X) > max_steps:
        return int(max_steps)
    return None


def baseline_heuristic_loop_killer(
    X: np.ndarray,
    *,
    min_step: int = 8,
    max_consec_errors: int = 5,
    max_consec_test_fails: int = 4,
    max_same_sig_streak: int = 4,
    max_steps_no_edit: int = 35,
) -> int | None:
    """Strong hand-crafted engineering heuristic: abort on loops, streaks, or zero-edit stalls."""
    if len(X) <= min_step:
        return None
    i_err = _FIDX["consec_errors"]
    i_tfail = _FIDX["consec_test_fails"]
    i_sig = _FIDX["consec_same_sig"]
    i_has_edit = _FIDX["has_edited_source"]
    i_step = _FIDX["step_num"]

    for t in range(min_step, len(X)):
        row = X[t]
        if (
            row[i_err] >= max_consec_errors
            or row[i_tfail] >= max_consec_test_fails
            or row[i_sig] >= max_same_sig_streak
            or (row[i_step] >= max_steps_no_edit and row[i_has_edit] < 0.5)
        ):
            return t
    return None


def calibrate_naive_per_step_threshold(
    cal_fail_probs: list[np.ndarray],
    cal_resolved: np.ndarray,
    *,
    alpha: float = 0.05,
    min_step: int = 8,
) -> float:
    """Naive per-step conformal threshold (IGNORES optional stopping / peeking bias!).

    Calibrates quantile over pooled individual step scores of resolved trajectories rather
    than trajectory-level running maxima. Included explicitly to demonstrate why naive
    per-step conformal calibration fails under sequential peeking.
    """
    pooled: list[np.ndarray] = []
    for probs, is_res in zip(cal_fail_probs, np.asarray(cal_resolved, dtype=bool), strict=True):
        if is_res and len(probs) > min_step:
            pooled.append(probs[min_step:])
    if not pooled:
        return float("inf")
    all_scores = np.concatenate(pooled)
    return float(np.quantile(all_scores, 1.0 - alpha))


def apply_naive_threshold(
    fail_probs: np.ndarray,
    threshold: float,
    *,
    min_step: int = 8,
) -> int | None:
    if len(fail_probs) <= min_step:
        return None
    hits = np.flatnonzero(fail_probs[min_step:] > threshold)
    if len(hits) == 0:
        return None
    return int(min_step + hits[0])


def baseline_positive_heuristic(
    X: np.ndarray,
    *,
    min_step: int = 4,
    idle_steps_after_green: int = 3,
) -> int | None:
    """Simple positive-stopping heuristic: lock after tests pass and k idle steps with no edits."""
    if len(X) <= min_step:
        return None
    i_has_edit = _FIDX["has_edited_source"]
    i_last_test = _FIDX["last_test_state"]
    i_idle = _FIDX["post_pass_no_edit_steps"]
    for t in range(min_step, len(X)):
        row = X[t]
        if (
            row[i_has_edit] >= 0.5
            and row[i_last_test] >= 0.5
            and row[i_idle] >= idle_steps_after_green
        ):
            return t
    return None
