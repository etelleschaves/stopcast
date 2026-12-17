"""Strict causality tests: features at step t MUST NEVER depend on steps > t."""

from __future__ import annotations

import numpy as np

from stopcast.features import FEATURE_NAMES, extract_trajectory_features
from stopcast.schema import Trajectory, TrajectoryStep


def _sample_trajectory() -> Trajectory:
    steps = [
        TrajectoryStep(
            0,
            "read",
            "str_replace_editor",
            target_path="src/app.py",
            command_sig="read:src/app.py",
            assistant_chars=120,
            obs_chars=400,
        ),
        TrajectoryStep(
            1,
            "edit",
            "str_replace_editor",
            target_path="src/app.py",
            command_sig="edit:src/app.py",
            is_source_edit=True,
            edit_chars=80,
            assistant_chars=200,
            obs_chars=100,
        ),
        TrajectoryStep(
            2,
            "test",
            "execute_bash",
            command="pytest -q",
            command_sig="test:pytest -q",
            assistant_chars=80,
            obs_chars=900,
            exit_code=1,
            test_outcome="fail",
            error_sig="AssertionError",
            has_error=True,
        ),
        TrajectoryStep(
            3,
            "edit",
            "str_replace_editor",
            target_path="src/app.py",
            command_sig="edit:src/app.py",
            is_source_edit=True,
            edit_chars=40,
            assistant_chars=150,
            obs_chars=100,
        ),
        TrajectoryStep(
            4,
            "test",
            "execute_bash",
            command="pytest -q",
            command_sig="test:pytest -q",
            assistant_chars=80,
            obs_chars=250,
            exit_code=0,
            test_outcome="pass",
            has_error=False,
        ),
        TrajectoryStep(
            5,
            "read",
            "str_replace_editor",
            target_path="src/other.py",
            command_sig="read:src/other.py",
            assistant_chars=90,
            obs_chars=300,
        ),
        TrajectoryStep(
            6,
            "edit",
            "str_replace_editor",
            target_path="src/app.py",
            command_sig="edit:src/app.py",
            is_source_edit=True,
            edit_chars=50,
            assistant_chars=140,
            obs_chars=100,
        ),
        TrajectoryStep(
            7,
            "test",
            "execute_bash",
            command="pytest -q",
            command_sig="test:pytest -q",
            assistant_chars=80,
            obs_chars=800,
            exit_code=1,
            test_outcome="fail",
            error_sig="AssertionError",
            has_error=True,
        ),
    ]
    return Trajectory(trajectory_id="causal-test", harness="openhands", steps=steps, resolved=False)


def test_prefix_causality_bit_for_bit() -> None:
    full_traj = _sample_trajectory()
    X_full, tok_full = extract_trajectory_features(full_traj, exclude_finish=False)
    assert X_full.shape == (len(full_traj.steps), len(FEATURE_NAMES))

    for t in range(len(full_traj.steps)):
        trunc = Trajectory(
            trajectory_id="trunc",
            harness="openhands",
            steps=full_traj.steps[: t + 1],
            resolved=None,  # Outcome unknown online!
        )
        X_trunc, tok_trunc = extract_trajectory_features(trunc, exclude_finish=False)
        np.testing.assert_array_equal(X_trunc, X_full[: t + 1])
        np.testing.assert_array_equal(tok_trunc, tok_full[: t + 1])


def test_regression_and_post_pass_counters() -> None:
    traj = _sample_trajectory()
    X, _ = extract_trajectory_features(traj, exclude_finish=False)
    idx_reg = FEATURE_NAMES.index("test_regressions")
    idx_idle = FEATURE_NAMES.index("post_pass_no_edit_steps")
    # Pass at step 4 -> 1 idle step at step 5 -> edit at step 6 resets idle -> fail at step 7 increments regressions
    assert X[4, idx_reg] == 0.0
    assert X[5, idx_idle] == 1.0
    assert X[6, idx_idle] == 0.0
    assert X[7, idx_reg] == 1.0
