"""Unit & statistical property tests for selection-safe conformal stopping."""

from __future__ import annotations

import numpy as np

from stopcast.baselines import apply_naive_threshold, calibrate_naive_per_step_threshold
from stopcast.conformal import (
    ConformalAbortCalibrator,
    ConformalPositiveCalibrator,
    OnlineACIRecalibrator,
    finite_sample_conformal_quantile,
)


def test_finite_sample_conformal_quantile_edge_cases() -> None:
    assert finite_sample_conformal_quantile(np.array([0.1, 0.2, 0.3]), alpha=0.05) == float("inf")
    scores = np.linspace(0.0, 1.0, 99)
    q = finite_sample_conformal_quantile(scores, alpha=0.05)
    # ceil(0.95 * 100) = 95 -> index 94
    assert np.isclose(q, scores[94])


def test_selection_safe_controls_false_abort_while_naive_peeking_inflates() -> None:
    """Monte Carlo verification of finite-sample stopping-time guarantee under exchangeability."""
    rng = np.random.default_rng(123)
    n_cal, n_test, T = 600, 1500, 50

    # Exchangeable resolved trajectories with independent noisy per-step scores
    cal_probs = [rng.beta(1.5, 5.0, size=T) for _ in range(n_cal)]
    cal_res = np.ones(n_cal, dtype=bool)
    test_probs = [rng.beta(1.5, 5.0, size=T) for _ in range(n_test)]

    alpha = 0.05
    cal = ConformalAbortCalibrator(alpha=alpha, min_step=5, ema_beta=1.0).fit(cal_probs, cal_res)
    ss_far = float(np.mean([cal.stop_step(p) is not None for p in test_probs]))

    naive_tau = calibrate_naive_per_step_threshold(cal_probs, cal_res, alpha=alpha, min_step=5)
    naive_far = float(
        np.mean([apply_naive_threshold(p, naive_tau, min_step=5) is not None for p in test_probs])
    )

    # Selection-safe stays near alpha (within tiny sampling noise); naive peeking balloons dramatically
    assert ss_far <= alpha + 0.025
    assert naive_far > 0.40


def test_rollback_attribution_identifies_jump_and_safe_prefix() -> None:
    probs = np.array([0.1, 0.12, 0.11, 0.15, 0.14, 0.65, 0.80, 0.90, 0.93])
    cal = ConformalAbortCalibrator(
        alpha=0.05, min_step=4, ema_beta=1.0, threshold=0.85, safe_prefix_threshold=0.25
    )
    st = cal.stop_step(probs)
    assert st == 7
    attr = cal.attribute_rollback_step(probs, st)
    assert attr["rollback_step"] == 4
    assert attr["divergence_step"] == 5


def test_positive_conformal_bounds_premature_lock() -> None:
    rng = np.random.default_rng(7)
    n_cal, n_test = 400, 800
    cal_probs = [rng.uniform(0.0, 0.9, size=20) for _ in range(n_cal)]
    cal_res = np.zeros(n_cal, dtype=bool)
    cal_last = [None] * n_cal

    pcal = ConformalPositiveCalibrator(alpha=0.05, min_step=3, ema_beta=1.0).fit(
        cal_probs, cal_res, cal_last
    )
    test_probs = [rng.uniform(0.0, 0.9, size=20) for _ in range(n_test)]
    premature_rate = float(np.mean([pcal.lock_step(p) is not None for p in test_probs]))
    assert premature_rate <= 0.08


def test_online_aci_adapts_under_shift() -> None:
    rng = np.random.default_rng(99)
    aci = OnlineACIRecalibrator(
        target_alpha=0.05, gamma=0.03, window_size=100, min_step=4, ema_beta=1.0
    )
    # Shifted distribution where resolved runs now have much higher raw scores than fallback=0.50
    errors = []
    for _ in range(300):
        p = rng.uniform(0.3, 0.85, size=20)
        st, _ = aci.evaluate_and_update(p, resolved=True, fallback_threshold=0.50)
        errors.append(1 if st is not None else 0)
    # Late-window false abort rate should drop sharply toward target_alpha=0.05
    late_far = float(np.mean(errors[-150:]))
    assert late_far <= 0.12


def test_online_aci_delayed_feedback() -> None:
    rng = np.random.default_rng(1234)
    trajs = [rng.uniform(0.3, 0.85, size=20) for _ in range(300)]

    # feedback_delay=0 matches default immediate updates step-for-step
    aci_default = OnlineACIRecalibrator(
        target_alpha=0.05, gamma=0.03, window_size=100, min_step=4, ema_beta=1.0
    )
    aci_zero = OnlineACIRecalibrator(
        target_alpha=0.05,
        gamma=0.03,
        window_size=100,
        min_step=4,
        ema_beta=1.0,
        feedback_delay=0,
    )
    immediate_alphas: list[float] = []
    for p in trajs:
        res_default = aci_default.evaluate_and_update(p, resolved=True, fallback_threshold=0.50)
        res_zero = aci_zero.evaluate_and_update(p, resolved=True, fallback_threshold=0.50)
        assert res_zero == res_default
        assert aci_zero.alpha_t == aci_default.alpha_t
        immediate_alphas.append(aci_zero.alpha_t)
    assert aci_zero.recent_resolved_max == aci_default.recent_resolved_max
    # First run already updated alpha_t immediately
    assert immediate_alphas[0] != aci_zero.target_alpha

    # feedback_delay=10 defers updates by 10 runs while still adapting alpha_t
    delay = 10
    aci_delayed = OnlineACIRecalibrator(
        target_alpha=0.05,
        gamma=0.03,
        window_size=100,
        min_step=4,
        ema_beta=1.0,
        feedback_delay=delay,
    )
    delayed_errors: list[int] = []
    for i, p in enumerate(trajs):
        st, _ = aci_delayed.evaluate_and_update(p, resolved=True, fallback_threshold=0.50)
        delayed_errors.append(1 if st is not None else 0)
        if i < delay:
            # No feedback has matured yet
            assert aci_delayed.alpha_t == aci_delayed.target_alpha
            assert len(aci_delayed.recent_resolved_max) == 0
        elif i == delay:
            # Exactly 1 observation (from run 0) has now been applied
            assert len(aci_delayed.recent_resolved_max) == 1
            assert np.isclose(aci_delayed.alpha_t, immediate_alphas[0])

    # After adaptation under shift, late-window false-abort rate is still controlled
    assert aci_delayed.alpha_t != aci_delayed.target_alpha
    late_far = float(np.mean(delayed_errors[-150:]))
    assert late_far <= 0.15


def test_json_conformal_bundle_roundtrip_parity(tmp_path) -> None:
    from stopcast.features import FEATURE_NAMES
    from stopcast.model import (
        export_logreg_json_bundle,
        fit_two_sided_models,
        load_json_bundle,
    )

    rng = np.random.default_rng(11)
    n_feat = len(FEATURE_NAMES)
    feats = [rng.normal(size=(15, n_feat)).astype(np.float32) for _ in range(40)]
    res = np.array([i % 2 == 0 for i in range(40)], dtype=bool)
    last_edits = [5 if r else None for r in res]

    fail_p, ready_p = fit_two_sided_models(feats, res, last_edits, model_kind="logreg", seed=11)
    cal_f = [fail_p.predict_proba(X)[:, 1] for X in feats]
    cal_r = [ready_p.predict_proba(X)[:, 1] for X in feats]
    ac = ConformalAbortCalibrator(alpha=0.1, min_step=3).fit(cal_f, res)
    pc = ConformalPositiveCalibrator(alpha=0.1, min_step=3).fit(cal_r, res, last_edits)

    out = tmp_path / "model.json"
    export_logreg_json_bundle(fail_p, ready_p, ac, pc, out)
    loaded = load_json_bundle(out)

    np.testing.assert_allclose(
        loaded.predict_fail_probs(feats[0]),
        fail_p.predict_proba(feats[0])[:, 1],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        loaded.predict_ready_probs(feats[0]),
        ready_p.predict_proba(feats[0])[:, 1],
        atol=1e-5,
    )
    assert loaded.abort_calibrator.threshold == ac.threshold
    assert loaded.positive_calibrator.threshold == pc.threshold
