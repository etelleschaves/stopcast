"""Reproducible unseen-repo and cross-harness OOD benchmarks on real public trajectories."""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from stopcast.baselines import (
    apply_naive_threshold,
    baseline_fixed_step_cap,
    baseline_heuristic_loop_killer,
    baseline_positive_heuristic,
    calibrate_naive_per_step_threshold,
)
from stopcast.conformal import (
    ConformalAbortCalibrator,
    ConformalPositiveCalibrator,
    OnlineACIRecalibrator,
)
from stopcast.features import (
    FEATURE_NAMES,
    extract_trajectory_features,
    last_source_edit_index,
)
from stopcast.model import (
    TwoSidedStopcastBundle,
    export_logreg_json_bundle,
    fit_two_sided_models,
)
from stopcast.parsers import iter_openhands_parquet, iter_swe_smith_parquet


@dataclass
class ExtractedCorpus:
    trajectory_ids: list[str]
    repos: list[str]
    models: list[str]
    resolved: np.ndarray  # bool (N,)
    features: list[np.ndarray]  # list of (T_i, D)
    step_tokens: list[np.ndarray]  # list of (T_i,)
    last_source_edit: list[int | None]
    n_steps: np.ndarray  # int (N,)
    has_test_regression: np.ndarray  # bool (N,)
    post_edit_lag_steps: np.ndarray  # int (N,), -1 if not resolved or no source edit
    post_edit_lag_tokens: np.ndarray  # float (N,)


def _repo_bucket(repo: str) -> float:
    """Deterministic [0, 1) hash bucket per repository for leak-free group splits."""
    h = hashlib.sha256(repo.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def extract_corpus(trajs: Any, *, min_steps: int = 2) -> ExtractedCorpus:
    t_ids: list[str] = []
    repos: list[str] = []
    models: list[str] = []
    resolved_list: list[bool] = []
    features: list[np.ndarray] = []
    step_tokens: list[np.ndarray] = []
    last_edits: list[int | None] = []
    n_steps_list: list[int] = []
    regressions: list[bool] = []
    lag_steps: list[int] = []
    lag_tokens: list[float] = []

    reg_idx = FEATURE_NAMES.index("test_regressions")

    for traj in trajs:
        if traj.resolved is None:
            continue
        X, toks = extract_trajectory_features(traj, exclude_finish=True)
        T = len(X)
        if T < min_steps:
            continue
        last_edit = last_source_edit_index(traj, exclude_finish=True)
        is_res = bool(traj.resolved)

        t_ids.append(traj.trajectory_id)
        repos.append(traj.repo or "unknown/unknown")
        models.append(traj.model or "unknown")
        resolved_list.append(is_res)
        features.append(X)
        step_tokens.append(toks)
        last_edits.append(last_edit)
        n_steps_list.append(T)
        regressions.append(bool(X[-1, reg_idx] >= 1.0))

        if is_res and last_edit is not None and last_edit < T:
            lag_steps.append(int((T - 1) - last_edit))
            lag_tokens.append(float(np.sum(toks[last_edit + 1 :])))
        else:
            lag_steps.append(-1)
            lag_tokens.append(0.0)

    return ExtractedCorpus(
        trajectory_ids=t_ids,
        repos=repos,
        models=models,
        resolved=np.asarray(resolved_list, dtype=bool),
        features=features,
        step_tokens=step_tokens,
        last_source_edit=last_edits,
        n_steps=np.asarray(n_steps_list, dtype=np.int32),
        has_test_regression=np.asarray(regressions, dtype=bool),
        post_edit_lag_steps=np.asarray(lag_steps, dtype=np.int32),
        post_edit_lag_tokens=np.asarray(lag_tokens, dtype=np.float64),
    )


def _extract_openhands_row_group(args: tuple[str, int]) -> ExtractedCorpus:
    parquet_path, rg_idx = args
    return extract_corpus(iter_openhands_parquet(parquet_path, row_groups=[rg_idx]))


def _concat_corpora(parts: list[ExtractedCorpus]) -> ExtractedCorpus:
    return ExtractedCorpus(
        trajectory_ids=[x for c in parts for x in c.trajectory_ids],
        repos=[x for c in parts for x in c.repos],
        models=[x for c in parts for x in c.models],
        resolved=np.concatenate([c.resolved for c in parts]),
        features=[x for c in parts for x in c.features],
        step_tokens=[x for c in parts for x in c.step_tokens],
        last_source_edit=[x for c in parts for x in c.last_source_edit],
        n_steps=np.concatenate([c.n_steps for c in parts]),
        has_test_regression=np.concatenate([c.has_test_regression for c in parts]),
        post_edit_lag_steps=np.concatenate([c.post_edit_lag_steps for c in parts]),
        post_edit_lag_tokens=np.concatenate([c.post_edit_lag_tokens for c in parts]),
    )


def extract_openhands_corpus(
    parquet_path: str | Path,
    *,
    limit: int | None = None,
    max_workers: int | None = None,
) -> ExtractedCorpus:
    """Extract OpenHands trajectories, parallelizing across Parquet row groups when full."""
    if limit is not None:
        return extract_corpus(iter_openhands_parquet(parquet_path, limit=limit))
    pf = pq.ParquetFile(parquet_path)
    n_rg = pf.metadata.num_row_groups
    workers = max_workers or min(max(1, (os.cpu_count() or 4) - 2), 6, n_rg)
    if workers <= 1 or n_rg <= 1:
        return extract_corpus(iter_openhands_parquet(parquet_path))
    tasks = [(str(parquet_path), rg) for rg in range(n_rg)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_extract_openhands_row_group, tasks))
    return _concat_corpora(parts)


def extract_swe_smith_corpus(
    parquet_paths: list[str | Path],
    *,
    limit: int | None = None,
) -> ExtractedCorpus:
    return extract_corpus(iter_swe_smith_parquet(parquet_paths, limit=limit))


def subset_corpus(corpus: ExtractedCorpus, indices: np.ndarray) -> ExtractedCorpus:
    idx_list = indices.tolist()
    return ExtractedCorpus(
        trajectory_ids=[corpus.trajectory_ids[i] for i in idx_list],
        repos=[corpus.repos[i] for i in idx_list],
        models=[corpus.models[i] for i in idx_list],
        resolved=corpus.resolved[indices],
        features=[corpus.features[i] for i in idx_list],
        step_tokens=[corpus.step_tokens[i] for i in idx_list],
        last_source_edit=[corpus.last_source_edit[i] for i in idx_list],
        n_steps=corpus.n_steps[indices],
        has_test_regression=corpus.has_test_regression[indices],
        post_edit_lag_steps=corpus.post_edit_lag_steps[indices],
        post_edit_lag_tokens=corpus.post_edit_lag_tokens[indices],
    )


def split_by_repo(
    corpus: ExtractedCorpus,
    *,
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
) -> tuple[ExtractedCorpus, ExtractedCorpus, ExtractedCorpus]:
    """Split strictly by repository so zero repos overlap across train/cal/test."""
    train_idx: list[int] = []
    cal_idx: list[int] = []
    test_idx: list[int] = []

    for i, repo in enumerate(corpus.repos):
        b = _repo_bucket(repo)
        if b < train_frac:
            train_idx.append(i)
        elif b < train_frac + cal_frac:
            cal_idx.append(i)
        else:
            test_idx.append(i)

    return (
        subset_corpus(corpus, np.asarray(train_idx, dtype=np.int64)),
        subset_corpus(corpus, np.asarray(cal_idx, dtype=np.int64)),
        subset_corpus(corpus, np.asarray(test_idx, dtype=np.int64)),
    )


def evaluate_abort_policy(
    corpus: ExtractedCorpus,
    stop_steps: list[int | None],
    *,
    name: str,
    target_alpha: float | None = None,
) -> dict[str, Any]:
    """Compute honest stopping metrics for any negative (abort) policy."""
    n = len(corpus.resolved)
    resolved = corpus.resolved
    n_res = int(np.sum(resolved))
    n_fail = int(n - n_res)

    false_aborts = 0
    true_aborts = 0
    total_steps = 0
    saved_steps_all = 0
    failed_total_steps = 0
    failed_saved_steps = 0
    total_tokens = 0.0
    saved_tokens_all = 0.0
    failed_total_tokens = 0.0
    failed_saved_tokens = 0.0

    for i in range(n):
        T = int(corpus.n_steps[i])
        toks = corpus.step_tokens[i]
        tot_tok = float(np.sum(toks))
        total_steps += T
        total_tokens += tot_tok
        if not resolved[i]:
            failed_total_steps += T
            failed_total_tokens += tot_tok

        st = stop_steps[i]
        if st is not None and 0 <= st < T - 1:
            rem_steps = (T - 1) - st
            rem_toks = float(np.sum(toks[st + 1 :]))
            saved_steps_all += rem_steps
            saved_tokens_all += rem_toks
            if resolved[i]:
                false_aborts += 1
            else:
                true_aborts += 1
                failed_saved_steps += rem_steps
                failed_saved_tokens += rem_toks

    far = (false_aborts / n_res) if n_res > 0 else 0.0
    # Macro-averaged per-repo false-abort rate (measures repo-level exchangeability directly)
    repo_res_counts: dict[str, int] = {}
    repo_fa_counts: dict[str, int] = {}
    for i in range(n):
        if not resolved[i]:
            continue
        r = corpus.repos[i]
        repo_res_counts[r] = repo_res_counts.get(r, 0) + 1
        st = stop_steps[i]
        if st is not None and 0 <= st < int(corpus.n_steps[i]) - 1:
            repo_fa_counts[r] = repo_fa_counts.get(r, 0) + 1
    macro_repo_far = (
        float(np.mean([repo_fa_counts.get(r, 0) / cnt for r, cnt in repo_res_counts.items()]))
        if repo_res_counts
        else 0.0
    )

    recall_fail = (true_aborts / n_fail) if n_fail > 0 else 0.0
    orig_res_rate = n_res / max(n, 1)
    net_res_rate = (n_res - false_aborts) / max(n, 1)

    return {
        "policy": name,
        "target_alpha": target_alpha,
        "n_trajectories": n,
        "false_abort_rate": round(far, 5),
        "macro_repo_false_abort_rate": round(macro_repo_far, 5),
        "false_aborts": false_aborts,
        "true_abort_recall": round(recall_fail, 5),
        "true_aborts": true_aborts,
        "failed_steps_saved_pct": round(100.0 * failed_saved_steps / max(failed_total_steps, 1), 2),
        "failed_tokens_saved_pct": round(
            100.0 * failed_saved_tokens / max(failed_total_tokens, 1.0), 2
        ),
        "total_steps_saved_pct": round(100.0 * saved_steps_all / max(total_steps, 1), 2),
        "total_tokens_saved_pct": round(100.0 * saved_tokens_all / max(total_tokens, 1.0), 2),
        "orig_resolve_rate_pct": round(100.0 * orig_res_rate, 2),
        "net_resolve_rate_pct": round(100.0 * net_res_rate, 2),
    }


def evaluate_positive_policy(
    corpus: ExtractedCorpus,
    lock_steps: list[int | None],
    *,
    name: str,
    target_alpha: float | None = None,
) -> dict[str, Any]:
    """Evaluate positive stopping ("Lock & Ship") strictly against observed last_source_edit."""
    n = len(corpus.resolved)
    premature_locks = 0
    valid_locks = 0
    lag_steps_saved = 0
    lag_tokens_saved = 0.0
    total_lag_steps = int(np.sum(corpus.post_edit_lag_steps[corpus.post_edit_lag_steps >= 0]))
    total_lag_tokens = float(np.sum(corpus.post_edit_lag_tokens[corpus.post_edit_lag_steps >= 0]))

    for i in range(n):
        st = lock_steps[i]
        if st is None:
            continue
        T = int(corpus.n_steps[i])
        if st >= T - 1:
            continue
        is_res = bool(corpus.resolved[i])
        last_edit = corpus.last_source_edit[i]
        if is_res and last_edit is not None and st >= last_edit:
            valid_locks += 1
            lag_steps_saved += (T - 1) - st
            lag_tokens_saved += float(np.sum(corpus.step_tokens[i][st + 1 :]))
        else:
            premature_locks += 1

    return {
        "policy": name,
        "target_alpha": target_alpha,
        "n_trajectories": n,
        "premature_lock_rate": round(premature_locks / max(n, 1), 5),
        "premature_locks": premature_locks,
        "valid_locks": valid_locks,
        "post_edit_lag_steps_saved_pct": round(
            100.0 * lag_steps_saved / max(total_lag_steps, 1), 2
        ),
        "post_edit_lag_tokens_saved_pct": round(
            100.0 * lag_tokens_saved / max(total_lag_tokens, 1.0), 2
        ),
    }


def corpus_diagnostics(corpus: ExtractedCorpus, name: str) -> dict[str, Any]:
    res = corpus.resolved
    fail = ~res
    lag_mask = corpus.post_edit_lag_steps >= 0
    lag_steps = corpus.post_edit_lag_steps[lag_mask]
    lag_toks = corpus.post_edit_lag_tokens[lag_mask]
    res_toks = np.asarray(
        [float(np.sum(corpus.step_tokens[i])) for i in np.flatnonzero(lag_mask)], dtype=np.float64
    )

    return {
        "dataset": name,
        "n_trajectories": int(len(res)),
        "n_unique_repos": int(len(set(corpus.repos))),
        "n_resolved": int(np.sum(res)),
        "n_failed": int(np.sum(fail)),
        "resolve_rate_pct": round(100.0 * float(np.mean(res)), 2),
        "mean_steps_resolved": round(float(np.mean(corpus.n_steps[res])), 2)
        if np.any(res)
        else 0.0,
        "median_steps_resolved": float(np.median(corpus.n_steps[res])) if np.any(res) else 0.0,
        "mean_steps_failed": round(float(np.mean(corpus.n_steps[fail])), 2)
        if np.any(fail)
        else 0.0,
        "median_steps_failed": float(np.median(corpus.n_steps[fail])) if np.any(fail) else 0.0,
        "pct_runs_with_test_regression": round(
            100.0 * float(np.mean(corpus.has_test_regression)), 2
        ),
        "resolved_with_post_edit_lag_pct": round(100.0 * float(np.mean(lag_steps > 0)), 2)
        if len(lag_steps)
        else 0.0,
        "mean_post_edit_lag_steps": round(float(np.mean(lag_steps)), 2) if len(lag_steps) else 0.0,
        "median_post_edit_lag_steps": float(np.median(lag_steps)) if len(lag_steps) else 0.0,
        "post_edit_lag_token_share_pct": round(
            100.0 * float(np.sum(lag_toks) / max(float(np.sum(res_toks)), 1.0)), 2
        )
        if len(lag_steps)
        else 0.0,
    }


def _predict_batch(model: Any, features: list[np.ndarray]) -> list[np.ndarray]:
    """Fast vectorized prediction over a list of variable-length feature arrays."""
    lengths = [len(X) for X in features]
    non_empty = [X for X in features if len(X) > 0]
    if not non_empty:
        return [np.empty((0,), dtype=np.float64) for _ in features]
    stacked = np.vstack(non_empty)
    probs = np.asarray(model.predict_proba(stacked)[:, 1], dtype=np.float64)
    out: list[np.ndarray] = []
    pos = 0
    for ln in lengths:
        if ln == 0:
            out.append(np.empty((0,), dtype=np.float64))
        else:
            out.append(probs[pos : pos + ln])
            pos += ln
    return out


def run_full_benchmark(
    openhands_parquet: str | Path,
    swe_smith_parquets: list[str | Path] | None = None,
    *,
    openhands_limit: int | None = None,
    swe_smith_limit: int | None = None,
    save_bundle_path: str | Path | None = None,
    save_json_bundle_path: str | Path | None = None,
    save_report_path: str | Path | None = None,
    min_abort_step: int = 8,
    min_positive_step: int = 4,
    ema_beta: float = 0.55,
    seed: int = 42,
) -> dict[str, Any]:
    """Run end-to-end real-data benchmark: unseen-repo split + cross-harness OOD shift."""
    t0 = time.perf_counter()

    # 1. Extract OpenHands SWE-rebench corpus (parallelized across row groups when full)
    oh_corpus = extract_openhands_corpus(openhands_parquet, limit=openhands_limit)
    train_c, cal_c, test_c = split_by_repo(oh_corpus, train_frac=0.60, cal_frac=0.20)

    # Verify zero repo leakage
    assert set(train_c.repos).isdisjoint(set(cal_c.repos))
    assert set(train_c.repos).isdisjoint(set(test_c.repos))
    assert set(cal_c.repos).isdisjoint(set(test_c.repos))

    # 2. Fit LightGBM and Logistic Regression ablation on training repos
    lgb_fail, lgb_ready = fit_two_sided_models(
        train_c.features, train_c.resolved, train_c.last_source_edit, model_kind="lgbm", seed=seed
    )
    lr_fail, lr_ready = fit_two_sided_models(
        train_c.features, train_c.resolved, train_c.last_source_edit, model_kind="logreg", seed=seed
    )

    # Vectorized inference on cal & unseen-repo test
    cal_fail_lgb = _predict_batch(lgb_fail, cal_c.features)
    test_fail_lgb = _predict_batch(lgb_fail, test_c.features)
    cal_ready_lgb = _predict_batch(lgb_ready, cal_c.features)
    test_ready_lgb = _predict_batch(lgb_ready, test_c.features)

    cal_fail_lr = _predict_batch(lr_fail, cal_c.features)
    test_fail_lr = _predict_batch(lr_fail, test_c.features)
    cal_ready_lr = _predict_batch(lr_ready, cal_c.features)

    # 3. Evaluate Negative Stopping (Abort) policies on Unseen Repos
    neg_results: list[dict[str, Any]] = []
    neg_results.append(evaluate_abort_policy(test_c, [None] * len(test_c.resolved), name="No Stop"))

    # Fixed step cap calibrated on cal_c resolved runs to match ~5% false abort rate
    cap_95 = int(np.quantile(cal_c.n_steps[cal_c.resolved], 0.95))
    cap_90 = int(np.quantile(cal_c.n_steps[cal_c.resolved], 0.90))
    neg_results.append(
        evaluate_abort_policy(
            test_c,
            [baseline_fixed_step_cap(X, cap_95) for X in test_c.features],
            name=f"Fixed Step Cap (T={cap_95}, cal p95)",
            target_alpha=0.05,
        )
    )
    neg_results.append(
        evaluate_abort_policy(
            test_c,
            [baseline_fixed_step_cap(X, cap_90) for X in test_c.features],
            name=f"Fixed Step Cap (T={cap_90}, cal p90)",
            target_alpha=0.10,
        )
    )

    # Heuristic loop-killer baseline
    neg_results.append(
        evaluate_abort_policy(
            test_c,
            [baseline_heuristic_loop_killer(X, min_step=min_abort_step) for X in test_c.features],
            name="Heuristic Loop-Killer",
        )
    )

    # Naive per-step conformal threshold (demonstrates optional-stopping failure!)
    naive_tau = calibrate_naive_per_step_threshold(
        cal_fail_lgb, cal_c.resolved, alpha=0.05, min_step=min_abort_step
    )
    neg_results.append(
        evaluate_abort_policy(
            test_c,
            [apply_naive_threshold(p, naive_tau, min_step=min_abort_step) for p in test_fail_lgb],
            name="Naive Per-Step Threshold (alpha=0.05, peeking bug)",
            target_alpha=0.05,
        )
    )

    # Logistic Regression Selection-Safe Conformal ablation
    lr_cal_05 = ConformalAbortCalibrator(
        alpha=0.05, min_step=min_abort_step, ema_beta=ema_beta
    ).fit(cal_fail_lr, cal_c.resolved)
    neg_results.append(
        evaluate_abort_policy(
            test_c,
            [lr_cal_05.stop_step(p) for p in test_fail_lr],
            name="Stopcast LogReg Selection-Safe Conformal (alpha=0.05)",
            target_alpha=0.05,
        )
    )

    # LightGBM Selection-Safe Conformal across alpha = 0.02, 0.05, 0.10
    lgb_cal_by_alpha: dict[float, ConformalAbortCalibrator] = {}
    for alpha in (0.02, 0.05, 0.10):
        cal_obj = ConformalAbortCalibrator(
            alpha=alpha, min_step=min_abort_step, ema_beta=ema_beta
        ).fit(cal_fail_lgb, cal_c.resolved)
        lgb_cal_by_alpha[alpha] = cal_obj
        res = evaluate_abort_policy(
            test_c,
            [cal_obj.stop_step(p) for p in test_fail_lgb],
            name=f"Stopcast LightGBM Selection-Safe Conformal (alpha={alpha:.2f})",
            target_alpha=alpha,
        )
        res["conformal_threshold"] = round(cal_obj.threshold, 5)
        neg_results.append(res)

    # Repo-Clustered (Inverse-Repo-Size Weighted) Conformal comparison at alpha = 0.02, 0.05, 0.10
    clustered_results: list[dict[str, Any]] = []
    for alpha in (0.02, 0.05, 0.10):
        pooled_obj = lgb_cal_by_alpha[alpha]
        pooled_eval = evaluate_abort_policy(
            test_c,
            [pooled_obj.stop_step(p) for p in test_fail_lgb],
            name=f"Pooled Conformal (alpha={alpha:.2f})",
            target_alpha=alpha,
        )
        pooled_eval["conformal_threshold"] = round(pooled_obj.threshold, 5)
        clustered_results.append(pooled_eval)

        w_obj = ConformalAbortCalibrator(
            alpha=alpha, min_step=min_abort_step, ema_beta=ema_beta
        ).fit(cal_fail_lgb, cal_c.resolved, cal_groups=cal_c.repos, group_weighting="inverse_size")
        w_eval = evaluate_abort_policy(
            test_c,
            [w_obj.stop_step(p) for p in test_fail_lgb],
            name=f"Repo-Clustered Weighted Conformal (alpha={alpha:.2f})",
            target_alpha=alpha,
        )
        w_eval["conformal_threshold"] = round(w_obj.threshold, 5)
        clustered_results.append(w_eval)

    # 4. Evaluate Positive Stopping (Termination Lag) on Unseen Repos
    pos_results: list[dict[str, Any]] = []
    pos_results.append(
        evaluate_positive_policy(
            test_c,
            [
                baseline_positive_heuristic(X, min_step=min_positive_step, idle_steps_after_green=3)
                for X in test_c.features
            ],
            name="Heuristic (tests green + 3 idle steps)",
        )
    )
    pos_cal_05: ConformalPositiveCalibrator | None = None
    for alpha in (0.05, 0.10):
        pcal = ConformalPositiveCalibrator(
            alpha=alpha, min_step=min_positive_step, ema_beta=0.65
        ).fit(cal_ready_lgb, cal_c.resolved, cal_c.last_source_edit)
        if alpha == 0.05:
            pos_cal_05 = pcal
        res = evaluate_positive_policy(
            test_c,
            [pcal.lock_step(p) for p in test_ready_lgb],
            name=f"Stopcast Positive Conformal (alpha={alpha:.2f})",
            target_alpha=alpha,
        )
        res["conformal_threshold"] = round(pcal.threshold, 5)
        pos_results.append(res)

    # 5. Top LightGBM feature importances (gain) for interpretability
    importances = lgb_fail.booster_.feature_importance(importance_type="gain")
    top_feat_idx = np.argsort(importances)[::-1][:12]
    top_features = [
        {"feature": FEATURE_NAMES[i], "gain": round(float(importances[i]), 1)} for i in top_feat_idx
    ]

    # 6. Cross-Harness + Cross-Model OOD Evaluation on SWE-smith (if provided)
    ood_section: dict[str, Any] | None = None
    if swe_smith_parquets:
        sm_corpus = extract_swe_smith_corpus(swe_smith_parquets, limit=swe_smith_limit)
        sm_fail_lgb = _predict_batch(lgb_fail, sm_corpus.features)
        sm_ready_lgb = _predict_batch(lgb_ready, sm_corpus.features)

        cal_05 = lgb_cal_by_alpha[0.05]
        ood_policies: list[dict[str, Any]] = []
        ood_policies.append(
            evaluate_abort_policy(
                sm_corpus,
                [
                    baseline_heuristic_loop_killer(X, min_step=min_abort_step)
                    for X in sm_corpus.features
                ],
                name="OOD Heuristic Loop-Killer",
            )
        )
        # Zero-shot transfer (OpenHands model + OpenHands threshold)
        ood_policies.append(
            evaluate_abort_policy(
                sm_corpus,
                [cal_05.stop_step(p) for p in sm_fail_lgb],
                name="Zero-Shot Transfer (OpenHands threshold, alpha=0.05)",
                target_alpha=0.05,
            )
        )

        # Few-shot target recalibration on first K SWE-smith trajectories (by repo split!)
        sm_repos_unique = sorted(set(sm_corpus.repos))
        rng = np.random.default_rng(seed)
        perm_repos = rng.permutation(sm_repos_unique)
        n_cal_repos = max(1, int(0.15 * len(perm_repos)))
        cal_repo_set = set(perm_repos[:n_cal_repos].tolist())
        sm_cal_idx = np.asarray(
            [i for i, r in enumerate(sm_corpus.repos) if r in cal_repo_set], dtype=np.int64
        )
        sm_eval_idx = np.asarray(
            [i for i, r in enumerate(sm_corpus.repos) if r not in cal_repo_set], dtype=np.int64
        )
        sm_cal_c = subset_corpus(sm_corpus, sm_cal_idx)
        sm_eval_c = subset_corpus(sm_corpus, sm_eval_idx)
        sm_cal_probs = [sm_fail_lgb[i] for i in sm_cal_idx.tolist()]
        sm_eval_probs = [sm_fail_lgb[i] for i in sm_eval_idx.tolist()]

        recal_05 = ConformalAbortCalibrator(
            alpha=0.05, min_step=min_abort_step, ema_beta=ema_beta
        ).fit(sm_cal_probs, sm_cal_c.resolved)
        recal_res = evaluate_abort_policy(
            sm_eval_c,
            [recal_05.stop_step(p) for p in sm_eval_probs],
            name=f"Few-Shot Recalibrated (1-param threshold on {len(sm_cal_idx)} target runs, alpha=0.05)",
            target_alpha=0.05,
        )
        recal_res["conformal_threshold"] = round(recal_05.threshold, 5)
        ood_policies.append(recal_res)

        # Online ACI recalibration over shuffled stream of SWE-smith runs
        order = rng.permutation(len(sm_corpus.resolved))
        aci = OnlineACIRecalibrator(
            target_alpha=0.05,
            gamma=0.015,
            window_size=250,
            min_step=min_abort_step,
            ema_beta=ema_beta,
        )
        aci_stops: list[int | None] = [None] * len(sm_corpus.resolved)
        for idx in order.tolist():
            st, _ = aci.evaluate_and_update(
                sm_fail_lgb[idx],
                bool(sm_corpus.resolved[idx]),
                fallback_threshold=cal_05.threshold,
            )
            aci_stops[idx] = st
        ood_policies.append(
            evaluate_abort_policy(
                sm_corpus,
                aci_stops,
                name="Online ACI Recalibration (streaming, alpha=0.05)",
                target_alpha=0.05,
            )
        )

        # Positive zero-shot on SWE-smith
        ood_pos = evaluate_positive_policy(
            sm_corpus,
            [pos_cal_05.lock_step(p) for p in sm_ready_lgb]
            if pos_cal_05
            else [None] * len(sm_corpus.resolved),
            name="Zero-Shot Positive Conformal (alpha=0.05)",
            target_alpha=0.05,
        )

        ood_section = {
            "diagnostics": corpus_diagnostics(sm_corpus, "SWE-bench/SWE-smith-trajectories (tool)"),
            "negative_policies": ood_policies,
            "positive_zero_shot": ood_pos,
        }

    # 7. Save default alpha=0.05 production bundle for CLI watch/analyze
    if save_bundle_path is not None and pos_cal_05 is not None:
        bundle = TwoSidedStopcastBundle(
            model_kind="lgbm",
            feature_names=FEATURE_NAMES,
            fail_model=lgb_fail,
            ready_model=lgb_ready,
            abort_calibrator=lgb_cal_by_alpha[0.05],
            positive_calibrator=pos_cal_05,
            metadata={
                "train_dataset": "nebius/SWE-rebench-openhands-trajectories",
                "n_train_trajectories": int(len(train_c.resolved)),
                "n_cal_trajectories": int(len(cal_c.resolved)),
                "n_test_trajectories": int(len(test_c.resolved)),
                "n_train_repos": int(len(set(train_c.repos))),
                "n_cal_repos": int(len(set(cal_c.repos))),
                "n_test_repos": int(len(set(test_c.repos))),
            },
        )
        bundle.save(save_bundle_path)

    if save_json_bundle_path is not None:
        lr_pos_05 = ConformalPositiveCalibrator(
            alpha=0.05, min_step=min_positive_step, ema_beta=0.65
        ).fit(cal_ready_lr, cal_c.resolved, cal_c.last_source_edit)
        export_logreg_json_bundle(
            lr_fail,
            lr_ready,
            lr_cal_05,
            lr_pos_05,
            save_json_bundle_path,
            metadata={
                "train_dataset": "nebius/SWE-rebench-openhands-trajectories",
                "n_train_trajectories": int(len(train_c.resolved)),
                "n_cal_trajectories": int(len(cal_c.resolved)),
                "n_train_repos": int(len(set(train_c.repos))),
                "n_cal_repos": int(len(set(cal_c.repos))),
            },
        )

    report: dict[str, Any] = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "openhands_diagnostics": {
            "full": corpus_diagnostics(oh_corpus, "nebius/SWE-rebench-openhands-trajectories"),
            "train": corpus_diagnostics(train_c, "train (60% repos)"),
            "calibration": corpus_diagnostics(cal_c, "calibration (20% repos)"),
            "test_unseen_repos": corpus_diagnostics(test_c, "test (20% unseen repos)"),
        },
        "unseen_repo_negative_policies": neg_results,
        "repo_clustered_conformal_comparison": clustered_results,
        "unseen_repo_positive_policies": pos_results,
        "top_failure_features": top_features,
        "cross_harness_ood": ood_section,
    }

    if save_report_path is not None:
        p = Path(save_report_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
