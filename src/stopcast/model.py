"""Prefix survival / failure hazard & post-solution readiness models.

Uses LightGBM on strictly causal prefix features, with a logistic regression ablation
and clean JSON/joblib serialization for the daily-use CLI watcher.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from stopcast.conformal import ConformalAbortCalibrator, ConformalPositiveCalibrator
from stopcast.features import FEATURE_NAMES


def _stack_prefix_dataset(
    traj_features: list[np.ndarray],
    traj_resolved: np.ndarray,
    traj_last_source_edit: list[int | None],
    *,
    max_steps_per_traj: int | None = 40,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten trajectory prefixes into (X, y_fail, y_ready, sample_weight).

    Sample weights normalize each trajectory to total weight 1.0 so very long failed
    trajectories do not dominate shorter resolved trajectories during training.
    """
    rng = np.random.default_rng(seed)
    xs: list[np.ndarray] = []
    yf: list[np.ndarray] = []
    yr: list[np.ndarray] = []
    ws: list[np.ndarray] = []

    for X, is_res, last_edit in zip(
        traj_features, traj_resolved, traj_last_source_edit, strict=True
    ):
        T = len(X)
        if T == 0:
            continue
        if max_steps_per_traj is not None and T > max_steps_per_traj:
            idx = np.sort(rng.choice(T, size=max_steps_per_traj, replace=False))
            X_sub = X[idx]
        else:
            idx = np.arange(T)
            X_sub = X

        n_sel = len(idx)
        y_fail = np.full(n_sel, 0.0 if is_res else 1.0, dtype=np.float32)
        if is_res and last_edit is not None:
            y_ready = (idx >= last_edit).astype(np.float32)
        else:
            y_ready = np.zeros(n_sel, dtype=np.float32)

        w = np.full(n_sel, 1.0 / n_sel, dtype=np.float32)
        xs.append(X_sub)
        yf.append(y_fail)
        yr.append(y_ready)
        ws.append(w)

    return (
        np.vstack(xs),
        np.concatenate(yf),
        np.concatenate(yr),
        np.concatenate(ws),
    )


def _make_lgbm(seed: int = 42) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=250,
        learning_rate=0.045,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def _make_logreg(seed: int = 42) -> Pipeline:
    try:
        clf = LogisticRegression(max_iter=400, random_state=seed)
    except TypeError:
        clf = LogisticRegression(max_iter=400, random_state=seed)
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


@dataclass
class _JsonLinearModel:
    """Zero-pickle standardized logistic regression predictor loaded from pure JSON."""

    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = (
            (np.asarray(X, dtype=np.float64) - self.mean) / self.scale
        ) @ self.coef + self.intercept
        z = np.clip(z, -40.0, 40.0)
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1.0 - p1, p1])


def export_logreg_json_bundle(
    fail_pipe: Pipeline,
    ready_pipe: Pipeline,
    abort_cal: ConformalAbortCalibrator,
    pos_cal: ConformalPositiveCalibrator,
    out_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export a zero-pickle JSON conformal bundle (~10 KB) safe to commit to Git."""

    def _pack_pipe(pipe: Pipeline) -> dict[str, Any]:
        scaler: StandardScaler = pipe.named_steps["scaler"]
        clf: LogisticRegression = pipe.named_steps["clf"]
        return {
            "mean": [round(float(x), 8) for x in scaler.mean_],
            "scale": [round(float(x), 8) for x in scaler.scale_],
            "coef": [round(float(x), 8) for x in clf.coef_[0]],
            "intercept": round(float(clf.intercept_[0]), 8),
        }

    # Subsample calibration quantiles (256 sorted order stats) for compact conformal p-values
    def _compact_scores(arr: np.ndarray, k: int = 256) -> list[float]:
        finite = np.sort(arr[np.isfinite(arr)])
        if len(finite) == 0:
            return []
        if len(finite) <= k:
            return [round(float(v), 6) for v in finite]
        idx = np.linspace(0, len(finite) - 1, k).round().astype(int)
        return [round(float(finite[i]), 6) for i in idx]

    payload = {
        "format": "stopcast-json-conformal-v1",
        "model_kind": "logreg-json",
        "feature_names": list(FEATURE_NAMES),
        "fail_model": _pack_pipe(fail_pipe),
        "ready_model": _pack_pipe(ready_pipe),
        "abort_calibrator": {
            "alpha": abort_cal.alpha,
            "min_step": abort_cal.min_step,
            "ema_beta": abort_cal.ema_beta,
            "early_damping": abort_cal.early_damping,
            "threshold": abort_cal.threshold,
            "safe_prefix_threshold": abort_cal.safe_prefix_threshold,
            "n_cal_resolved": abort_cal.n_cal_resolved,
            "cal_max_scores_sample": _compact_scores(abort_cal.cal_max_scores),
        },
        "positive_calibrator": {
            "alpha": pos_cal.alpha,
            "min_step": pos_cal.min_step,
            "ema_beta": pos_cal.ema_beta,
            "threshold": pos_cal.threshold,
            "n_cal": pos_cal.n_cal,
            "cal_unready_max_scores_sample": _compact_scores(pos_cal.cal_unready_max_scores),
        },
        "metadata": dict(metadata or {}),
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return p


def load_json_bundle(path: str | Path) -> TwoSidedStopcastBundle:
    """Load a zero-pickle JSON conformal bundle."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("format") != "stopcast-json-conformal-v1":
        raise ValueError(f"Unsupported bundle format: {d.get('format')}")

    def _unpack(m: dict[str, Any]) -> _JsonLinearModel:
        return _JsonLinearModel(
            mean=np.asarray(m["mean"], dtype=np.float64),
            scale=np.asarray(m["scale"], dtype=np.float64),
            coef=np.asarray(m["coef"], dtype=np.float64),
            intercept=float(m["intercept"]),
        )

    ac = d["abort_calibrator"]
    abort_cal = ConformalAbortCalibrator(
        alpha=float(ac["alpha"]),
        min_step=int(ac["min_step"]),
        ema_beta=float(ac["ema_beta"]),
        early_damping=float(ac.get("early_damping", 0.0)),
        threshold=float(ac["threshold"]),
        safe_prefix_threshold=float(ac["safe_prefix_threshold"]),
        n_cal_resolved=int(ac["n_cal_resolved"]),
        cal_max_scores=np.asarray(ac.get("cal_max_scores_sample", []), dtype=np.float64),
    )
    pc = d["positive_calibrator"]
    pos_cal = ConformalPositiveCalibrator(
        alpha=float(pc["alpha"]),
        min_step=int(pc["min_step"]),
        ema_beta=float(pc["ema_beta"]),
        threshold=float(pc["threshold"]),
        n_cal=int(pc["n_cal"]),
        cal_unready_max_scores=np.asarray(
            pc.get("cal_unready_max_scores_sample", []), dtype=np.float64
        ),
    )
    return TwoSidedStopcastBundle(
        model_kind=str(d.get("model_kind", "logreg-json")),
        feature_names=tuple(d["feature_names"]),
        fail_model=_unpack(d["fail_model"]),
        ready_model=_unpack(d["ready_model"]),
        abort_calibrator=abort_cal,
        positive_calibrator=pos_cal,
        metadata=dict(d.get("metadata", {})),
    )


@dataclass
class TwoSidedStopcastBundle:
    """Trained two-sided predictor + selection-safe conformal calibrators."""

    model_kind: str
    feature_names: tuple[str, ...]
    fail_model: Any
    ready_model: Any
    abort_calibrator: ConformalAbortCalibrator
    positive_calibrator: ConformalPositiveCalibrator
    metadata: dict[str, Any]

    def predict_fail_probs(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty((0,), dtype=np.float64)
        return np.asarray(self.fail_model.predict_proba(X)[:, 1], dtype=np.float64)

    def predict_ready_probs(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty((0,), dtype=np.float64)
        return np.asarray(self.ready_model.predict_proba(X)[:, 1], dtype=np.float64)

    def save_json(self, out_path: str | Path) -> Path:
        """Save a JSON-backed bundle (works for recalibrated default JSON bundles)."""
        if not isinstance(self.fail_model, _JsonLinearModel) or not isinstance(
            self.ready_model, _JsonLinearModel
        ):
            raise TypeError("save_json is only supported for zero-pickle JSON linear bundles")

        def _pack_lin(m: _JsonLinearModel) -> dict[str, Any]:
            return {
                "mean": [round(float(x), 8) for x in m.mean],
                "scale": [round(float(x), 8) for x in m.scale],
                "coef": [round(float(x), 8) for x in m.coef],
                "intercept": round(float(m.intercept), 8),
            }

        def _compact(arr: np.ndarray, k: int = 256) -> list[float]:
            finite = np.sort(arr[np.isfinite(arr)])
            if len(finite) == 0:
                return []
            if len(finite) <= k:
                return [round(float(v), 6) for v in finite]
            idx = np.linspace(0, len(finite) - 1, k).round().astype(int)
            return [round(float(finite[i]), 6) for i in idx]

        payload = {
            "format": "stopcast-json-conformal-v1",
            "model_kind": self.model_kind,
            "feature_names": list(self.feature_names),
            "fail_model": _pack_lin(self.fail_model),
            "ready_model": _pack_lin(self.ready_model),
            "abort_calibrator": {
                "alpha": self.abort_calibrator.alpha,
                "min_step": self.abort_calibrator.min_step,
                "ema_beta": self.abort_calibrator.ema_beta,
                "early_damping": self.abort_calibrator.early_damping,
                "threshold": self.abort_calibrator.threshold,
                "safe_prefix_threshold": self.abort_calibrator.safe_prefix_threshold,
                "n_cal_resolved": self.abort_calibrator.n_cal_resolved,
                "cal_max_scores_sample": _compact(self.abort_calibrator.cal_max_scores),
            },
            "positive_calibrator": {
                "alpha": self.positive_calibrator.alpha,
                "min_step": self.positive_calibrator.min_step,
                "ema_beta": self.positive_calibrator.ema_beta,
                "threshold": self.positive_calibrator.threshold,
                "n_cal": self.positive_calibrator.n_cal,
                "cal_unready_max_scores_sample": _compact(
                    self.positive_calibrator.cal_unready_max_scores
                ),
            },
            "metadata": dict(self.metadata),
        }
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return p

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix.lower() == ".json":
            return self.save_json(p)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, p, compress=3)
        return p

    @classmethod
    def load(cls, path: str | Path) -> TwoSidedStopcastBundle:
        p = Path(path)
        if p.suffix.lower() == ".json":
            return load_json_bundle(p)
        bundle = joblib.load(p)
        if not isinstance(bundle, cls):
            raise TypeError(f"Expected TwoSidedStopcastBundle, got {type(bundle)}")
        return bundle


def fit_two_sided_models(
    train_features: list[np.ndarray],
    train_resolved: np.ndarray,
    train_last_edit: list[int | None],
    *,
    model_kind: str = "lgbm",
    seed: int = 42,
) -> tuple[Any, Any]:
    """Fit prefix failure-hazard model and post-solution readiness model."""
    X_tr, y_fail, y_ready, w_tr = _stack_prefix_dataset(
        train_features,
        train_resolved,
        train_last_edit,
        max_steps_per_traj=40,
        seed=seed,
    )

    if model_kind == "lgbm":
        fail_model = _make_lgbm(seed=seed)
        ready_model = _make_lgbm(seed=seed + 1)
        fail_model.fit(X_tr, y_fail, sample_weight=w_tr)
        ready_model.fit(X_tr, y_ready, sample_weight=w_tr)
    elif model_kind == "logreg":
        fail_model = _make_logreg(seed=seed)
        ready_model = _make_logreg(seed=seed + 1)
        fail_model.fit(X_tr, y_fail, clf__sample_weight=w_tr)
        ready_model.fit(X_tr, y_ready, clf__sample_weight=w_tr)
    else:
        raise ValueError(f"Unknown model_kind: {model_kind}")

    return fail_model, ready_model


def train_and_calibrate_bundle(
    train_features: list[np.ndarray],
    train_resolved: np.ndarray,
    train_last_edit: list[int | None],
    cal_features: list[np.ndarray],
    cal_resolved: np.ndarray,
    cal_last_edit: list[int | None],
    *,
    model_kind: str = "lgbm",
    alpha_abort: float = 0.05,
    alpha_positive: float = 0.05,
    min_abort_step: int = 8,
    min_positive_step: int = 4,
    ema_beta: float = 0.55,
    seed: int = 42,
    metadata: dict[str, Any] | None = None,
) -> TwoSidedStopcastBundle:
    """Train two-sided models on training repos and calibrate selection-safe thresholds on cal repos."""
    fail_model, ready_model = fit_two_sided_models(
        train_features, train_resolved, train_last_edit, model_kind=model_kind, seed=seed
    )

    cal_fail_probs = [
        np.asarray(fail_model.predict_proba(X)[:, 1], dtype=np.float64)
        if len(X) > 0
        else np.empty((0,), dtype=np.float64)
        for X in cal_features
    ]
    cal_ready_probs = [
        np.asarray(ready_model.predict_proba(X)[:, 1], dtype=np.float64)
        if len(X) > 0
        else np.empty((0,), dtype=np.float64)
        for X in cal_features
    ]

    abort_cal = ConformalAbortCalibrator(
        alpha=alpha_abort,
        min_step=min_abort_step,
        ema_beta=ema_beta,
    ).fit(cal_fail_probs, cal_resolved)

    pos_cal = ConformalPositiveCalibrator(
        alpha=alpha_positive,
        min_step=min_positive_step,
        ema_beta=0.65,
    ).fit(cal_ready_probs, cal_resolved, cal_last_edit)

    return TwoSidedStopcastBundle(
        model_kind=model_kind,
        feature_names=FEATURE_NAMES,
        fail_model=fail_model,
        ready_model=ready_model,
        abort_calibrator=abort_cal,
        positive_calibrator=pos_cal,
        metadata=dict(metadata or {}),
    )
