"""Forecasting models, latency/memory benchmarking, and drift/anomaly detection."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import TelemetryConfig
from src.features import SupervisedSplits


@dataclass
class ModelBenchmarkResult:
    """Stores trained forecaster, benchmark metrics, and validation/test predictions."""

    model_name: str
    estimator: Any
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    per_target_test_metrics: Dict[str, Dict[str, float]]
    train_time_s: float
    train_peak_memory_mb: float
    inference_peak_memory_mb: float
    batch_latency_ms_per_sample: float
    single_sample_latency_ms: float
    val_predictions: np.ndarray
    test_predictions: np.ndarray

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return flat dictionary suitable for CSV/JSON serialization."""
        return {
            "model": self.model_name,
            "val_mae": self.val_metrics["mae"],
            "val_rmse": self.val_metrics["rmse"],
            "val_mape_pct": self.val_metrics["mape_pct"],
            "test_mae": self.test_metrics["mae"],
            "test_rmse": self.test_metrics["rmse"],
            "test_mape_pct": self.test_metrics["mape_pct"],
            "train_time_s": self.train_time_s,
            "train_peak_memory_mb": self.train_peak_memory_mb,
            "inference_peak_memory_mb": self.inference_peak_memory_mb,
            "batch_latency_ms_per_sample": self.batch_latency_ms_per_sample,
            "single_sample_latency_ms": self.single_sample_latency_ms,
        }


@dataclass
class AnomalyDetectionResult:
    """Outputs of residual thresholding, rolling z-score drift, and Isolation Forest."""

    timeline_df: pd.DataFrame
    summary: Dict[str, Any]


def build_forecaster_registry(seed: int = 42) -> Dict[str, Any]:
    """Build candidate multi-output forecasting models with graceful optional GBDT support."""
    models: Dict[str, Any] = {
        "Ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=250.0, random_state=seed)),
            ]
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=3,
            n_jobs=-1,
            random_state=seed,
        ),
        "HistGradientBoosting": MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=120,
                learning_rate=0.06,
                max_depth=5,
                max_bins=128,
                min_samples_leaf=10,
                l2_regularization=0.5,
                random_state=seed,
            )
        ),
    }

    # Optional external gradient-boosted libraries; gracefully skip if unavailable
    try:
        from xgboost import XGBRegressor  # type: ignore

        models["XGBoost"] = MultiOutputRegressor(
            XGBRegressor(
                n_estimators=150,
                learning_rate=0.06,
                max_depth=5,
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=-1,
                random_state=seed,
                verbosity=0,
            )
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMRegressor  # type: ignore

        models["LightGBM"] = MultiOutputRegressor(
            LGBMRegressor(
                n_estimators=150,
                learning_rate=0.06,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                n_jobs=-1,
                random_state=seed,
                verbose=-1,
            )
        )
    except ImportError:
        pass

    return models


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    target_names: Optional[List[str]] = None,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
    """Compute overall and per-target MAE, RMSE, and safe MAPE (%)."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)

    n_targets = y_t.shape[1]
    names = target_names or [f"target_{i}" for i in range(n_targets)]

    per_target: Dict[str, Dict[str, float]] = {}
    maes, rmses, mapes = [], [], []

    for idx, name in enumerate(names):
        yt_col = y_t[:, idx]
        yp_col = y_p[:, idx]
        mae = float(mean_absolute_error(yt_col, yp_col))
        rmse = float(root_mean_squared_error(yt_col, yp_col))
        denom = np.maximum(np.abs(yt_col), 1e-3)
        mape_pct = float(np.mean(np.abs((yt_col - yp_col) / denom)) * 100.0)

        per_target[name] = {"mae": mae, "rmse": rmse, "mape_pct": mape_pct}
        maes.append(mae)
        rmses.append(rmse)
        mapes.append(mape_pct)

    overall = {
        "mae": float(np.mean(maes)),
        "rmse": float(np.mean(rmses)),
        "mape_pct": float(np.mean(mapes)),
    }
    return overall, per_target


def _extract_current_baselines(
    meta_df: pd.DataFrame,
    target_columns: Tuple[str, ...],
) -> Optional[np.ndarray]:
    """Return current-step target values ``y(t)`` if present in metadata."""
    cur_cols = [f"current_{col}" for col in target_columns]
    if all(col in meta_df.columns for col in cur_cols):
        return meta_df.loc[:, cur_cols].to_numpy(dtype=np.float32, copy=False)
    return None


def _benchmark_single_model(
    name: str,
    estimator: Any,
    splits: SupervisedSplits,
    config: TelemetryConfig,
) -> ModelBenchmarkResult:
    """Train, evaluate, and benchmark latency and peak memory for one forecaster."""
    X_train = splits.X_train.to_numpy(dtype=np.float32, copy=False)
    y_train = splits.y_train.to_numpy(dtype=np.float32, copy=False)
    X_val = splits.X_val.to_numpy(dtype=np.float32, copy=False)
    y_val = splits.y_val.to_numpy(dtype=np.float32, copy=False)
    X_test = splits.X_test.to_numpy(dtype=np.float32, copy=False)
    y_test = splits.y_test.to_numpy(dtype=np.float32, copy=False)

    cur_train = _extract_current_baselines(splits.meta_train, config.target_columns)
    cur_val = _extract_current_baselines(splits.meta_val, config.target_columns)
    cur_test = _extract_current_baselines(splits.meta_test, config.target_columns)

    use_increment = (
        cur_train is not None and cur_val is not None and cur_test is not None
    )
    y_train_fit = (y_train - cur_train) if use_increment else y_train

    model = clone(estimator)

    # Measure training time and peak Python memory allocation
    tracemalloc.start()
    t0 = time.perf_counter()
    model.fit(X_train, y_train_fit)
    train_time_s = time.perf_counter() - t0
    _, train_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    train_peak_memory_mb = float(train_peak_bytes) / (1024.0 * 1024.0)

    # Validation and test predictions + inference peak memory
    raw_val_pred = np.asarray(model.predict(X_val), dtype=np.float32)
    val_pred = (cur_val + raw_val_pred) if use_increment else raw_val_pred

    tracemalloc.start()
    raw_test_pred = np.asarray(model.predict(X_test), dtype=np.float32)
    test_pred = (cur_test + raw_test_pred) if use_increment else raw_test_pred
    _, infer_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    inference_peak_memory_mb = float(infer_peak_bytes) / (1024.0 * 1024.0)

    # Latency benchmarking (warmup + timed runs)
    for _ in range(config.latency_warmup_runs):
        _ = model.predict(X_test)

    n_test = max(X_test.shape[0], 1)
    t_batch_0 = time.perf_counter()
    for _ in range(config.latency_benchmark_runs):
        _ = model.predict(X_test)
    total_batch_s = time.perf_counter() - t_batch_0
    batch_latency_ms_per_sample = (
        (total_batch_s / config.latency_benchmark_runs) * 1000.0 / n_test
    )

    single_row = X_test[:1]
    t_single_0 = time.perf_counter()
    for _ in range(config.latency_benchmark_runs):
        _ = model.predict(single_row)
    total_single_s = time.perf_counter() - t_single_0
    single_sample_latency_ms = (total_single_s / config.latency_benchmark_runs) * 1000.0

    val_metrics, _ = compute_regression_metrics(
        y_val, val_pred, target_names=splits.target_names
    )
    test_metrics, per_target_test_metrics = compute_regression_metrics(
        y_test, test_pred, target_names=splits.target_names
    )

    return ModelBenchmarkResult(
        model_name=name,
        estimator=model,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        per_target_test_metrics=per_target_test_metrics,
        train_time_s=float(train_time_s),
        train_peak_memory_mb=train_peak_memory_mb,
        inference_peak_memory_mb=inference_peak_memory_mb,
        batch_latency_ms_per_sample=float(batch_latency_ms_per_sample),
        single_sample_latency_ms=float(single_sample_latency_ms),
        val_predictions=val_pred,
        test_predictions=test_pred,
    )


def train_and_benchmark_models(
    splits: SupervisedSplits,
    config: Optional[TelemetryConfig] = None,
) -> Tuple[List[ModelBenchmarkResult], ModelBenchmarkResult]:
    """Train all candidate forecasters and select the best model by validation RMSE."""
    cfg = config or TelemetryConfig()
    registry = build_forecaster_registry(seed=cfg.random_seed)

    results: List[ModelBenchmarkResult] = []
    for name, estimator in registry.items():
        res = _benchmark_single_model(name, estimator, splits, cfg)
        results.append(res)

    best_result = min(results, key=lambda r: r.val_metrics["rmse"])
    return results, best_result


def detect_anomalies_and_drift(
    splits: SupervisedSplits,
    best_model: ModelBenchmarkResult,
    config: Optional[TelemetryConfig] = None,
) -> AnomalyDetectionResult:
    """Detect sudden anomalies and gradual operational drift on test telemetry.

    Combines three complementary signals calibrated strictly on train/validation data:
    1. Forecast residual z-score (standardized against validation residual scale).
    2. Causal rolling z-score & persistence of prediction residuals / sensor drift.
    3. Isolation Forest multivariate feature anomaly score (fit strictly on X_train).
    """
    cfg = config or TelemetryConfig()

    X_train = splits.X_train.to_numpy(dtype=np.float32, copy=False)
    X_test = splits.X_test.to_numpy(dtype=np.float32, copy=False)
    y_val = splits.y_val.to_numpy(dtype=np.float64, copy=False)
    y_test = splits.y_test.to_numpy(dtype=np.float64, copy=False)

    val_residuals = y_val - best_model.val_predictions.astype(np.float64)
    test_residuals = y_test - best_model.test_predictions.astype(np.float64)

    # Calibrate residual scale robustly on validation errors
    val_median = np.median(val_residuals, axis=0)
    val_mad = np.median(np.abs(val_residuals - val_median), axis=0)
    val_std = np.std(val_residuals, axis=0)
    resid_scale = np.maximum(1.4826 * val_mad, val_std)
    resid_scale = np.maximum(resid_scale, 1e-3)

    # Standardized absolute residual score per sample (max across targets)
    norm_resid = np.abs(test_residuals - val_median) / resid_scale
    residual_score = np.max(norm_resid, axis=1)

    # Signed average normalized residual (captures sustained upward thermal/NOx drift)
    signed_mean_resid = np.mean((test_residuals - val_median) / resid_scale, axis=1)

    # Multivariate Isolation Forest fit strictly on X_train
    iforest_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=150,
                    contamination=cfg.isolation_forest_contamination,
                    random_state=cfg.random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    iforest_pipe.fit(X_train)
    # decision_function > 0 means inlier; negate so higher score = stronger anomaly
    iforest_raw = -iforest_pipe.decision_function(X_test)
    iforest_flag = iforest_pipe.predict(X_test) == -1

    # Also extract max rolling z-score from feature columns for sensor-level spikes
    roll_z_cols = [c for c in splits.feature_names if "_roll_z_" in c]
    if roll_z_cols:
        sensor_roll_z = np.max(
            np.abs(splits.X_test[roll_z_cols].to_numpy(dtype=np.float64, copy=False)),
            axis=1,
        )
    else:
        sensor_roll_z = np.zeros(len(X_test), dtype=np.float64)

    timeline = splits.meta_test.loc[:, ["timestamp", "engine_id"]].copy()
    timeline["residual_score"] = residual_score.astype(np.float32)
    timeline["signed_residual_z"] = signed_mean_resid.astype(np.float32)
    timeline["sensor_rolling_z"] = sensor_roll_z.astype(np.float32)
    timeline["iforest_score"] = iforest_raw.astype(np.float32)

    # Per-target actuals, predictions, and residuals for diagnostics/plotting
    for idx, tgt_name in enumerate(splits.target_names):
        timeline[f"actual_{tgt_name}"] = y_test[:, idx].astype(np.float32)
        timeline[f"pred_{tgt_name}"] = best_model.test_predictions[:, idx].astype(np.float32)
        timeline[f"resid_{tgt_name}"] = test_residuals[:, idx].astype(np.float32)

    # Compute causal rolling drift indicators per engine
    drift_flags = np.zeros(len(timeline), dtype=bool)
    rolling_resid_level = np.zeros(len(timeline), dtype=np.float32)

    for _, grp_idx in timeline.groupby("engine_id", sort=False).groups.items():
        pos = np.asarray(list(grp_idx), dtype=int)
        s_resid = pd.Series(residual_score[pos])
        s_sensor_z = pd.Series(sensor_roll_z[pos])

        # Rolling mean of residual z-score captures sustained degradation/drift
        roll_resid_mean = (
            s_resid.rolling(window=cfg.drift_persistence_window, min_periods=1)
            .mean()
            .to_numpy(dtype=np.float32)
        )
        rolling_resid_level[pos] = roll_resid_mean

        # Drift flag when elevated error or rolling z persists across window
        elevated = (s_resid > cfg.rolling_z_threshold) | (
            s_sensor_z > cfg.rolling_z_threshold * 1.25
        )
        exceed_count = (
            elevated.astype(np.int32)
            .rolling(window=cfg.drift_persistence_window, min_periods=1)
            .sum()
            .to_numpy()
        )
        drift_flags[pos] = (exceed_count >= cfg.drift_min_exceedances) | (
            roll_resid_mean >= cfg.rolling_z_threshold * 0.85
        )

    timeline["rolling_residual_score"] = rolling_resid_level
    timeline["residual_anomaly_flag"] = residual_score > cfg.residual_z_threshold
    timeline["iforest_anomaly_flag"] = iforest_flag
    timeline["anomaly_flag"] = (
        timeline["residual_anomaly_flag"] | timeline["iforest_anomaly_flag"]
    )
    timeline["drift_flag"] = drift_flags

    # Unified normalized anomaly score (0..inf, >= 1.0 roughly indicates anomaly)
    resid_norm = residual_score / max(cfg.residual_z_threshold, 1e-3)
    iforest_norm = np.maximum(iforest_raw, 0.0) * 4.0 + (iforest_flag.astype(np.float64))
    timeline["combined_anomaly_score"] = (
        0.6 * resid_norm + 0.4 * iforest_norm
    ).astype(np.float32)

    first_drift_by_engine: Dict[str, Optional[str]] = {}
    for eng_id, grp in timeline.groupby("engine_id", sort=True):
        drifted = grp.loc[grp["drift_flag"], "timestamp"]
        first_drift_by_engine[str(eng_id)] = (
            str(drifted.iloc[0]) if not drifted.empty else None
        )

    summary: Dict[str, Any] = {
        "best_model": best_model.model_name,
        "n_test_samples": int(len(timeline)),
        "n_anomalies": int(timeline["anomaly_flag"].sum()),
        "anomaly_rate_pct": float(timeline["anomaly_flag"].mean() * 100.0),
        "n_residual_anomalies": int(timeline["residual_anomaly_flag"].sum()),
        "n_iforest_anomalies": int(timeline["iforest_anomaly_flag"].sum()),
        "n_drift_steps": int(timeline["drift_flag"].sum()),
        "drift_rate_pct": float(timeline["drift_flag"].mean() * 100.0),
        "max_residual_score": float(timeline["residual_score"].max()),
        "mean_residual_score": float(timeline["residual_score"].mean()),
        "first_drift_timestamp_by_engine": first_drift_by_engine,
    }

    return AnomalyDetectionResult(timeline_df=timeline, summary=summary)
