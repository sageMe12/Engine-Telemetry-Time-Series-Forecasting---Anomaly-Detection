"""Memory-optimized time-series preprocessing and rolling-window feature engineering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import SENSOR_COLUMNS, TelemetryConfig


@dataclass
class SupervisedSplits:
    """Time-ordered train/validation/test splits without temporal leakage."""

    X_train: pd.DataFrame
    y_train: pd.DataFrame
    meta_train: pd.DataFrame
    X_val: pd.DataFrame
    y_val: pd.DataFrame
    meta_val: pd.DataFrame
    X_test: pd.DataFrame
    y_test: pd.DataFrame
    meta_test: pd.DataFrame
    feature_names: List[str]
    target_names: List[str]


def preprocess_telemetry(
    df: pd.DataFrame,
    config: Optional[TelemetryConfig] = None,
) -> pd.DataFrame:
    """Clean, clamp, resample, and causally impute multi-engine telemetry.

    Operations per engine (in strict chronological order):
    1. Deduplicate identical timestamps by mean aggregation.
    2. Clamp raw sensors to configured physical bounds (vectorized ``np.clip``).
    3. Resample onto a regular grid (``config.resample_freq``).
    4. Causally forward-fill missing gaps up to ``config.max_missing_gap_steps``
       (avoiding backward/future leakage across split boundaries), and drop any
       leading rows that still contain NaNs.
    5. Re-apply physical bounds and cast numeric columns to ``float32``.
    """
    cfg = config or TelemetryConfig()
    np_dtype = np.dtype(cfg.dtype)

    if df.empty:
        raise ValueError("Input telemetry DataFrame is empty.")

    processed_engines: List[pd.DataFrame] = []

    for engine_id, group in df.groupby("engine_id", sort=True):
        eng = group.sort_values("timestamp", kind="mergesort").copy()

        # Deduplicate timestamps if present
        if eng["timestamp"].duplicated().any():
            eng = (
                eng.groupby("timestamp", as_index=False)[list(SENSOR_COLUMNS)]
                .mean()
                .assign(engine_id=str(engine_id))
            )

        # Clamp physical bounds prior to resampling so glitches don't propagate
        for col in SENSOR_COLUMNS:
            lo, hi = cfg.physical_bounds[col]
            eng[col] = np.clip(eng[col].to_numpy(dtype=np.float64), lo, hi)

        # Resample onto a regular time grid per engine
        eng = eng.set_index("timestamp")
        full_index = pd.date_range(
            start=eng.index.min(),
            end=eng.index.max(),
            freq=cfg.resample_freq,
            name="timestamp",
        )
        eng_resampled = eng.loc[:, list(SENSOR_COLUMNS)].reindex(full_index)

        # Causal imputation (forward-fill only -> zero future leakage)
        eng_resampled = eng_resampled.ffill(limit=cfg.max_missing_gap_steps)

        # Drop any leading/unfilled rows if gaps exceeded max_missing_gap_steps
        eng_resampled = eng_resampled.dropna(subset=list(SENSOR_COLUMNS))

        # Final physical clamp and float32 cast
        for col in SENSOR_COLUMNS:
            lo, hi = cfg.physical_bounds[col]
            vals = np.clip(eng_resampled[col].to_numpy(dtype=np.float64), lo, hi)
            eng_resampled[col] = vals.astype(np_dtype)

        eng_resampled.insert(0, "engine_id", str(engine_id))
        eng_resampled = eng_resampled.reset_index()
        eng_resampled["engine_id"] = eng_resampled["engine_id"].astype("string")
        processed_engines.append(eng_resampled)

    result = pd.concat(processed_engines, ignore_index=True)
    result.sort_values(["engine_id", "timestamp"], inplace=True, kind="mergesort")
    result.reset_index(drop=True, inplace=True)
    return result


def _compute_engine_features(
    eng_df: pd.DataFrame,
    config: TelemetryConfig,
) -> pd.DataFrame:
    """Compute vectorized, causal rolling-window features for a single engine."""
    np_dtype = np.dtype(config.dtype)
    eps = np.float32(1e-5)
    feat_arrays: Dict[str, np.ndarray] = {}

    for col in SENSOR_COLUMNS:
        series = eng_df[col].astype(np_dtype)
        raw_arr = series.to_numpy(dtype=np_dtype, copy=False)
        feat_arrays[col] = raw_arr

        # Rolling window statistics + rolling z-score (strictly trailing/causal)
        for win in config.rolling_windows:
            roller = series.rolling(window=win, min_periods=1)
            r_mean = roller.mean().to_numpy(dtype=np_dtype)
            r_std = roller.std(ddof=0).fillna(0.0).to_numpy(dtype=np_dtype)
            r_min = roller.min().to_numpy(dtype=np_dtype)
            r_max = roller.max().to_numpy(dtype=np_dtype)
            r_z = ((raw_arr - r_mean) / np.maximum(r_std, eps)).astype(np_dtype)

            feat_arrays[f"{col}_roll_mean_{win}"] = r_mean
            feat_arrays[f"{col}_roll_std_{win}"] = r_std
            feat_arrays[f"{col}_roll_min_{win}"] = r_min
            feat_arrays[f"{col}_roll_max_{win}"] = r_max
            feat_arrays[f"{col}_roll_z_{win}"] = r_z

        # Exponential moving averages (causal)
        for span in config.ema_spans:
            ema_arr = series.ewm(span=span, adjust=False).mean().to_numpy(dtype=np_dtype)
            feat_arrays[f"{col}_ema_{span}"] = ema_arr

        # Lag features (strictly past values: t - lag)
        for lag in config.lag_steps:
            lag_arr = series.shift(lag).to_numpy(dtype=np_dtype)
            feat_arrays[f"{col}_lag_{lag}"] = lag_arr

        # Rate-of-change / delta features: (x[t] - x[t - step]) / step
        for step in config.delta_steps:
            delta_arr = (series.diff(step) / np.float32(step)).to_numpy(dtype=np_dtype)
            feat_arrays[f"{col}_delta_{step}"] = delta_arr

    return pd.DataFrame(feat_arrays, index=eng_df.index)


def extract_features(
    preprocessed_df: pd.DataFrame,
    config: Optional[TelemetryConfig] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Extract memory-optimized float32 rolling, EMA, lag, delta, and z-score features.

    All computations are isolated per ``engine_id`` and strictly causal (no lookahead).
    """
    cfg = config or TelemetryConfig()
    engine_feature_frames: List[pd.DataFrame] = []

    for _, group in preprocessed_df.groupby("engine_id", sort=False):
        eng_sorted = group.sort_values("timestamp", kind="mergesort")
        feats = _compute_engine_features(eng_sorted, cfg)
        engine_feature_frames.append(feats)

    feature_df = pd.concat(engine_feature_frames, axis=0).reindex(preprocessed_df.index)
    feature_names = list(feature_df.columns)
    return feature_df, feature_names


def build_supervised_dataset(
    preprocessed_df: pd.DataFrame,
    config: Optional[TelemetryConfig] = None,
    horizon: Optional[int] = None,
) -> SupervisedSplits:
    """Create aligned features/targets at horizon ``t + k`` and leak-free time splits.

    Each engine is split chronologically into ``train -> val -> test`` with an
    embargo gap of ``horizon`` rows between adjacent splits so that no training
    target ``y(t + k)`` overlaps with validation/test feature timestamps, and no
    validation target overlaps with test feature timestamps.
    """
    cfg = config or TelemetryConfig()
    k = cfg.forecast_horizon if horizon is None else horizon
    if k < 1:
        raise ValueError("Forecast horizon k must be >= 1.")

    np_dtype = np.dtype(cfg.dtype)
    feature_df, feature_names = extract_features(preprocessed_df, cfg)

    target_names = [f"{col}_t_plus_{k}" for col in cfg.target_columns]

    X_train_parts, y_train_parts, meta_train_parts = [], [], []
    X_val_parts, y_val_parts, meta_val_parts = [], [], []
    X_test_parts, y_test_parts, meta_test_parts = [], [], []

    for engine_id, group in preprocessed_df.groupby("engine_id", sort=True):
        idx = group.sort_values("timestamp", kind="mergesort").index
        eng_feats = feature_df.loc[idx].copy()
        eng_meta = preprocessed_df.loc[idx, ["timestamp", "engine_id"]].copy()

        # Future targets at t + k within the same engine
        eng_targets = pd.DataFrame(index=idx)
        for col, tgt_col in zip(cfg.target_columns, target_names):
            eng_targets[tgt_col] = (
                preprocessed_df.loc[idx, col].shift(-k).astype(np_dtype)
            )
            # Also carry current target value in meta for baseline/residual diagnostics
            eng_meta[f"current_{col}"] = preprocessed_df.loc[idx, col].astype(np_dtype)

        # Valid rows have complete causal lags/deltas and complete future targets
        valid_mask = (~eng_feats.isna().any(axis=1)) & (~eng_targets.isna().any(axis=1))
        eng_feats = eng_feats.loc[valid_mask].reset_index(drop=True)
        eng_targets = eng_targets.loc[valid_mask].reset_index(drop=True)
        eng_meta = eng_meta.loc[valid_mask].reset_index(drop=True)

        n_valid = len(eng_feats)
        min_required = 2 * k + 30
        if n_valid < min_required:
            raise ValueError(
                f"Engine '{engine_id}' has only {n_valid} valid supervised rows; "
                f"need at least {min_required} for horizon={k}."
            )

        # Chronological split indices with embargo gap of k rows between splits
        train_end = int(n_valid * cfg.train_ratio)
        val_start = train_end + k
        val_len = int(n_valid * cfg.val_ratio)
        val_end = val_start + val_len
        test_start = val_end + k

        if test_start >= n_valid:
            # Adjust slightly if horizon is large relative to series length
            available = n_valid - 2 * k
            train_end = max(10, int(available * cfg.train_ratio))
            val_start = train_end + k
            val_end = val_start + max(5, int(available * cfg.val_ratio))
            test_start = val_end + k

        X_train_parts.append(eng_feats.iloc[:train_end])
        y_train_parts.append(eng_targets.iloc[:train_end])
        meta_train_parts.append(eng_meta.iloc[:train_end])

        X_val_parts.append(eng_feats.iloc[val_start:val_end])
        y_val_parts.append(eng_targets.iloc[val_start:val_end])
        meta_val_parts.append(eng_meta.iloc[val_start:val_end])

        X_test_parts.append(eng_feats.iloc[test_start:])
        y_test_parts.append(eng_targets.iloc[test_start:])
        meta_test_parts.append(eng_meta.iloc[test_start:])

    return SupervisedSplits(
        X_train=pd.concat(X_train_parts, ignore_index=True),
        y_train=pd.concat(y_train_parts, ignore_index=True),
        meta_train=pd.concat(meta_train_parts, ignore_index=True),
        X_val=pd.concat(X_val_parts, ignore_index=True),
        y_val=pd.concat(y_val_parts, ignore_index=True),
        meta_val=pd.concat(meta_val_parts, ignore_index=True),
        X_test=pd.concat(X_test_parts, ignore_index=True),
        y_test=pd.concat(y_test_parts, ignore_index=True),
        meta_test=pd.concat(meta_test_parts, ignore_index=True),
        feature_names=feature_names,
        target_names=target_names,
    )
