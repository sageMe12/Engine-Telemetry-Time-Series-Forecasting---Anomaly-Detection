"""Unit tests for data ingestion, leak-free features, float32 memory, forecasting, and anomalies."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PHYSICAL_BOUNDS, REQUIRED_COLUMNS, SENSOR_COLUMNS, TelemetryConfig
from src.data_generator import (
    generate_synthetic_telemetry,
    load_telemetry,
    save_telemetry_csv,
)
from src.features import (
    build_supervised_dataset,
    extract_features,
    preprocess_telemetry,
)
from src.models import detect_anomalies_and_drift, train_and_benchmark_models


def test_synthetic_determinism_and_schema() -> None:
    df1 = generate_synthetic_telemetry(n_steps_per_engine=300, n_engines=2, seed=123)
    df2 = generate_synthetic_telemetry(n_steps_per_engine=300, n_engines=2, seed=123)

    assert list(df1.columns) == list(REQUIRED_COLUMNS)
    pd.testing.assert_frame_equal(df1, df2)
    for col in SENSOR_COLUMNS:
        assert df1[col].dtype == np.float32


def test_csv_roundtrip_clamping_and_resampling(tmp_path: Path) -> None:
    raw = generate_synthetic_telemetry(
        n_steps_per_engine=500,
        n_engines=1,
        seed=7,
        inject_missing=True,
        inject_glitches=True,
    )
    csv_path = save_telemetry_csv(raw, tmp_path / "telemetry.csv")
    loaded = load_telemetry(csv_path)

    assert list(loaded.columns) == list(REQUIRED_COLUMNS)
    # Raw contains out-of-range glitches prior to preprocessing
    assert raw["exhaust_temp"].max() > PHYSICAL_BOUNDS["exhaust_temp"][1]
    assert raw["oil_pressure"].min() < PHYSICAL_BOUNDS["oil_pressure"][0]

    clean = preprocess_telemetry(loaded)
    assert not clean.isna().any().any()
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        assert clean[col].min() >= lo
        assert clean[col].max() <= hi
        assert clean[col].dtype == np.float32

    # Regular 1s grid restored
    diffs = clean["timestamp"].diff().dropna().dt.total_seconds()
    assert (diffs == 1.0).all()


def test_no_temporal_leakage_and_cross_engine_isolation() -> None:
    cfg = replace(TelemetryConfig(), rolling_windows=(5, 15), ema_spans=(5, 15), forecast_horizon=5)
    raw = generate_synthetic_telemetry(
        n_steps_per_engine=400,
        n_engines=2,
        seed=42,
        inject_missing=False,
        inject_glitches=False,
    )
    clean = preprocess_telemetry(raw, config=cfg)

    # 1. Causality: altering future rows (t >= cutoff) must not alter features for t < cutoff
    cutoff_ts = clean.loc[clean["engine_id"] == "ENG_001", "timestamp"].iloc[200]
    mutated = clean.copy()
    future_mask = (mutated["engine_id"] == "ENG_001") & (mutated["timestamp"] >= cutoff_ts)
    mutated.loc[future_mask, "exhaust_temp"] = np.float32(999.0)
    mutated.loc[future_mask, "nox_emission"] = np.float32(2500.0)

    feats_orig, _ = extract_features(clean, config=cfg)
    feats_mut, _ = extract_features(mutated, config=cfg)

    past_eng1_mask = (clean["engine_id"] == "ENG_001") & (clean["timestamp"] < cutoff_ts)
    pd.testing.assert_frame_equal(
        feats_orig.loc[past_eng1_mask].reset_index(drop=True),
        feats_mut.loc[past_eng1_mask].reset_index(drop=True),
    )

    # 2. Cross-engine isolation: ENG_002 mutation must not alter ENG_001 features
    eng2_mask = mutated["engine_id"] == "ENG_002"
    mutated_eng2 = clean.copy()
    mutated_eng2.loc[eng2_mask, "rpm"] = np.float32(4500.0)
    feats_eng2_mut, _ = extract_features(mutated_eng2, config=cfg)

    eng1_mask = clean["engine_id"] == "ENG_001"
    pd.testing.assert_frame_equal(
        feats_orig.loc[eng1_mask].reset_index(drop=True),
        feats_eng2_mut.loc[eng1_mask].reset_index(drop=True),
    )

    # 3. Split embargo check: train < val < test per engine with >= horizon gap
    splits = build_supervised_dataset(clean, config=cfg, horizon=cfg.forecast_horizon)
    for eng in ("ENG_001", "ENG_002"):
        tr_ts = splits.meta_train.loc[splits.meta_train["engine_id"] == eng, "timestamp"]
        va_ts = splits.meta_val.loc[splits.meta_val["engine_id"] == eng, "timestamp"]
        te_ts = splits.meta_test.loc[splits.meta_test["engine_id"] == eng, "timestamp"]

        assert tr_ts.is_monotonic_increasing
        assert va_ts.is_monotonic_increasing
        assert te_ts.is_monotonic_increasing
        assert (va_ts.min() - tr_ts.max()).total_seconds() > cfg.forecast_horizon
        assert (te_ts.min() - va_ts.max()).total_seconds() > cfg.forecast_horizon


def test_shape_alignment_and_float32_dtypes() -> None:
    cfg = TelemetryConfig(forecast_horizon=4)
    raw = generate_synthetic_telemetry(n_steps_per_engine=450, n_engines=2, seed=99)
    clean = preprocess_telemetry(raw, config=cfg)
    splits = build_supervised_dataset(clean, config=cfg)

    assert len(splits.X_train) == len(splits.y_train) == len(splits.meta_train)
    assert len(splits.X_val) == len(splits.y_val) == len(splits.meta_val)
    assert len(splits.X_test) == len(splits.y_test) == len(splits.meta_test)

    assert splits.X_train.shape[1] == len(splits.feature_names)
    assert splits.y_train.shape[1] == len(cfg.target_columns)

    assert all(dt == np.float32 for dt in splits.X_train.dtypes)
    assert all(dt == np.float32 for dt in splits.y_train.dtypes)
    assert not splits.X_train.isna().any().any()
    assert not splits.y_train.isna().any().any()


def test_forecasting_benchmark_and_anomaly_detection() -> None:
    cfg = replace(
        TelemetryConfig(),
        forecast_horizon=5,
        rolling_windows=(5, 15, 60),
        latency_warmup_runs=1,
        latency_benchmark_runs=3,
    )
    raw = generate_synthetic_telemetry(n_steps_per_engine=1200, n_engines=2, seed=42)
    clean = preprocess_telemetry(raw, config=cfg)
    splits = build_supervised_dataset(clean, config=cfg)

    results, best_model = train_and_benchmark_models(splits, config=cfg)
    assert len(results) >= 3  # Ridge, RandomForest, HistGradientBoosting (+ optional XGB/LGBM)
    assert best_model in results

    for r in results:
        assert r.test_metrics["mae"] > 0.0
        assert r.test_metrics["rmse"] >= r.test_metrics["mae"]
        assert r.train_time_s > 0.0
        assert r.train_peak_memory_mb >= 0.0
        assert r.batch_latency_ms_per_sample > 0.0

    anomaly_result = detect_anomalies_and_drift(splits, best_model, config=cfg)
    summary = anomaly_result.summary
    assert summary["n_test_samples"] == len(splits.X_test)
    assert summary["n_anomalies"] > 0
    assert summary["n_drift_steps"] > 0
    assert "anomaly_flag" in anomaly_result.timeline_df.columns
    assert "drift_flag" in anomaly_result.timeline_df.columns
    assert "combined_anomaly_score" in anomaly_result.timeline_df.columns
