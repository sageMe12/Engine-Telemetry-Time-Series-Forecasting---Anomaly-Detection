"""End-to-end CLI entrypoint for Engine Telemetry Time-Series Forecasting & Anomaly Detection."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

import pandas as pd

from src.config import TelemetryConfig
from src.data_generator import (
    generate_synthetic_telemetry,
    load_telemetry,
    save_telemetry_csv,
)
from src.features import build_supervised_dataset, preprocess_telemetry
from src.models import (
    ModelBenchmarkResult,
    _benchmark_single_model,
    build_forecaster_registry,
    detect_anomalies_and_drift,
    train_and_benchmark_models,
)
from src.visualize import save_outputs


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Engine Telemetry Time-Series Forecasting & Anomaly Detection Pipeline"
    )
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Generate synthetic multi-engine telemetry dataset before running the pipeline.",
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/synthetic_engine_telemetry.csv"),
        help="Path to input CSV/Parquet telemetry file (or output path when --generate-data is set).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=5,
        help="Forecasting horizon k (predict values at t + k steps). Default: 5.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Train and benchmark all candidate regressors (accuracy, memory, and latency).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2400,
        help="Number of synthetic timesteps per engine when --generate-data is used. Default: 2400.",
    )
    parser.add_argument(
        "--engines",
        type=int,
        default=2,
        help="Number of synthetic engines when --generate-data is used. Default: 2.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic data generation and model training. Default: 42.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where reports and diagnostic plots are saved. Default: outputs/.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Execute ingestion, preprocessing, feature extraction, modeling, anomaly detection, and reporting."""
    args = parse_args(argv)
    config = replace(
        TelemetryConfig(),
        random_seed=args.seed,
        forecast_horizon=args.horizon,
        output_dir=args.output_dir,
        default_data_path=args.data_path,
    )

    if args.generate_data:
        raw_df = generate_synthetic_telemetry(
            n_steps_per_engine=args.steps,
            n_engines=args.engines,
            seed=config.random_seed,
            dtype=config.dtype,
        )
        saved_path = save_telemetry_csv(raw_df, args.data_path)
        print(f"[Ingestion] Generated synthetic telemetry ({len(raw_df)} rows) -> {saved_path}")
    else:
        if not args.data_path.exists():
            raise FileNotFoundError(
                f"Telemetry file '{args.data_path}' does not exist. "
                "Pass --generate-data to create synthetic telemetry or provide a valid --data-path."
            )
        raw_df = load_telemetry(args.data_path, config=config)
        print(f"[Ingestion] Loaded telemetry ({len(raw_df)} rows) from {args.data_path}")

    preprocessed_df = preprocess_telemetry(raw_df, config=config)
    splits = build_supervised_dataset(preprocessed_df, config=config, horizon=config.forecast_horizon)
    feat_mem_mb = (
        splits.X_train.memory_usage(deep=True).sum()
        + splits.X_val.memory_usage(deep=True).sum()
        + splits.X_test.memory_usage(deep=True).sum()
    ) / (1024.0 * 1024.0)
    print(
        f"[Features] Extracted {len(splits.feature_names)} float32 features | "
        f"Splits (train/val/test): {len(splits.X_train)}/{len(splits.X_val)}/{len(splits.X_test)} | "
        f"Feature matrix memory: {feat_mem_mb:.2f} MB"
    )

    if args.benchmark:
        benchmark_results, best_model = train_and_benchmark_models(splits, config=config)
    else:
        registry = build_forecaster_registry(seed=config.random_seed)
        primary_name = "HistGradientBoosting"
        single_res: ModelBenchmarkResult = _benchmark_single_model(
            primary_name, registry[primary_name], splits, config
        )
        benchmark_results = [single_res]
        best_model = single_res

    summary_df = pd.DataFrame([r.to_summary_dict() for r in benchmark_results])
    print("\n=== Model Benchmark Summary ===")
    print(summary_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n[Selected Best Model (Validation RMSE)] {best_model.model_name}")

    print("\n=== Per-Target Test Metrics (Best Model) ===")
    per_target_df = pd.DataFrame(best_model.per_target_test_metrics).T
    print(per_target_df.to_string(float_format=lambda v: f"{v:.4f}"))

    anomaly_result = detect_anomalies_and_drift(splits, best_model, config=config)
    print("\n=== Anomaly & Early Drift Summary ===")
    for key, val in anomaly_result.summary.items():
        print(f"  {key}: {val}")

    artifacts = save_outputs(
        benchmark_results=benchmark_results,
        best_model=best_model,
        anomaly_result=anomaly_result,
        target_names=splits.target_names,
        config=config,
    )
    print("\n=== Saved Artifacts ===")
    for name, path in artifacts.items():
        print(f"  {name}: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
