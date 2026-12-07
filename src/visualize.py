"""Diagnostic visualization and reporting utilities for telemetry forecasting & anomalies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import TelemetryConfig
from src.models import AnomalyDetectionResult, ModelBenchmarkResult


def _style_axis(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_forecast_vs_actual(
    anomaly_result: AnomalyDetectionResult,
    target_names: List[str],
    model_name: str,
    output_path: Path,
) -> Path:
    """Plot forecast vs. actual trajectories for each target on the first test engine."""
    df = anomaly_result.timeline_df
    first_engine = str(df["engine_id"].iloc[0])
    eng_df = df.loc[df["engine_id"] == first_engine].copy()
    timestamps = pd.to_datetime(eng_df["timestamp"])

    n_targets = len(target_names)
    n_cols = 2
    n_rows = int(np.ceil(n_targets / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4.2 * n_rows), sharex=True)
    axes_flat = np.atleast_1d(axes).ravel()

    anom_mask = eng_df["anomaly_flag"].to_numpy(dtype=bool)

    for idx, tgt in enumerate(target_names):
        ax = axes_flat[idx]
        actual = eng_df[f"actual_{tgt}"].to_numpy()
        pred = eng_df[f"pred_{tgt}"].to_numpy()

        ax.plot(timestamps, actual, label="Actual", color="#1f77b4", linewidth=1.4)
        ax.plot(
            timestamps,
            pred,
            label=f"Forecast ({model_name})",
            color="#ff7f0e",
            linewidth=1.3,
            linestyle="--",
        )
        if anom_mask.any():
            ax.scatter(
                timestamps.iloc[anom_mask],
                actual[anom_mask],
                color="#d62728",
                s=22,
                zorder=5,
                label="Flagged Anomaly",
            )

        ax.set_title(tgt.replace("_", " "), fontsize=11, fontweight="bold")
        ax.set_ylabel("Value", fontsize=9)
        _style_axis(ax)
        ax.legend(loc="upper left", fontsize=8, frameon=True)

    for extra_ax in axes_flat[n_targets:]:
        extra_ax.set_visible(False)

    for ax in axes_flat[max(0, n_targets - n_cols) : n_targets]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.set_xlabel("Timestamp", fontsize=9)

    fig.suptitle(
        f"Forecast vs. Actual Telemetry ({first_engine} — Test Horizon)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_residual_and_drift_timeline(
    anomaly_result: AnomalyDetectionResult,
    config: TelemetryConfig,
    output_path: Path,
) -> Path:
    """Plot forecast residual z-scores, rolling drift flags, and Isolation Forest scores."""
    df = anomaly_result.timeline_df
    first_engine = str(df["engine_id"].iloc[0])
    eng_df = df.loc[df["engine_id"] == first_engine].copy()
    timestamps = pd.to_datetime(eng_df["timestamp"])

    fig, axes = plt.subplots(3, 1, figsize=(14, 9.5), sharex=True)

    # Panel 1: Forecast residual score
    ax0 = axes[0]
    resid_score = eng_df["residual_score"].to_numpy()
    anom_mask = eng_df["residual_anomaly_flag"].to_numpy(dtype=bool)
    ax0.plot(timestamps, resid_score, color="#1f77b4", linewidth=1.2, label="Residual Z-Score")
    ax0.axhline(
        config.residual_z_threshold,
        color="#d62728",
        linestyle="--",
        linewidth=1.1,
        label=f"Anomaly Threshold ({config.residual_z_threshold:.1f})",
    )
    if anom_mask.any():
        ax0.scatter(
            timestamps.iloc[anom_mask],
            resid_score[anom_mask],
            color="#d62728",
            s=22,
            zorder=5,
            label="Residual Anomaly",
        )
    ax0.set_title("Normalized Forecast Residual Score", fontsize=11, fontweight="bold")
    ax0.set_ylabel("Max |Residual| / Scale")
    _style_axis(ax0)
    ax0.legend(loc="upper left", fontsize=8)

    # Panel 2: Rolling residual drift & persistence flag
    ax1 = axes[1]
    roll_resid = eng_df["rolling_residual_score"].to_numpy()
    drift_mask = eng_df["drift_flag"].to_numpy(dtype=bool)
    ax1.plot(
        timestamps,
        roll_resid,
        color="#9467bd",
        linewidth=1.4,
        label=f"Rolling Residual Mean (w={config.drift_persistence_window})",
    )
    ax1.axhline(
        config.rolling_z_threshold * 0.85,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.1,
        label="Drift Threshold",
    )
    if drift_mask.any():
        ax1.fill_between(
            timestamps,
            0,
            np.maximum(roll_resid.max() * 1.05, 1.0),
            where=drift_mask,
            color="#ff9896",
            alpha=0.28,
            label="Operational Drift Regime",
        )
    ax1.set_title("Early Operational Drift Timeline", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Rolling Score")
    _style_axis(ax1)
    ax1.legend(loc="upper left", fontsize=8)

    # Panel 3: Isolation Forest score
    ax2 = axes[2]
    if_score = eng_df["iforest_score"].to_numpy()
    if_mask = eng_df["iforest_anomaly_flag"].to_numpy(dtype=bool)
    ax2.plot(timestamps, if_score, color="#2ca02c", linewidth=1.2, label="Isolation Forest Score")
    ax2.axhline(0.0, color="#7f7f7f", linestyle=":", linewidth=1.0, label="Decision Boundary (0.0)")
    if if_mask.any():
        ax2.scatter(
            timestamps.iloc[if_mask],
            if_score[if_mask],
            color="#d62728",
            s=20,
            zorder=5,
            label="IForest Outlier",
        )
    ax2.set_title("Multivariate Isolation Forest Anomaly Score", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Anomaly Score")
    ax2.set_xlabel("Timestamp")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    _style_axis(ax2)
    ax2.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        f"Residual & Drift Diagnostic Timeline ({first_engine})",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_benchmark_comparison(
    benchmark_results: List[ModelBenchmarkResult],
    output_path: Path,
) -> Path:
    """Plot accuracy (RMSE/MAE), training time, peak memory, and inference latency."""
    summary_df = pd.DataFrame([r.to_summary_dict() for r in benchmark_results])
    models = summary_df["model"].tolist()
    x = np.arange(len(models))
    palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"][: len(models)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))

    # Test RMSE & MAE
    ax0 = axes[0, 0]
    width = 0.36
    ax0.bar(x - width / 2, summary_df["test_rmse"], width, label="Test RMSE", color="#1f77b4")
    ax0.bar(x + width / 2, summary_df["test_mae"], width, label="Test MAE", color="#aec7e8")
    ax0.set_xticks(x)
    ax0.set_xticklabels(models, rotation=15)
    ax0.set_title("Forecast Error (Lower is Better)", fontweight="bold")
    ax0.set_ylabel("Error (Target Units)")
    ax0.legend(fontsize=8)
    _style_axis(ax0)

    # Training Time
    ax1 = axes[0, 1]
    bars1 = ax1.bar(x, summary_df["train_time_s"], color=palette)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15)
    ax1.set_title("Training Time (s)", fontweight="bold")
    ax1.set_ylabel("Seconds")
    ax1.bar_label(bars1, fmt="%.2f", fontsize=8, padding=2)
    _style_axis(ax1)

    # Peak Memory
    ax2 = axes[1, 0]
    ax2.bar(
        x - width / 2,
        summary_df["train_peak_memory_mb"],
        width,
        label="Train Peak (MB)",
        color="#ff7f0e",
    )
    ax2.bar(
        x + width / 2,
        summary_df["inference_peak_memory_mb"],
        width,
        label="Inference Peak (MB)",
        color="#ffbb78",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=15)
    ax2.set_title("Peak Memory Usage (tracemalloc)", fontweight="bold")
    ax2.set_ylabel("Megabytes (MB)")
    ax2.legend(fontsize=8)
    _style_axis(ax2)

    # Per-Sample Inference Latency
    ax3 = axes[1, 1]
    bars3 = ax3.bar(x, summary_df["batch_latency_ms_per_sample"], color=palette)
    ax3.set_xticks(x)
    ax3.set_xticklabels(models, rotation=15)
    ax3.set_title("Per-Sample Inference Latency (Batch)", fontweight="bold")
    ax3.set_ylabel("Milliseconds / sample")
    ax3.bar_label(bars3, fmt="%.4f", fontsize=8, padding=2)
    _style_axis(ax3)

    fig.suptitle(
        "Model Benchmark: Accuracy, Latency & Memory Comparison",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_outputs(
    benchmark_results: List[ModelBenchmarkResult],
    best_model: ModelBenchmarkResult,
    anomaly_result: AnomalyDetectionResult,
    target_names: List[str],
    config: TelemetryConfig,
) -> Dict[str, Path]:
    """Save CSV/JSON benchmark and anomaly reports plus diagnostic plots to outputs/."""
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Benchmark CSV & JSON
    bench_csv = out_dir / "benchmark_metrics.csv"
    bench_df = pd.DataFrame([r.to_summary_dict() for r in benchmark_results])
    bench_df.to_csv(bench_csv, index=False)

    bench_json = out_dir / "benchmark_report.json"
    report_payload: Dict[str, Any] = {
        "best_model": best_model.model_name,
        "forecast_horizon": config.forecast_horizon,
        "models": [
            {
                **r.to_summary_dict(),
                "per_target_test_metrics": r.per_target_test_metrics,
            }
            for r in benchmark_results
        ],
    }
    bench_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    # 2. Anomaly timeline CSV & summary JSON
    anom_csv = out_dir / "anomaly_timeline.csv"
    anomaly_result.timeline_df.to_csv(anom_csv, index=False)

    anom_json = out_dir / "anomaly_summary.json"
    anom_json.write_text(json.dumps(anomaly_result.summary, indent=2), encoding="utf-8")

    # 3. Diagnostic plots
    forecast_plot = plot_forecast_vs_actual(
        anomaly_result=anomaly_result,
        target_names=target_names,
        model_name=best_model.model_name,
        output_path=out_dir / "forecast_vs_actual.png",
    )
    drift_plot = plot_residual_and_drift_timeline(
        anomaly_result=anomaly_result,
        config=config,
        output_path=out_dir / "residual_drift_timeline.png",
    )
    bench_plot = plot_benchmark_comparison(
        benchmark_results=benchmark_results,
        output_path=out_dir / "benchmark_comparison.png",
    )

    return {
        "benchmark_csv": bench_csv,
        "benchmark_json": bench_json,
        "anomaly_csv": anom_csv,
        "anomaly_json": anom_json,
        "forecast_plot": forecast_plot,
        "drift_plot": drift_plot,
        "benchmark_plot": bench_plot,
    }
