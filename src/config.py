"""Centralized configuration for Engine Telemetry Time-Series Forecasting & Anomaly Detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple


SENSOR_COLUMNS: Tuple[str, ...] = (
    "rpm",
    "coolant_temp",
    "exhaust_temp",
    "oil_pressure",
    "boost_pressure",
    "co2_emission",
    "nox_emission",
)

REQUIRED_COLUMNS: Tuple[str, ...] = ("timestamp", "engine_id") + SENSOR_COLUMNS

TARGET_COLUMNS: Tuple[str, ...] = (
    "exhaust_temp",
    "coolant_temp",
    "nox_emission",
    "co2_emission",
)

# Physical operating bounds used for out-of-range sensor clamping.
# Values outside these ranges are treated as sensor glitches / unphysical spikes.
PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "rpm": (0.0, 7500.0),
    "coolant_temp": (-20.0, 145.0),
    "exhaust_temp": (20.0, 1100.0),
    "oil_pressure": (0.0, 1000.0),
    "boost_pressure": (50.0, 350.0),
    "co2_emission": (0.0, 2500.0),
    "nox_emission": (0.0, 3000.0),
}


@dataclass(frozen=True)
class TelemetryConfig:
    """Configuration container for ingestion, feature engineering, modeling, and reporting."""

    random_seed: int = 42
    dtype: str = "float32"

    # Ingestion & resampling
    resample_freq: str = "1s"
    max_missing_gap_steps: int = 10

    # Rolling-window feature configuration
    rolling_windows: Tuple[int, ...] = (5, 15, 60)
    lag_steps: Tuple[int, ...] = (1, 3, 5, 15)
    ema_spans: Tuple[int, ...] = (5, 15, 60)
    delta_steps: Tuple[int, ...] = (1, 5, 15)

    # Forecasting horizon (number of steps t + k into the future)
    forecast_horizon: int = 5
    target_columns: Tuple[str, ...] = TARGET_COLUMNS

    # Strict time-ordered split fractions (train -> val -> test)
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Anomaly & early drift detection thresholds
    residual_z_threshold: float = 3.0
    rolling_z_threshold: float = 2.5
    drift_persistence_window: int = 15
    drift_min_exceedances: int = 8
    isolation_forest_contamination: float = 0.03

    # Benchmarking & output paths
    latency_warmup_runs: int = 3
    latency_benchmark_runs: int = 20
    output_dir: Path = Path("outputs")
    default_data_path: Path = Path("data/synthetic_engine_telemetry.csv")

    # Sensor physical limits
    physical_bounds: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: dict(PHYSICAL_BOUNDS)
    )

    def __post_init__(self) -> None:
        total_ratio = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total_ratio:.6f}"
            )
        if self.forecast_horizon < 1:
            raise ValueError("forecast_horizon must be >= 1")
        if any(w < 2 for w in self.rolling_windows):
            raise ValueError("All rolling_windows must be >= 2")
