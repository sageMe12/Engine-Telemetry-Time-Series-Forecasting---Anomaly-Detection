"""Telemetry data ingestion (CSV/Parquet) and deterministic synthetic telemetry generator."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from src.config import REQUIRED_COLUMNS, SENSOR_COLUMNS, TelemetryConfig


def _validate_and_cast_telemetry(
    df: pd.DataFrame,
    dtype: str = "float32",
) -> pd.DataFrame:
    """Validate required columns, parse timestamps, and optimize memory dtypes."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Telemetry dataset missing required columns: {missing}. "
            f"Expected columns: {list(REQUIRED_COLUMNS)}"
        )

    out = df.loc[:, list(REQUIRED_COLUMNS)].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=False)
    if out["timestamp"].isna().any():
        bad_count = int(out["timestamp"].isna().sum())
        raise ValueError(f"Found {bad_count} unparseable timestamp entries.")

    out["engine_id"] = out["engine_id"].astype("string")
    for col in SENSOR_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(dtype)

    out.sort_values(["engine_id", "timestamp"], inplace=True, kind="mergesort")
    out.reset_index(drop=True, inplace=True)
    return out


def load_telemetry(
    data_path: Union[str, Path],
    config: Optional[TelemetryConfig] = None,
) -> pd.DataFrame:
    """Load engine telemetry logs from a CSV or Parquet file.

    Parameters
    ----------
    data_path:
        Path to a ``.csv`` or ``.parquet``/``.pq`` file containing telemetry logs.
    config:
        Optional configuration object controlling target numeric dtype.

    Returns
    -------
    pd.DataFrame
        Validated, time-sorted telemetry DataFrame with optimized dtypes.
    """
    cfg = config or TelemetryConfig()
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Telemetry file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        raw_df = pd.read_csv(path)
    elif suffix in {".parquet", ".pq"}:
        try:
            raw_df = pd.read_parquet(path)
        except ImportError as exc:
            raise ImportError(
                "Reading Parquet files requires 'pyarrow' or 'fastparquet'. "
                "Install pyarrow or provide a CSV file."
            ) from exc
    else:
        raise ValueError(
            f"Unsupported telemetry file format '{suffix}'. Use .csv or .parquet."
        )

    return _validate_and_cast_telemetry(raw_df, dtype=cfg.dtype)


def _exponential_smooth_1d(signal: np.ndarray, alpha: float) -> np.ndarray:
    """Apply simple first-order thermal/mechanical lag filter in O(n)."""
    out = np.empty_like(signal, dtype=np.float64)
    out[0] = signal[0]
    one_minus_alpha = 1.0 - alpha
    for idx in range(1, signal.shape[0]):
        out[idx] = alpha * signal[idx] + one_minus_alpha * out[idx - 1]
    return out


def generate_synthetic_telemetry(
    n_steps_per_engine: int = 2400,
    n_engines: int = 2,
    seed: int = 42,
    start_time: str = "2026-01-01T00:00:00",
    freq_seconds: int = 1,
    inject_missing: bool = True,
    inject_glitches: bool = True,
    dtype: str = "float32",
) -> pd.DataFrame:
    """Generate deterministic multi-engine telemetry with normal operation, drift, and spikes.

    Simulates physically coupled engine signals over time:
    - Normal cyclic load & speed operation (0% to ~62% of timeline)
    - Gradual operational drift / degradation (~62% to 100%): rising exhaust/coolant
      temperatures and NOx emissions with declining oil/boost pressure efficiency
    - Sudden transient anomaly spikes at deterministic indices
    - Optional missing timestamps and out-of-range sensor glitches to exercise cleaning

    Parameters
    ----------
    n_steps_per_engine:
        Number of 1-Hz (or ``freq_seconds``) samples per engine prior to optional missingness.
    n_engines:
        Number of distinct engines (``ENG_001``, ``ENG_002``, ...).
    seed:
        Random seed for deterministic reproducibility.
    start_time:
        ISO timestamp for the first sample.
    freq_seconds:
        Sampling interval in seconds.
    inject_missing:
        If True, randomly drops a small fraction (~0.5%) of timestamps and injects NaNs.
    inject_glitches:
        If True, injects a few extreme out-of-range sensor glitches for clamping tests.
    dtype:
        Floating-point dtype for sensor columns (default ``"float32"``).

    Returns
    -------
    pd.DataFrame
        Telemetry DataFrame with exact columns ``REQUIRED_COLUMNS``.
    """
    if n_steps_per_engine < 120:
        raise ValueError("n_steps_per_engine must be at least 120.")
    if n_engines < 1:
        raise ValueError("n_engines must be >= 1.")

    rng = np.random.default_rng(seed)
    base_ts = pd.Timestamp(start_time)
    frames: list[pd.DataFrame] = []

    for eng_idx in range(n_engines):
        engine_id = f"ENG_{eng_idx + 1:03d}"
        t = np.arange(n_steps_per_engine, dtype=np.float64)
        phase_shift = eng_idx * 0.85

        # Operating RPM cycle: idle + multi-harmonic load ramps + smooth regime shifts
        regime = 1600.0 + 750.0 * np.sin(2.0 * np.pi * t / 420.0 + phase_shift)
        transient = 450.0 * np.sin(2.0 * np.pi * t / 95.0 + 0.3 * phase_shift)
        micro_load = 180.0 * np.cos(2.0 * np.pi * t / 31.0)
        rpm_clean = np.clip(regime + transient + micro_load, 750.0, 5200.0)
        rpm = rpm_clean + rng.normal(0.0, 22.0, size=n_steps_per_engine)

        # Gradual operational drift starting around 88% of the run (in test window)
        # so train/val remain healthy baselines and drift onset is clearly visible
        drift_start = int(0.88 * n_steps_per_engine)
        drift_progress = np.zeros(n_steps_per_engine, dtype=np.float64)
        drift_len = max(n_steps_per_engine - drift_start, 1)
        drift_progress[drift_start:] = (
            np.arange(n_steps_per_engine - drift_start, dtype=np.float64) / drift_len
        )
        drift_severity = 1.0 if eng_idx == 0 else 0.85
        drift_curve = drift_severity * (drift_progress ** 1.25)

        # Coupled physical sensor equations with thermal/mechanical lag
        load_norm = np.maximum(rpm_clean - 750.0, 0.0) / 4450.0

        boost_target = 102.0 + 135.0 * (load_norm ** 1.15) - 18.0 * drift_curve
        boost_pressure = _exponential_smooth_1d(boost_target, alpha=0.35) + rng.normal(
            0.0, 1.4, size=n_steps_per_engine
        )

        coolant_target = 82.0 + 16.0 * load_norm + 19.0 * drift_curve
        coolant_temp = _exponential_smooth_1d(coolant_target, alpha=0.04) + rng.normal(
            0.0, 0.35, size=n_steps_per_engine
        )

        exhaust_target = (
            265.0
            + 410.0 * (load_norm ** 1.05)
            + 0.45 * (boost_pressure - 102.0)
            + 125.0 * drift_curve
        )
        exhaust_temp = _exponential_smooth_1d(exhaust_target, alpha=0.18) + rng.normal(
            0.0, 3.5, size=n_steps_per_engine
        )

        oil_target = (
            210.0
            + 260.0 * (load_norm ** 0.8)
            - 1.1 * np.maximum(coolant_temp - 85.0, 0.0)
            - 55.0 * drift_curve
        )
        oil_pressure = _exponential_smooth_1d(oil_target, alpha=0.25) + rng.normal(
            0.0, 2.8, size=n_steps_per_engine
        )

        co2_target = (
            185.0
            + 620.0 * load_norm
            + 1.3 * np.maximum(boost_pressure - 102.0, 0.0)
            + 95.0 * drift_curve
        )
        co2_emission = _exponential_smooth_1d(co2_target, alpha=0.22) + rng.normal(
            0.0, 4.5, size=n_steps_per_engine
        )

        nox_target = (
            90.0
            + 0.00065 * np.maximum(exhaust_temp - 240.0, 0.0) ** 2
            + 180.0 * load_norm
            + 290.0 * drift_curve
        )
        nox_emission = _exponential_smooth_1d(nox_target, alpha=0.20) + rng.normal(
            0.0, 5.2, size=n_steps_per_engine
        )

        # Sudden deterministic anomaly spikes (brief early/val spikes + test spikes)
        spike_fractions = (0.35, 0.78, 0.91, 0.96)
        for idx_num, frac in enumerate(spike_fractions):
            center = min(int(frac * n_steps_per_engine), n_steps_per_engine - 6)
            width = 4
            sl = slice(center, center + width)
            if idx_num % 2 == 0:
                exhaust_temp[sl] += np.array([65.0, 145.0, 130.0, 55.0])
                nox_emission[sl] += np.array([180.0, 410.0, 360.0, 140.0])
                co2_emission[sl] += np.array([90.0, 210.0, 185.0, 75.0])
            else:
                coolant_temp[sl] += np.array([8.0, 18.0, 16.0, 7.0])
                oil_pressure[sl] -= np.array([50.0, 115.0, 95.0, 40.0])
                exhaust_temp[sl] += np.array([50.0, 110.0, 95.0, 40.0])

        # Optional out-of-range physical glitches to exercise clamping
        if inject_glitches and n_steps_per_engine >= 500:
            glitch_a = int(0.18 * n_steps_per_engine)
            glitch_b = int(0.52 * n_steps_per_engine)
            exhaust_temp[glitch_a] = 1650.0  # above max bound (1100)
            oil_pressure[glitch_b] = -45.0   # below min bound (0)

        timestamps = pd.date_range(
            start=base_ts,
            periods=n_steps_per_engine,
            freq=f"{freq_seconds}s",
        )

        eng_df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "engine_id": engine_id,
                "rpm": rpm,
                "coolant_temp": coolant_temp,
                "exhaust_temp": exhaust_temp,
                "oil_pressure": oil_pressure,
                "boost_pressure": boost_pressure,
                "co2_emission": co2_emission,
                "nox_emission": nox_emission,
            }
        )

        if inject_missing and n_steps_per_engine >= 400:
            # Drop ~0.4% interior timestamps (keep endpoints) and inject a few NaNs
            candidate_idx = np.arange(10, n_steps_per_engine - 10)
            drop_count = max(1, int(0.004 * n_steps_per_engine))
            drop_idx = rng.choice(candidate_idx, size=drop_count, replace=False)
            eng_df = eng_df.drop(index=drop_idx).reset_index(drop=True)

            nan_idx = rng.choice(
                np.arange(5, len(eng_df) - 5), size=min(4, len(eng_df) // 100), replace=False
            )
            eng_df.loc[nan_idx[:2], "coolant_temp"] = np.nan
            eng_df.loc[nan_idx[2:], "nox_emission"] = np.nan

        frames.append(eng_df)

    combined = pd.concat(frames, ignore_index=True)
    return _validate_and_cast_telemetry(combined, dtype=dtype)


def save_telemetry_csv(df: pd.DataFrame, path: Union[str, Path]) -> Path:
    """Persist telemetry DataFrame to CSV with ISO timestamps."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return out_path
