# Engine Telemetry Time-Series Forecasting & Anomaly Detection

A modular, memory-optimized Python pipeline (with a self-contained MATLAB parity reference script) for multi-sensor engine telemetry ingestion, causal rolling-window feature extraction, multi-horizon forecasting, benchmarking, and drift/anomaly detection.

## Architecture

1. **Ingestion & Deterministic Simulation (`src/data_generator.py`)**
   - `load_telemetry`: Loads CSV or Parquet telemetry logs matching the canonical 9-column schema (`timestamp`, `engine_id`, `rpm`, `coolant_temp`, `exhaust_temp`, `oil_pressure`, `boost_pressure`, `co2_emission`, `nox_emission`) with schema validation, chronological sorting, and `float32` optimization.
   - `generate_synthetic_telemetry`: Deterministically simulates physically coupled multi-engine signals across normal cyclic load operation, gradual operational degradation/drift, sudden anomaly spikes, and optional missing timestamps / out-of-range glitches.

2. **Leak-Free Preprocessing & Feature Engineering (`src/features.py`)**
   - `preprocess_telemetry`: Per-engine timestamp deduplication, vectorized physical bounds clamping (`np.clip`), regular-grid resampling (`1s`), and causal forward-fill imputation (preventing backward/future leakage across split boundaries).
   - `extract_features`: Vectorized `float32` causal feature generation per engine across configurable windows (`5`, `15`, `60` steps): rolling `mean`, `std`, `min`, `max`, `z-score`, exponential moving averages (`ema`), lags (`1`, `3`, `5`, `15`), and rate-of-change (`delta`).
   - `build_supervised_dataset`: Builds aligned targets at `t + k` (`exhaust_temp`, `coolant_temp`, `nox_emission`, `co2_emission`) and chronological `train / val / test` splits (`70% / 15% / 15%`) separated by a `k`-step embargo gap so no training or validation target overlaps subsequent splits.

3. **Forecasting, Benchmarking & Anomaly Detection (`src/models.py`)**
   - Trains and benchmarks `Ridge` (with `StandardScaler`), `RandomForest`, and `HistGradientBoosting` (plus `XGBoost` and `LightGBM` automatically when installed), predicting target increments `y(t + k) - y(t)` reconstructed over `y(t)`.
   - Profiles MAE, RMSE, MAPE, training wall time, peak memory (`tracemalloc`), and batch/single-sample inference latency (`ms`).
   - Detects sudden anomalies and early operational drift by combining validation-calibrated forecast residual z-scores, causal rolling residual persistence, and a multivariate `IsolationForest` fit strictly on `X_train`.

4. **Diagnostic Reporting & Visualization (`src/visualize.py`)**
   - Exports `benchmark_metrics.csv`, `benchmark_report.json`, `anomaly_timeline.csv`, `anomaly_summary.json`, and diagnostic plots (`forecast_vs_actual.png`, `residual_drift_timeline.png`, `benchmark_comparison.png`) to `outputs/`.

5. **MATLAB Parity Reference (`matlab/engine_telemetry_analysis.m`)**
   - Self-contained MATLAB function implementing matching CSV ingestion, clamping, causal resampling, rolling-window features, leak-free splits, closed-form multi-target Ridge forecasting, residual/rolling-z drift detection, and diagnostic plots.

## Repository Layout

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── run_pipeline.py
├── matlab/
│   └── engine_telemetry_analysis.m
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_generator.py
│   ├── features.py
│   ├── models.py
│   └── visualize.py
└── tests/
    └── test_pipeline.py
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## CLI Usage

Generate synthetic telemetry, run the full multi-model benchmark (`k = 5` steps ahead), detect anomalies/drift, and write reports/plots to `outputs/`:

```bash
python run_pipeline.py --generate-data --horizon 5 --benchmark
```

Run against an existing CSV or Parquet telemetry log:

```bash
python run_pipeline.py --data-path data/synthetic_engine_telemetry.csv --horizon 5 --benchmark
```

Run single-model fast mode (`HistGradientBoosting` without multi-model benchmark sweep):

```bash
python run_pipeline.py --data-path data/synthetic_engine_telemetry.csv --horizon 10
```

Available options: `--generate-data`, `--data-path`, `--horizon`, `--benchmark`, `--steps`, `--engines`, `--seed`, `--output-dir`.

## Sample Benchmark Summary (`--generate-data --horizon 5 --benchmark`)

Observed on the deterministic synthetic dataset (`4,782` preprocessed rows across `ENG_001` and `ENG_002`, `182` `float32` features, `3,332 / 714 / 694` train/val/test samples, total feature matrix footprint `3.29 MB`):

| Model | Val RMSE | Test MAE | Test RMSE | Test MAPE (%) | Train Time (s) | Train Peak Mem (MB) | Batch Latency (ms/sample) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ridge` | 7.7784 | 45.9756 | 61.7347 | 14.3812 | 0.0115 | 5.3670 | 0.0004 |
| `RandomForest` | 8.2406 | 12.1937 | 22.3686 | 3.8919 | 3.6902 | 1.8209 | 0.0221 |
| `HistGradientBoosting` | 8.3807 | 21.0781 | 31.9399 | 6.8248 | 10.0059 | 13.9248 | 0.1010 |

- **Observation**: `Ridge` edges out tree ensembles on stationary validation RMSE (`7.7784`), while `RandomForest` (`22.3686` RMSE, `3.89%` MAPE) and `HistGradientBoosting` (`31.9399` RMSE, `6.82%` MAPE) adapt substantially better once the test window enters gradual operational drift.
- **Anomaly & Drift Summary** (selected model `Ridge`): `462 / 694` test samples flagged anomalous (`66.57%`, covering both injected spikes and the post-drift tail), `475 / 694` drift steps (`68.44%`), with earliest drift detected at `2026-01-01 00:35:55` (`ENG_001`) and `2026-01-01 00:34:08` (`ENG_002`).

## Running Unit Tests

```bash
pytest -v
```

The test suite verifies deterministic generation, CSV ingestion and physical clamping, zero temporal leakage and cross-engine isolation, `float32` shape/dtype alignment, multi-model benchmarking, and anomaly/drift flagging.

## MATLAB Reference Workflow

After generating `data/synthetic_engine_telemetry.csv` via the Python CLI, run in MATLAB from the repository root:

```matlab
addpath('matlab');
engine_telemetry_analysis('data/synthetic_engine_telemetry.csv', 5);
```

This outputs `outputs/matlab_benchmark_metrics.csv`, `outputs/matlab_anomaly_timeline.csv`, and `outputs/matlab_diagnostics.png`.
