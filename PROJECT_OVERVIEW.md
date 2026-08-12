# ROGII Wellbore Geology Prediction — Project Overview

## One-line summary

This project predicts the missing **TVT (True Vertical Thickness)** section of
a horizontal well using its Gamma Ray (GR) signal, 3D trajectory, and the
known GR-vs-TVT curve of its paired vertical **typewell**.

It is a complete geosteering ML system: data loading → signal processing →
GR/typewell alignment → PyTorch ANN → geological safety checks → uncertainty →
submission file and visual reports.

## Problem in simple words

A horizontal well travels through rock layers. GR is a log that changes when
the geology changes. The typewell is a vertical reference that already tells
us which GR patterns occur at which TVT depths. For the test well, TVT is known
until the **Prediction Start (PS)** and missing after that point. The task is to
continue estimating TVT after PS without seeing the hidden target values.

## Data used

| Source | What it contains | How this project uses it |
|---|---|---|
| `train/*_horizontal_well.csv` | MD, X/Y/Z, GR, complete TVT, TVT_input | Learns and validates the model |
| `train/*_typewell.csv` | Complete GR-to-TVT reference curve | Matches geological patterns |
| `test/*_horizontal_well.csv` | MD, X/Y/Z, GR, TVT_input before PS | Makes final predictions |
| `test/*_typewell.csv` | Test well’s reference curve | Guides each test prediction |
| `sample_submission.csv` | Required `id,tvt` layout | Guarantees Kaggle-compatible output |
| train PNGs | ROGII reference visualization | Used only for visual sanity checks, never as model input |

The loader detects both single-underscore and double-underscore filenames and
never tries to parse a PNG as CSV.

## Project layout

```text
model/
├── ROGII_visual_report.ipynb       # Open this for inline graphs
├── PROJECT_OVERVIEW.md             # This document
├── requirements.txt                # Python dependencies
├── configs/advanced.yaml           # Recommended advanced configuration
├── rogii_ann/
│   ├── data.py                     # Pairing, sorting, interpolation, scaling
│   ├── features.py                 # GR, trajectory, and match features
│   ├── alignment.py                # Monotonic global GR/typewell alignment
│   ├── model.py                    # PyTorch ANN + training loop
│   ├── uncertainty.py              # Conformal prediction intervals
│   ├── quality.py                  # Input checks + physical constraints
│   ├── plots.py                    # All visual reports
│   ├── experiment.py               # Reproducibility/metric metadata
│   └── run.py                      # Single end-to-end command
├── tests/test_core.py              # Core correctness tests
└── artifacts_advanced/             # Produced after advanced training finishes
```

## End-to-end workflow

```mermaid
flowchart LR
    A[CSV wells] --> B[Pair + clean signals]
    B --> C[GR/trajectory features]
    B --> D[Typewell GR matching]
    D --> E[Monotonic dynamic alignment]
    C --> F[PyTorch ANN]
    E --> F
    F --> G[Smoothing + rate constraint]
    G --> H[Uncertainty interval]
    G --> I[Kaggle submission.csv]
    F --> J[Validation + graphs]
```

## Advanced techniques included

### 1. Signal-safe preprocessing

- Sorts horizontal data by MD and typewell data by TVT.
- Interpolates missing GR values instead of dropping depth samples.
- Uses rolling-median despiking to reduce logging noise.
- Per-well z-score GR normalization prevents tool/amplitude differences from
dominating correlation.
- Detects PS automatically from the first missing `TVT_input` row.

### 2. Rich feature engineering

The ANN receives features beyond raw GR:

- Rolling GR mean, standard deviation, min, max, and slope at 5/15/30 samples.
- First and second GR derivatives for bed-boundary changes.
- MD, normalized position in the well, and distance after PS.
- Trajectory step length, dip, and azimuth computed from X/Y/Z.
- Sliding GR-to-typewell match and its confidence.
- A **monotonic global alignment TVT** feature.
- Last known TVT anchor, with the ANN trained on the TVT change from it.

### 3. Monotonic Viterbi-style geological alignment

Independent GR matches can jump between two similar rock signatures. The
advanced alignment module uses dynamic programming over the full predicted
section. It favors high GR similarity but allows the matched typewell position
to move only smoothly forward. This is a strong geological continuity prior.

### 4. PyTorch ANN

The neural network is a feed-forward regression ANN:

```text
Features → 256 → 128 → 64 → 32 → predicted TVT change
          BatchNorm + LeakyReLU + Dropout in each hidden block
```

- Adam optimizer and weight decay
- Learning-rate reduction when validation stops improving
- Early stopping
- CUDA used automatically when available; CPU works too
- Reproducible seeds

### 5. Leakage-safe validation

Rows from a well are never split between training and validation. Validation
uses `GroupKFold` by `well_id`, then simulates the real test condition by
hiding the last 30% of each validation well. This prevents overly optimistic
row-level validation scores.

### 6. Geological post-processing and uncertainty

- Rolling median smooths short noisy fluctuations.
- A maximum TVT-change-per-foot limit is learned from the 99th percentile of
the real train-well TVT rates, then applied to predictions.
- A 90% conformal interval is calibrated on held-out well residuals. It gives a
clear confidence band around each predicted TVT value.

### 7. Reproducibility and quality checks

- Well monotonicity and missing-GR quality gates.
- Core alignment and uncertainty unit tests.
- `run_metadata.json` stores config, metrics, and feature list with each run.
- Model checkpoint stores the trained weights, scaler values, rate limit, and
uncertainty radius.

## Visual deliverables

Open `ROGII_visual_report.ipynb` in Jupyter/VS Code. All figures appear in the
notebook itself—no separate graph windows.

It includes:

- Train/test well-length distributions
- GR distributions
- Train/test horizontal sample-well grids with PS markers
- Typewell GR-vs-TVT grids
- ANN training-loss and validation-RMSE curves
- Validation true-vs-predicted TVT curves
- Per-well RMSE ranking
- Predicted-vs-true parity plot
- Test-well GR and final TVT-prediction plots

## How to run

```powershell
python -m rogii_ann.run --data-dir data --output-dir artifacts_advanced --mode full
```

For graphs only:

```powershell
python -m rogii_ann.run --data-dir data --output-dir artifacts_advanced --mode eda
```

Then open `ROGII_visual_report.ipynb` and run all cells.

## Output files

| File | Meaning |
|---|---|
| `best_ann.pt` | Production PyTorch model checkpoint |
| `submission.csv` | Kaggle submission in exact sample format |
| `run_metadata.json` | Run settings, metrics, and feature list |
| `*.png` | EDA, learning, validation, and prediction figures |

## Current status

The initial EDA charts and an earlier baseline ANN checkpoint have already been
generated. The upgraded advanced training run writes its final model and
submission into `artifacts_advanced/` when it completes.

## Why this is stronger than a basic ML notebook

It combines three complementary sources of evidence:

1. **Local signal evidence** — ANN learns GR and trajectory relationships.
2. **Reference-geology evidence** — typewell correlation finds comparable rock
   signatures.
3. **Physical continuity evidence** — monotonic alignment and rate clipping
   prevent implausible geological jumps.

That combination is much more robust than relying only on raw GR matching or a
standard tabular regression model.
