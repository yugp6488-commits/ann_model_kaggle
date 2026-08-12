# ROGII Wellbore Geology Prediction

An end-to-end PyTorch pipeline for predicting missing True Vertical Thickness
(TVT) in horizontal wells from Gamma Ray (GR), 3D trajectory, and paired
typewell reference curves.

## Included

- Robust train/test well pairing and GR preprocessing
- Rolling GR, trajectory, and typewell-alignment features
- Monotonic dynamic-programming geological alignment
- PyTorch ANN with BatchNorm, Dropout, LR scheduling, and early stopping
- Whole-well validation with a simulated Prediction Start holdout
- Conformal uncertainty intervals and validation-selected post-processing
- Jupyter visual report and a standalone prediction-review frontend
- Tests, configurations, and project documentation

## Setup

Place the Kaggle competition files under `data/` locally. The raw dataset is
intentionally ignored by Git.

```powershell
pip install -r requirements.txt
python -m rogii_ann.run --data-dir data --output-dir artifacts --mode full
```

Create inference-only predictions from an existing checkpoint:

```powershell
python -m rogii_ann.predict --data-dir data --model artifacts/best_ann.pt --output artifacts/submission.csv
```

Open `ROGII_visual_report.ipynb` for inline EDA/model plots, or open
`frontend/index.html` for the website-style prediction dashboard.

See [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) for the architecture and
workflow.
