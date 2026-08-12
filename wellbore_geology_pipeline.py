"""ROGII Wellbore Geology Prediction: end-to-end GR correlation baseline.

Run from this repository (or pass --data-dir):
    python wellbore_geology_pipeline.py --data-dir data

The script is deliberately dependency-light.  LightGBM is used when installed;
otherwise its optional model layer transparently uses Ridge regression.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
try:
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False
    def mean_squared_error(a, b):
        return float(np.mean((np.asarray(a) - np.asarray(b)) ** 2))

try:
    import matplotlib.pyplot as plt
    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False

try:
    from scipy.ndimage import median_filter
except ImportError:
    def median_filter(values: np.ndarray, size: int, mode: str = "nearest") -> np.ndarray:
        return pd.Series(values).rolling(size, center=True, min_periods=1).median().to_numpy()

try:
    from lightgbm import LGBMRegressor
    HAVE_LIGHTGBM = HAVE_SKLEARN
except ImportError:
    HAVE_LIGHTGBM = False


Well = Dict[str, pd.DataFrame]
HORIZONTAL_SUFFIX = re.compile(r"^(?P<id>.+?)_+horizontal_well\.csv$", re.I)


def zscore(values: pd.Series) -> np.ndarray:
    """Finite, per-well z-score; robust to a flat or entirely missing curve."""
    x = values.astype(float).interpolate(limit_direction="both").bfill().ffill().to_numpy()
    if len(x) == 0:
        return x
    std = np.nanstd(x)
    return (x - np.nanmean(x)) / (std if std > 1e-8 else 1.0)


def clean_well(horizontal: pd.DataFrame, typewell: pd.DataFrame) -> Well:
    """Sort depth axes and interpolate GR without changing the sample order/count."""
    h = horizontal.sort_values("MD").reset_index(drop=True).copy()
    t = typewell.sort_values("TVT").reset_index(drop=True).copy()
    h["GR"] = h["GR"].astype(float).interpolate(limit_direction="both").bfill().ffill()
    t["GR"] = t["GR"].astype(float).interpolate(limit_direction="both").bfill().ffill()
    h["GR_z"] = zscore(h["GR"])
    t["GR_z"] = zscore(t["GR"])
    return {"horizontal": h, "typewell": t}


def load_wells(folder: Path) -> Dict[str, Well]:
    """Recursively pair CSVs; accepts either _ or __ between ID and suffix."""
    horizontals: Dict[str, Path] = {}
    typewells: Dict[str, Path] = {}
    for path in folder.rglob("*.csv"):
        match = HORIZONTAL_SUFFIX.match(path.name)
        if match:
            horizontals[match.group("id")] = path
        elif re.match(r"^.+?_+typewell\.csv$", path.name, re.I):
            well_id = re.sub(r"_+typewell\.csv$", "", path.name, flags=re.I)
            typewells[well_id] = path
    missing = sorted(set(horizontals) ^ set(typewells))
    if missing:
        print(f"Warning: skipping unpaired wells in {folder}: {missing}")
    wells = {}
    for well_id in sorted(set(horizontals) & set(typewells)):
        wells[well_id] = clean_well(pd.read_csv(horizontals[well_id]), pd.read_csv(typewells[well_id]))
    return wells


def prediction_start(horizontal: pd.DataFrame) -> int:
    """First unknown TVT_input sample (PS); if none, returns len(horizontal)."""
    unknown = np.flatnonzero(horizontal["TVT_input"].isna().to_numpy())
    return int(unknown[0]) if len(unknown) else len(horizontal)


def simulated_start(horizontal: pd.DataFrame, holdout_fraction: float = 0.30) -> int:
    """PS for validation: hide the final fraction, constrained to leave a seed."""
    return max(1, min(len(horizontal) - 1, int(round(len(horizontal) * (1 - holdout_fraction)))))


def carry_forward(horizontal: pd.DataFrame, ps: int) -> np.ndarray:
    known = horizontal["TVT_input"].iloc[:ps]
    if known.notna().any():
        return np.full(len(horizontal) - ps, known.dropna().iloc[-1], dtype=float)
    return np.zeros(len(horizontal) - ps, dtype=float)


def _type_windows(type_gr: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return each trailing GR window and its ending row index in the typewell."""
    if len(type_gr) < window:
        window = len(type_gr)
    windows = np.lib.stride_tricks.sliding_window_view(type_gr, window)
    return windows, np.arange(window - 1, len(type_gr))


def pattern_match_predict(horizontal: pd.DataFrame, typewell: pd.DataFrame, ps: int,
                          window: int = 25, anchor_weight: float = 20.0,
                          candidate_stride: int = 4) -> np.ndarray:
    """Map each post-PS GR window to the closest typewell GR window.

    The score combines normalized window MSE and a soft TVT-distance penalty from
    the prior prediction.  This avoids implausible layer-to-layer jumps while
    preserving the GR match as the primary signal.
    """
    if ps >= len(horizontal):
        return np.array([], dtype=float)
    h_gr, t_gr = horizontal["GR_z"].to_numpy(), typewell["GR_z"].to_numpy()
    t_tvt = typewell["TVT"].to_numpy(float)
    tw, end_rows = _type_windows(t_gr, min(window, len(t_gr)))
    # Scan the full TVT range at a configurable density.  One is exhaustive;
    # four is a practical default for the half-foot sampled typewell curves.
    choose = np.unique(np.r_[np.arange(0, len(end_rows), max(1, candidate_stride)), len(end_rows) - 1])
    tw, end_rows = tw[choose], end_rows[choose]
    w = tw.shape[1]
    tvt_scale = max(np.ptp(t_tvt), 1.0)
    known = horizontal["TVT_input"].iloc[:ps].dropna()
    previous = float(known.iloc[-1]) if len(known) else float(np.median(t_tvt))
    result: List[float] = []
    for idx in range(ps, len(horizontal)):
        recent = h_gr[max(0, idx - w + 1):idx + 1]
        # Pad at the left only for very early PS points, retaining current order.
        if len(recent) < w:
            recent = np.pad(recent, (w - len(recent), 0), mode="edge")
        mse = np.mean((tw - recent) ** 2, axis=1)
        anchor = ((t_tvt[end_rows] - previous) / tvt_scale) ** 2
        best = int(np.argmin(mse + anchor_weight * anchor))
        previous = float(t_tvt[end_rows[best]])
        result.append(previous)
    return np.asarray(result)


def postprocess(prediction: np.ndarray, median_window: int = 7) -> np.ndarray:
    if len(prediction) < 3:
        return prediction
    size = min(median_window if median_window % 2 else median_window - 1, len(prediction) // 2 * 2 + 1)
    return median_filter(prediction, size=max(size, 1), mode="nearest")


def make_features(horizontal: pd.DataFrame, matched: np.ndarray, ps: int) -> pd.DataFrame:
    """Features only for prediction rows; matched TVT is the GR-correlation prior."""
    gr = horizontal["GR_z"]
    feature = pd.DataFrame({
        "gr": gr, "gr_mean_15": gr.rolling(15, min_periods=1).mean(),
        "gr_std_15": gr.rolling(15, min_periods=1).std().fillna(0),
        "gr_slope_15": gr.diff(14).fillna(0) / 14,
        "md": horizontal["MD"],
    })
    for col in ("X", "Y", "Z"):
        if col in horizontal:
            feature[col.lower()] = horizontal[col]
    feature = feature.iloc[ps:].reset_index(drop=True)
    feature["matched_tvt"] = matched
    return feature.replace([np.inf, -np.inf], np.nan).fillna(0)


def build_validation_rows(train: Dict[str, Well], holdout: float, window: int, anchor: float, candidate_stride: int):
    rows, targets, groups, metrics = [], [], [], []
    for well_id, well in train.items():
        h, t = well["horizontal"], well["typewell"]
        ps = simulated_start(h, holdout)
        h_sim = h.copy(); h_sim.loc[ps:, "TVT_input"] = np.nan
        baseline = carry_forward(h_sim, ps)
        matched = postprocess(pattern_match_predict(h_sim, t, ps, window, anchor, candidate_stride))
        truth = h["TVT"].iloc[ps:].to_numpy(float)
        metrics.append((well_id, np.sqrt(mean_squared_error(truth, baseline)), np.sqrt(mean_squared_error(truth, matched))))
        rows.append(make_features(h_sim, matched, ps)); targets.extend(truth); groups.extend([well_id] * len(truth))
    return pd.concat(rows, ignore_index=True), np.asarray(targets), np.asarray(groups), metrics


def evaluate(train: Dict[str, Well], holdout: float, window: int, anchor: float, use_ml: bool, candidate_stride: int):
    x, y, groups, per_well = build_validation_rows(train, holdout, window, anchor, candidate_stride)
    summary = pd.DataFrame(per_well, columns=["well_id", "carry_forward_rmse", "pattern_rmse"])
    print("\nValidation (last {:.0%} of each train well hidden):".format(holdout))
    print(summary[["carry_forward_rmse", "pattern_rmse"]].mean().to_frame("mean_RMSE").T.round(3).to_string(index=False))
    if not use_ml or len(set(groups)) < 2:
        return None
    if not HAVE_SKLEARN:
        print("scikit-learn is not installed; skipping optional ML layer.")
        return None
    prediction = np.zeros(len(y))
    folds = min(5, len(set(groups)))
    for train_ix, valid_ix in GroupKFold(folds).split(x, y, groups):
        model = (LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbosity=-1)
                 if HAVE_LIGHTGBM else make_pipeline(StandardScaler(), Ridge(alpha=5.0)))
        model.fit(x.iloc[train_ix], y[train_ix])
        prediction[valid_ix] = model.predict(x.iloc[valid_ix])
    print("ML ({}) grouped-CV RMSE: {:.3f}".format("LightGBM" if HAVE_LIGHTGBM else "Ridge fallback", np.sqrt(mean_squared_error(y, prediction))))
    final_model = (LGBMRegressor(n_estimators=300, learning_rate=0.04, random_state=42, verbosity=-1)
                   if HAVE_LIGHTGBM else make_pipeline(StandardScaler(), Ridge(alpha=5.0)))
    final_model.fit(x, y)
    return final_model


def save_eda(well_id: str, well: Well, output: Path) -> None:
    if not HAVE_MATPLOTLIB:
        print("Matplotlib is not installed; skipping EDA image (install matplotlib to enable it).")
        return
    h, t = well["horizontal"], well["typewell"]
    ps = prediction_start(h)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].plot(h["MD"], h["GR"], lw=.7); axes[0].axvline(h["MD"].iloc[min(ps, len(h)-1)], c="r", ls="--")
    axes[0].set(title=f"{well_id}: horizontal GR", xlabel="MD", ylabel="GR")
    axes[1].plot(t["TVT"], t["GR"], lw=.7); axes[1].set(title="Typewell GR", xlabel="TVT", ylabel="GR")
    image = next((p for p in output.parent.joinpath("train").glob(f"{well_id}.png")), None)
    if image:
        axes[2].imshow(plt.imread(image)); axes[2].set_title("ROGII reference plot")
    else:
        axes[2].text(.5, .5, "No reference PNG", ha="center"); axes[2].set_title("Reference plot")
    axes[2].axis("off"); fig.tight_layout(); fig.savefig(output, dpi=160); plt.close(fig)


def submission(test: Dict[str, Well], sample: pd.DataFrame, model, window: int, anchor: float, candidate_stride: int) -> pd.DataFrame:
    predictions: Dict[Tuple[str, int], float] = {}
    for well_id, well in test.items():
        h, t = well["horizontal"], well["typewell"]
        ps = prediction_start(h)
        matched = postprocess(pattern_match_predict(h, t, ps, window, anchor, candidate_stride))
        final = model.predict(make_features(h, matched, ps)) if model is not None else matched
        final = postprocess(np.asarray(final))
        predictions.update({(well_id, ps + i): float(value) for i, value in enumerate(final)})
    result = sample.copy()
    if list(result.columns) != ["id", "tvt"]:
        raise ValueError("Unexpected sample_submission columns: " + str(result.columns.tolist()))
    def lookup(value: str) -> float:
        well_id, row = value.rsplit("_", 1)
        key = (well_id, int(row))
        if key not in predictions:
            raise KeyError(f"No prediction for sample ID {value}; check PS/row indexing")
        return predictions[key]
    result["tvt"] = result["id"].map(lookup)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--window", type=int, default=25)
    parser.add_argument("--anchor-weight", type=float, default=20.0)
    parser.add_argument("--candidate-stride", type=int, default=4, help="1=exhaustive typewell matching; higher is faster")
    parser.add_argument("--holdout", type=float, default=.30)
    parser.add_argument("--use-ml", action="store_true", help="enable switchable grouped-CV ML layer")
    args = parser.parse_args()
    train_dir, test_dir = args.data_dir / "train", args.data_dir / "test"
    print("Train files:", [p.name for p in sorted(train_dir.iterdir())[:12]])
    print("Test files:", [p.name for p in sorted(test_dir.iterdir())[:12]])
    train, test = load_wells(train_dir), load_wells(test_dir)
    print(f"Loaded {len(train)} train pairs and {len(test)} test pairs.")
    first_id, first = next(iter(train.items()))
    print("\nFirst train horizontal:\n", first["horizontal"].drop(columns="GR_z").head())
    print("\nFirst train typewell:\n", first["typewell"].drop(columns="GR_z").head())
    save_eda(first_id, first, args.data_dir / "eda_sample.png")
    if HAVE_MATPLOTLIB:
        print("Saved EDA including the supplied PNG to", args.data_dir / "eda_sample.png")
    model = evaluate(train, args.holdout, args.window, args.anchor_weight, args.use_ml, args.candidate_stride)
    sample = pd.read_csv(args.data_dir / "sample_submission.csv")
    print("\nSample submission:\n", sample.head().to_string(index=False))
    result = submission(test, sample, model, args.window, args.anchor_weight, args.candidate_stride)
    output = args.data_dir / "submission.csv"
    result.to_csv(output, index=False)
    print(f"Saved {len(result):,} predictions to {output}")


if __name__ == "__main__":
    main()
