"""Causal geology/trajectory features and typewell GR matching."""
import numpy as np
import pandas as pd
from .alignment import monotonic_gr_alignment

def match_typewell(horizontal, typewell, ps, window=25, stride=4, point_stride=1):
    """Causal sliding normalized-GR correlation; returns TVT and confidence."""
    hg, tg = horizontal.GR_z.to_numpy(), typewell.GR_z.to_numpy()
    tvt = typewell.TVT.to_numpy(float); w = min(window, len(tg))
    candidates = np.lib.stride_tricks.sliding_window_view(tg, w)[::max(1, stride)]
    ends = np.arange(w-1, len(tg), max(1, stride))
    out, confidence = [], []
    for i in range(ps, len(horizontal), max(1, point_stride)):
        x = hg[max(0, i-w+1):i+1]
        x = np.pad(x, (w-len(x), 0), mode="edge") if len(x) < w else x
        # Correlation is scale invariant after per-well normalization.
        scores = candidates @ x / (np.linalg.norm(candidates, axis=1) * max(np.linalg.norm(x), 1e-8))
        j = int(np.argmax(scores)); out.append(tvt[ends[j]]); confidence.append(scores[j])
    return np.asarray(out), np.asarray(confidence)

def build_features(well_id, horizontal, typewell, ps, windows=(5,15,30), match_window=25, match_stride=4, output_stride=1):
    """Return only post-PS rows, avoiding target/row leakage into features."""
    h = horizontal.copy(); g = h.GR_z
    dxyz = h[[c for c in ("X","Y","Z") if c in h]].diff().fillna(0)
    f = pd.DataFrame({"md": h.MD, "depth_fraction": np.linspace(0,1,len(h)),
                      "distance_from_ps": np.maximum(np.arange(len(h))-ps, 0),
                      "gr": g, "gr_d1": g.diff().fillna(0), "gr_d2": g.diff().diff().fillna(0)})
    for w in windows:
        r = g.rolling(w, min_periods=1)
        f[f"gr_mean_{w}"], f[f"gr_std_{w}"], f[f"gr_min_{w}"], f[f"gr_max_{w}"] = r.mean(), r.std().fillna(0), r.min(), r.max()
        f[f"gr_slope_{w}"] = g.diff(w).fillna(0) / w
    if len(dxyz.columns):
        f["step_length"] = np.sqrt((dxyz**2).sum(axis=1))
        f["dip"] = np.arctan2(dxyz.get("Z", 0), np.sqrt(dxyz.get("X",0)**2 + dxyz.get("Y",0)**2 + 1e-9))
        f["azimuth"] = np.arctan2(dxyz.get("Y",0), dxyz.get("X",0))
    matched, confidence = match_typewell(h, typewell, ps, match_window, match_stride, output_stride)
    anchor = h.TVT_input.iloc[:ps].dropna().iloc[-1] if ps and h.TVT_input.iloc[:ps].notna().any() else typewell.TVT.median()
    monotonic_tvt, monotonic_confidence = monotonic_gr_alignment(
        h.GR_z.iloc[ps::max(1, output_stride)].to_numpy(), typewell.GR_z.to_numpy(), typewell.TVT.to_numpy(), anchor, stride=match_stride)
    f = f.iloc[ps::max(1, output_stride)].reset_index(drop=True); f["matched_tvt"], f["match_confidence"] = matched, confidence
    # Known point is a causal anchor; ANN predicts TVT offset from it.
    f["anchor_tvt"] = anchor
    f["monotonic_matched_tvt"] = monotonic_tvt
    f["monotonic_match_confidence"] = monotonic_confidence
    return f.replace([np.inf,-np.inf], np.nan).fillna(0)
