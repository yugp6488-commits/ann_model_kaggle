"""File discovery, pairing, and signal-safe preprocessing."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

HORIZONTAL = re.compile(r"^(?P<id>.+?)_+horizontal_well\.csv$", re.I)

def _zscore(s):
    a = s.to_numpy(float); return (a - a.mean()) / max(a.std(), 1e-8)

def prepare(horizontal, typewell):
    h = horizontal.sort_values("MD").reset_index(drop=True).copy()
    t = typewell.sort_values("TVT").reset_index(drop=True).copy()
    # Interpolation preserves samples and local signal shape; no rows are discarded.
    for frame in (h, t):
        frame["GR_raw"] = frame["GR"]
        frame["GR"] = frame["GR"].astype(float).interpolate(limit_direction="both").bfill().ffill()
        frame["GR_smooth"] = frame["GR"].rolling(5, center=True, min_periods=1).median()
        frame["GR_z"] = _zscore(frame["GR_smooth"])
    return {"horizontal": h, "typewell": t}

def load_wells(folder: Path):
    hs, ts = {}, {}
    for p in folder.rglob("*.csv"):
        match = HORIZONTAL.match(p.name)
        if match: hs[match.group("id")] = p
        elif re.match(r"^.+?_+typewell\.csv$", p.name, re.I):
            ts[re.sub(r"_+typewell\.csv$", "", p.name, flags=re.I)] = p
    common = sorted(hs.keys() & ts.keys())
    return {wid: prepare(pd.read_csv(hs[wid]), pd.read_csv(ts[wid])) for wid in common}, sorted(hs.keys() ^ ts.keys())

def ps_index(h):
    missing = np.flatnonzero(h["TVT_input"].isna().to_numpy())
    return int(missing[0]) if len(missing) else len(h)

def validation_ps(h, fraction):
    return max(1, min(len(h)-1, round(len(h) * (1-fraction))))
