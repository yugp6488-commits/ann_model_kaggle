"""Input and output quality checks for safe production inference."""
from __future__ import annotations
import numpy as np

def validate_well(horizontal, typewell):
    issues=[]
    for frame,column,name in [(horizontal,"MD","horizontal"),(typewell,"TVT","typewell")]:
        if not frame[column].is_monotonic_increasing: issues.append(f"{name} {column} is not monotonic")
        if frame.GR.notna().mean() < .50: issues.append(f"{name} has >50% missing GR")
    return issues

def clip_rate(prediction, md, max_change_per_ft):
    """Enforce a maximum TVT rate using the empirical train-well 99th percentile."""
    out=np.asarray(prediction,dtype=float).copy()
    for i in range(1,len(out)):
        bound=max_change_per_ft*max(float(md[i]-md[i-1]),1e-6)
        out[i]=np.clip(out[i],out[i-1]-bound,out[i-1]+bound)
    return out
