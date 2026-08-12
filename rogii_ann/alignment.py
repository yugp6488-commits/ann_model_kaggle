"""Monotonic dynamic-programming alignment between horizontal and typewell GR."""
from __future__ import annotations
import numpy as np

def monotonic_gr_alignment(horizontal_gr: np.ndarray, type_gr: np.ndarray, type_tvt: np.ndarray,
                           anchor_tvt: float, stride: int = 4, max_step: int = 3,
                           transition_penalty: float = 0.15):
    """Viterbi-style global alignment with causal, physically plausible transitions.

    Unlike independent sliding-window matches, the latent typewell position can
    only move forward a bounded number of sampled typewell positions at each MD
    step.  This encodes stratigraphic continuity and eliminates pattern jumps.
    """
    positions = np.arange(0, len(type_gr), max(1, stride))
    ref, tvt = type_gr[positions], type_tvt[positions]
    n, m = len(horizontal_gr), len(ref)
    if not n or not m: return np.array([]), np.array([])
    start = int(np.argmin(np.abs(tvt-anchor_tvt)))
    prev = (tvt - tvt[start])**2 / max(np.ptp(tvt)**2, 1.0) * 50.0
    back = np.zeros((n,m), dtype=np.int16)
    # Cost is GR residual; transitions allow only smooth forward stratigraphy.
    for i, value in enumerate(horizontal_gr):
        emission = (ref-value)**2
        # Vectorised bounded Viterbi transition: evaluate each allowed forward
        # move simultaneously instead of looping over every reference position.
        options = np.full((max_step + 1, m), np.inf)
        for step in range(max_step + 1):
            options[step, step:] = prev[:m-step] + transition_penalty * step**2
        choice = np.argmin(options, axis=0)
        current = emission + options[choice, np.arange(m)]
        back[i] = np.maximum(np.arange(m) - choice, 0)
        prev = current
    state=np.zeros(n,dtype=int);state[-1]=int(np.argmin(prev))
    for i in range(n-1,0,-1): state[i-1]=back[i,state[i]]
    pred=tvt[state]
    confidence=np.exp(-np.minimum((horizontal_gr-ref[state])**2,30.0))
    return pred, confidence
