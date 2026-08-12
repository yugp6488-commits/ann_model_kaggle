"""Distribution-free prediction intervals and ensemble aggregation."""
from __future__ import annotations
import numpy as np

class ConformalInterval:
    """Calibration on held-out whole wells; no assumptions about residual shape."""
    def __init__(self, coverage: float = .90): self.coverage=coverage; self.radius=None
    def fit(self, truth, prediction):
        self.radius=float(np.quantile(np.abs(np.asarray(truth)-np.asarray(prediction)), self.coverage)); return self
    def predict(self, prediction):
        if self.radius is None: raise RuntimeError("Fit conformal interval first")
        p=np.asarray(prediction); return p-self.radius,p+self.radius

def ensemble_mean_std(predictions):
    """Mean prediction and epistemic spread from independently seeded ANN models."""
    stack=np.asarray(predictions); return stack.mean(axis=0),stack.std(axis=0)
