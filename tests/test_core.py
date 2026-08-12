import numpy as np
from rogii_ann.alignment import monotonic_gr_alignment
from rogii_ann.uncertainty import ConformalInterval

def test_monotonic_alignment_never_goes_backward():
    type_gr=np.linspace(-1,1,100); type_tvt=np.arange(100.0)
    pred,_=monotonic_gr_alignment(type_gr[30:50],type_gr,type_tvt,anchor_tvt=30,stride=1)
    assert np.all(np.diff(pred)>=0)

def test_conformal_interval_contains_calibration_quantile():
    interval=ConformalInterval(.9).fit([0,1,2],[0,1,3])
    lo,hi=interval.predict([2]); assert lo[0] <= 2 <= hi[0]
