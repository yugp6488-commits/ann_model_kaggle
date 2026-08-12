"""Inference-only command: load a trained checkpoint and create predictions."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))
    from rogii_ann.config import Config
    from rogii_ann.data import load_wells, ps_index
    from rogii_ann.features import build_features
    from rogii_ann.model import TVTNet
    from rogii_ann.quality import clip_rate
else:
    from .config import Config
    from .data import load_wells, ps_index
    from .features import build_features
    from .model import TVTNet
    from .quality import clip_rate

def smooth(values, window=1):
    return pd.Series(values).rolling(window, center=True, min_periods=1).median().to_numpy()

def main():
    parser=argparse.ArgumentParser(description="Create ROGII predictions without retraining.")
    parser.add_argument("--data-dir",type=Path,default=PROJECT_ROOT/"data")
    parser.add_argument("--model",type=Path,default=PROJECT_ROOT/"artifacts_advanced"/"best_ann.pt")
    parser.add_argument("--output",type=Path,default=PROJECT_ROOT/"artifacts_advanced"/"submission.csv")
    parser.add_argument("--well-id",help="Optional: print predictions only for this well ID")
    args=parser.parse_args()
    if not args.model.exists():
        raise FileNotFoundError(f"Model not found: {args.model}. Finish training first with: python run.py --mode full")
    checkpoint=torch.load(args.model,map_location="cpu",weights_only=False)
    config=Config(data_dir=args.data_dir)
    config.match_stride=checkpoint.get("match_stride",config.match_stride)
    wells,missing=load_wells(args.data_dir/"test")
    if missing: print("Warning: unpaired test files:",missing)
    features=[]
    for well_id,well in wells.items():
        h,t=well["horizontal"],well["typewell"]; ps=ps_index(h)
        f=build_features(well_id,h,t,ps,config.windows,config.match_window,config.match_stride)
        f["well_id"],f["row_index"]=well_id,np.arange(ps,len(h));f["md_plot"]=h.MD.iloc[ps:].to_numpy()
        features.append(f)
    rows=pd.concat(features,ignore_index=True); cols=checkpoint["features"]
    missing_cols=set(cols)-set(rows)
    if missing_cols: raise ValueError(f"Feature version mismatch. Missing: {sorted(missing_cols)}")
    scaled=(rows[cols].to_numpy()-np.asarray(checkpoint["scaler_mean"])) / np.asarray(checkpoint["scaler_scale"])
    model=TVTNet(len(cols),tuple(checkpoint.get("hidden_sizes",(256,128,64,32))),checkpoint.get("dropout",.15))
    model.load_state_dict(checkpoint["state_dict"]);model.eval()
    with torch.no_grad(): delta=model(torch.tensor(scaled,dtype=torch.float32)).numpy().ravel()
    window=int(checkpoint.get("postprocess_window",1))
    raw=delta+rows.anchor_tvt.to_numpy()
    rows["prediction"]=np.concatenate([smooth(g,window) for g in np.split(raw,np.cumsum(rows.groupby("well_id").size().to_numpy())[:-1])])
    if args.well_id:
        out=rows.loc[rows.well_id==args.well_id,["well_id","row_index","md_plot","prediction"]]
        if out.empty: raise KeyError(f"Unknown test well: {args.well_id}")
        print(out.head(20).to_string(index=False)); return
    lookup=dict(zip(zip(rows.well_id,rows.row_index),rows.prediction));sample=pd.read_csv(args.data_dir/"sample_submission.csv")
    sample["tvt"]=[lookup[(x.rsplit("_",1)[0],int(x.rsplit("_",1)[1]))] for x in sample.id]
    args.output.parent.mkdir(parents=True,exist_ok=True);sample.to_csv(args.output,index=False)
    print(f"Saved {len(sample):,} predictions to {args.output}")

if __name__=="__main__": main()
