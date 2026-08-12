"""Command-line entry point: EDA, leakage-safe ANN fitting, checkpoint, inference.

Works both as ``python -m rogii_ann.run`` and as ``python run.py`` from this
folder, making it friendlier for Windows PowerShell users.
"""
import argparse, json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))
    from rogii_ann.config import Config
    from rogii_ann.data import load_wells, validation_ps, ps_index
    from rogii_ann.features import build_features
    from rogii_ann.model import seed_everything, train_ann
    from rogii_ann.quality import clip_rate
    from rogii_ann.uncertainty import ConformalInterval
    from rogii_ann.experiment import save_run
    from rogii_ann import plots
else:
    from .config import Config
    from .data import load_wells, validation_ps, ps_index
    from .features import build_features
    from .model import seed_everything, train_ann
    from .quality import clip_rate
    from .uncertainty import ConformalInterval
    from .experiment import save_run
    from . import plots

def smooth(pred, window=1):
    """Small median filters are candidates, never an unconditional assumption."""
    return pd.Series(pred).rolling(window,center=True,min_periods=1).median().to_numpy()

def choose_postprocess(rows):
    """Choose only the held-out-validation postprocess with the lowest RMSE.

    Hard TVT-rate clipping is deliberately excluded: prior validation showed it
    hurt accuracy.  This keeps the final inference policy evidence-driven.
    """
    candidates = {"raw": 1, "median_3": 3, "median_5": 5}
    truth = rows.target_delta.to_numpy() + rows.anchor_tvt.to_numpy()
    scores, outputs = {}, {}
    for name, window in candidates.items():
        predicted = np.concatenate([smooth(g.raw_prediction.to_numpy(), window) for _,g in rows.groupby("well_id")])
        scores[name] = float(np.sqrt(np.mean((truth-predicted)**2)))
        outputs[name] = predicted
    best = min(scores, key=scores.get)
    print("Post-processing validation RMSE:", {k: round(v, 3) for k,v in scores.items()}, "| selected:", best)
    return best, candidates[best], scores, outputs[best]
def feature_rows(wells,cfg,validation,training_sample=False):
    rows=[]
    for wid,w in wells.items():
        h,t=w["horizontal"],w["typewell"]; ps=validation_ps(h,cfg.holdout_fraction) if validation else ps_index(h)
        output_stride=cfg.train_row_stride if training_sample else 1
        f=build_features(wid,h,t,ps,cfg.windows,cfg.match_window,cfg.match_stride,output_stride); f["well_id"]=wid;f["row_index"]=np.arange(ps,len(h),output_stride);f["md_plot"]=h.MD.iloc[ps::output_stride].to_numpy()
        if validation: f["target_delta"]=h.TVT.iloc[ps::output_stride].to_numpy()-f.anchor_tvt.to_numpy()
        rows.append(f)
    return pd.concat(rows,ignore_index=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data-dir",type=Path,default=PROJECT_ROOT/"data");ap.add_argument("--output-dir",type=Path,default=PROJECT_ROOT/"artifacts_advanced");ap.add_argument("--mode",choices=["full","eda"],default="full");args=ap.parse_args()
    cfg=Config(data_dir=args.data_dir,output_dir=args.output_dir);cfg.output_dir.mkdir(parents=True,exist_ok=True);seed_everything(cfg.seed)
    train,missing_train=load_wells(cfg.data_dir/"train");test,missing_test=load_wells(cfg.data_dir/"test")
    print(f"Loaded train={len(train)}, test={len(test)}, unpaired={missing_train+missing_test}")
    print("Train sample columns:",next(iter(train.values()))["horizontal"].columns.tolist());print("Sample submission:\n",pd.read_csv(cfg.data_dir/"sample_submission.csv").head())
    plots.overview(train,test,cfg.output_dir);plots.eda(train,"train",cfg.output_dir,cfg.max_plots);plots.eda(test,"test",cfg.output_dir,min(cfg.max_plots,len(test)))
    if args.mode=="eda": return
    all_rows=feature_rows(train,cfg,True,training_sample=True);meta={"well_id","row_index","md_plot","target_delta"};cols=[c for c in all_rows if c not in meta]
    rates=[]
    for w in train.values():
        h=w["horizontal"]; rates.extend(np.abs(np.diff(h.TVT.to_numpy())/np.maximum(np.diff(h.MD.to_numpy()),1e-6)))
    max_rate=float(np.quantile(rates,.99))
    # Whole-well split means no rows from a validation well are seen by the model.
    groups=all_rows.well_id.to_numpy();tr,va=next(GroupKFold(n_splits=5).split(all_rows[cols],groups=groups));scaler=StandardScaler().fit(all_rows.iloc[tr][cols])
    model,hist,rmse,device=train_ann(scaler.transform(all_rows.iloc[tr][cols]),all_rows.target_delta.iloc[tr].to_numpy(),scaler.transform(all_rows.iloc[va][cols]),all_rows.target_delta.iloc[va].to_numpy(),cfg)
    plots.training_history(hist,cfg.output_dir); torch.save({"state_dict":model.state_dict(),"features":cols,"scaler_mean":scaler.mean_,"scaler_scale":scaler.scale_,"config":cfg.__dict__},cfg.output_dir/"best_ann.pt")
    model.eval();x=scaler.transform(all_rows.iloc[va][cols]);pred=model(torch.tensor(x,dtype=torch.float32,device=device)).detach().cpu().numpy().ravel()+all_rows.anchor_tvt.iloc[va].to_numpy(); val=all_rows.iloc[va].copy();val["raw_prediction"]=pred
    postprocess_name, postprocess_window, postprocess_scores, selected_prediction = choose_postprocess(val)
    val["prediction"] = selected_prediction
    records=[]  
    for wid,g in val.groupby("well_id"):
        selected=g.prediction.to_numpy()
        records.append({"id":wid,"md":g.md_plot.to_numpy(),"truth":g.target_delta.to_numpy()+g.anchor_tvt.to_numpy(),"pred":selected,"rmse":float(np.sqrt(np.mean((g.target_delta+g.anchor_tvt-selected)**2)))})
    val_rmse=float(np.sqrt(np.mean(np.concatenate([r["truth"]-r["pred"] for r in records])**2)))
    interval=ConformalInterval(.90).fit(np.concatenate([r["truth"] for r in records]),np.concatenate([r["pred"] for r in records]))
    plots.validation_plot(records,cfg.output_dir);print(f"Validation ANN raw RMSE: {rmse:.3f}; selected TVT RMSE: {val_rmse:.3f}; 90% interval +/- {interval.radius:.2f} ft")
    # Refit uses all simulated train rows; its scaler/model are saved as final production artifact.
    scaler=StandardScaler().fit(all_rows[cols]);model,hist,_,device=train_ann(scaler.transform(all_rows[cols]),all_rows.target_delta.to_numpy(),scaler.transform(all_rows[cols]),all_rows.target_delta.to_numpy(),cfg)
    test_rows=feature_rows(test,cfg,False);p=model(torch.tensor(scaler.transform(test_rows[cols]),dtype=torch.float32,device=device)).detach().cpu().numpy().ravel()+test_rows.anchor_tvt.to_numpy();test_rows["prediction"]=np.concatenate([smooth(g,postprocess_window) for g in np.split(p,np.cumsum(test_rows.groupby("well_id").size().to_numpy())[:-1])])
    lookup=dict(zip(zip(test_rows.well_id,test_rows.row_index),test_rows.prediction));sample=pd.read_csv(cfg.data_dir/"sample_submission.csv")
    sample["tvt"]=[lookup[(x.rsplit("_",1)[0],int(x.rsplit("_",1)[1]))] for x in sample.id];sample.to_csv(cfg.output_dir/"submission.csv",index=False)
    torch.save({"state_dict":model.state_dict(),"features":cols,"scaler_mean":scaler.mean_,"scaler_scale":scaler.scale_,"hidden_sizes":cfg.hidden_sizes,"dropout":cfg.dropout,"max_tvt_rate":max_rate,"conformal_radius":interval.radius,"postprocess":postprocess_name,"postprocess_window":postprocess_window},cfg.output_dir/"best_ann.pt")
    test_records=[{"id":wid,"md":g.md_plot.to_numpy(),"gr":test[wid]["horizontal"].GR.iloc[g.row_index.iloc[0]:].to_numpy(),"pred":g.prediction.to_numpy()} for wid,g in test_rows.groupby("well_id")];plots.test_plot(test_records,cfg.output_dir)
    save_run(cfg.output_dir,cfg,{"validation_rmse":val_rmse,"raw_ann_rmse":rmse,"postprocess_scores":postprocess_scores,"selected_postprocess":postprocess_name,"max_tvt_rate":max_rate,"conformal_radius":interval.radius},cols)
    print("Saved model, figures, metrics, and submission to",cfg.output_dir)
if __name__=="__main__": main()
