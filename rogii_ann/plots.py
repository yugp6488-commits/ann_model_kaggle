"""All visual reports. Each function calls show() and also writes a PNG."""
from pathlib import Path
import os
import sys
_cache = Path.cwd() / ".mplconfig"
_cache.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache))
import matplotlib
# Servers and the bundled runtime have no Tk display; Agg still renders PNGs and
# Jupyter displays them inline through its own backend.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

BLUE, BLACK, GREEN, ORANGE = "#1976d2", "#263238", "#2e7d32", "#ef6c00"
def _finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    # In Jupyter this renders under the executing cell. The CLI is headless and
    # should save files quietly instead of emitting non-interactive warnings.
    if "ipykernel" in sys.modules:
        plt.show()
    plt.close(fig)

def eda(wells, split, output, count=6):
    ids=list(wells)[:count]; fig, ax=plt.subplots(2,3,figsize=(16,8));
    for a,wid in zip(ax.flat,ids):
        h=wells[wid]["horizontal"]; ps=np.flatnonzero(h.TVT_input.isna())[0] if h.TVT_input.isna().any() else len(h)
        a.plot(h.MD,h.GR,color=BLUE,label="GR (API)"); b=a.twinx(); b.plot(h.MD,h.TVT,color=GREEN,label="TVT (ft)") if "TVT" in h else None
        a.axvline(h.MD.iloc[min(ps,len(h)-1)],color="red",ls="--",label="PS"); a.set(title=wid,xlabel="MD (ft)",ylabel="GR (API)"); a.grid();
    _finish(fig,output/f"{split}_sample_wells.png")
    fig,ax=plt.subplots(2,3,figsize=(16,8))
    for a,wid in zip(ax.flat,ids):
        t=wells[wid]["typewell"]; a.plot(t.TVT,t.GR,color=BLACK); a.set(title=f"{wid} typewell",xlabel="TVT (ft)",ylabel="GR (API)"); a.grid()
    _finish(fig,output/f"{split}_typewells.png")

def overview(train,test,output):
    fig,ax=plt.subplots(1,2,figsize=(14,5))
    for a,wells,name in zip(ax,[train,test],["Train","Test"]):
        lengths=[len(x["horizontal"]) for x in wells.values()]; a.hist(lengths,bins=30,color=BLUE,alpha=.8); a.set(title=f"{name} well lengths",xlabel="Rows",ylabel="Wells");a.grid()
    _finish(fig,output/"well_length_distribution.png")
    fig,ax=plt.subplots(figsize=(10,5))
    for wells,label,color in [(train,"train horizontal",BLUE),(train,"typewell",BLACK),(test,"test horizontal",ORANGE)]:
        data=np.concatenate([v["typewell" if label=="typewell" else "horizontal"].GR.dropna().to_numpy() for v in wells.values()]); ax.hist(data,bins=80,density=True,histtype="step",label=label,color=color)
    ax.legend();ax.set(title="GR distribution",xlabel="GR (API)",ylabel="Density");ax.grid();_finish(fig,output/"gr_distribution.png")

def training_history(history,output):
    fig,ax=plt.subplots(1,2,figsize=(12,4)); ax[0].plot(history["loss"],color=BLUE);ax[1].plot(history["rmse"],color=ORANGE)
    ax[0].set(title="Training loss",xlabel="Epoch",ylabel="MSE");ax[1].set(title="Validation RMSE",xlabel="Epoch",ylabel="RMSE (ft)")
    for a in ax:
        a.grid()
    _finish(fig,output/"training_history.png")

def validation_plot(records,output):
    fig,axes=plt.subplots(2,3,figsize=(16,8))
    for a,r in zip(axes.flat,records[:6]):
        a.plot(r["md"],r["truth"],color=GREEN,label="True TVT"); a.plot(r["md"],r["pred"],color=ORANGE,label="ANN prediction");a.axvline(r["md"][0],c="red",ls="--",label="PS")
        a.set(title=r["id"],xlabel="MD (ft)",ylabel="TVT (ft)");a.grid();a.legend(fontsize=7)
    _finish(fig,output/"validation_curves.png")
    rmses=np.array([r["rmse"] for r in records]); ids=np.array([r["id"] for r in records]);order=np.argsort(rmses)
    fig,ax=plt.subplots(figsize=(14,5));ax.bar(np.arange(len(ids)),rmses[order],color=ORANGE);ax.set(title="Post-processed RMSE by validation well",xlabel="Validation well",ylabel="RMSE (ft)");ax.grid(axis="y");_finish(fig,output/"per_well_rmse.png")
    y=np.concatenate([r["truth"] for r in records]);p=np.concatenate([r["pred"] for r in records]);fig,ax=plt.subplots(figsize=(6,6));ax.scatter(y,p,s=2,alpha=.25,color=ORANGE);lim=[min(y.min(),p.min()),max(y.max(),p.max())];ax.plot(lim,lim,"k--");ax.set(title="ANN parity",xlabel="True TVT (ft)",ylabel="Predicted TVT (ft)");ax.grid();_finish(fig,output/"parity.png")

def test_plot(records,output):
    fig,axes=plt.subplots(3,2,figsize=(14,12))
    for a,r in zip(axes.flat,records[:6]):
        a.plot(r["md"],r["gr"],color=BLUE,label="GR");b=a.twinx();b.plot(r["md"],r["pred"],color=ORANGE,label="Predicted TVT");a.axvline(r["md"][0],c="red",ls="--")
        a.set(title=r["id"],xlabel="MD (ft)",ylabel="GR (API)");b.set_ylabel("TVT (ft)");a.grid()
    _finish(fig,output/"test_predictions.png")
