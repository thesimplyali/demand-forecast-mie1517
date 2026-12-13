"""Render a fixed diagnostic figure set from the complete saved comparison."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fit_and_compare import CANONICAL, HERE, REF, read

COLORS={"A":"#275987","B":"#647783","C":"#AC492A"}
LABELS={"A":"A · unmasked","B":"B · 25-cap masked","C":"C · longer-trained masked"}
TITLES={"baseline":"CNN–LSTM","calendar":"Calendar","structured":"Structured","gated":"Event gate"}
SCOPES={"overall":"Overall","event_exposed":"Native exposure","outside_event":"Outside exposure",
        "matched_event":"Matched events","matched_control":"Matched controls","citywide_totals":"Citywide totals"}


def save(root, name, fig):
    with (root/name).open("xb") as f:
        fig.savefig(f,dpi=205,facecolor="white",format="png",bbox_inches="tight")
    plt.close(fig)


def common_legend(fig, ax, n=3):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=n,frameon=False,fontsize=9)


def learning(root,out):
    folds=["2023Q4","2024Q1","2024Q2"]
    sources=[(REF/"main",CANONICAL)]+[(REF/"folds"/i,out/"folds"/i) for i in folds]
    fig, axes=plt.subplots(2,4,figsize=(14.4,6),sharex="col",layout="constrained")
    for c,(title,pair) in enumerate(zip(["Reference",*folds],sources,strict=True)):
        for sys,path,style in zip(("B","C"),pair,("--","-"),strict=True):
            h=pd.read_csv(path/"history.csv")
            for r,metric in enumerate(("train_loss","val_loss")):
                ax=axes[r,c]
                ax.plot(h.epoch,h[metric],color=COLORS[sys],ls=style,label=LABELS[sys],lw=1.6)
                if r==1:
                    k=h.loc[h.val_loss.idxmin()]
                    ax.scatter(k.epoch,k.val_loss,s=28,c=COLORS[sys],zorder=4)
        for r in range(2):
            ax=axes[r,c]; ax.axvline(25,ls=":",lw=.8,c="#85929B");ax.set_yscale("log");ax.grid(axis="y",alpha=.2)
        axes[0,c].set_title(title)
        axes[1,c].set_xlabel("Epoch")
    axes[0,0].set_ylabel("Optimizer MSE (normalized)")
    axes[1,0].set_ylabel("Selection MSE (normalized)")
    common_legend(fig,axes[0,0],2)
    fig.suptitle("Masked Stage 1 learning curves and restored checkpoints",weight="bold")
    save(root,"stage1_learning.png",fig)


def strategy(root,data):
    index=data.query("group_type == 'all'").set_index(["system","variant","scope"])
    fig, axes=plt.subplots(2,2,figsize=(11.3,6.5),layout="constrained",sharex=True)
    x=np.arange(len(TITLES))
    for ax,(m,s) in zip(axes.flat,[("MAE","overall"),("MAE","matched_event"),("RMSE","overall"),("RMSE","matched_event")],strict=True):
        for i,sys in enumerate("ABC"):
            values=[index.loc[(sys,k,s),m] for k in TITLES]
            ax.plot(x,values,"o-",label=LABELS[sys],c=COLORS[sys],lw=1.35,ms=5,alpha=.95)
        ax.set(title=f"{SCOPES[s]} · {m}",ylabel="Departures per active cell-hour",xticks=x,xticklabels=list(TITLES.values()))
        ax.grid(axis="y",alpha=.20)
    common_legend(fig,axes[0,0])
    fig.suptitle("Complete two-stage systems on identical development targets",weight="bold")
    save(root,"complete_comparison.png",fig)


def ablation(root,contrasts):
    subset=contrasts.query("first_system == 'C' and second_system == 'C' and first_variant == 'calendar' and second_variant == 'structured'")
    pooled=[("overall","all","all"),("outside_event","all","all"),("event_exposed","all","all"),
            ("matched_control","all","all"),("matched_event","all","all")]
    where=[("matched_event","venue",label) for label in ("Barclays Center","Madison Square Garden","Yankee Stadium")]
    where += [("matched_event","phase",label) for label in ("before","during","after")]
    work=subset.set_index(["scope","group_type","group","metric"])
    fig, axes=plt.subplots(1,3,figsize=(14.4,4.7),layout="constrained")
    for ax,measure,group in zip(axes,("MAE","RMSE","MAE"),(pooled,pooled,where),strict=True):
        y=np.arange(len(group))
        labels=[]
        for i,key in enumerate(group):
            r=work.loc[(*key,measure)]
            b=r.second_minus_first
            if np.isfinite(r.lower_95):
                ax.hlines(i,r.lower_95,r.upper_95,color=COLORS["C"],lw=1.5)
            ax.scatter(b,i,c=COLORS["C"],s=25,zorder=4)
            labels.append(SCOPES[key[0]] if key[1]=="all" else f"{key[2].title()} · {int(r.events)}")
        ax.axvline(0,c="#6E7D88",ls=":",lw=1)
        ax.set(yticks=y,yticklabels=labels,title=measure if group is pooled else "Matched-event MAE by group",
               xlabel="Structured minus calendar\n(departures per active cell-hour)")
        ax.invert_yaxis()
        ax.grid(axis="y",alpha=.16)
    fig.suptitle("System C incremental event-feature contrast · paired week-block intervals",weight="bold")
    save(root,"event_information.png",fig)


def residuals(root,out):
    frame=pd.read_csv(out/"forward_residual_distributions.csv").query("subset=='all_active'").set_index(["system","fold"])
    folds=["2023Q4","2024Q1","2024Q2"]
    fig,axes=plt.subplots(1,3,figsize=(11.6,3.7),layout="constrained")
    x=np.arange(3)
    for ax,(m,label) in zip(axes,[("MAE","Mean absolute error"),("RMSE","Root mean squared error"),
                                  ("absolute_error_p99","99th-percentile absolute error")],strict=True):
        for offset,sys in [(-.18,"B"),(.18,"C")]:
            y=[frame.loc[(sys,f),m] for f in folds]
            bars=ax.bar(x+offset,y,width=.33,color=COLORS[sys],label=LABELS[sys]); ax.bar_label(bars,fmt="%.1f",fontsize=8,padding=2)
        ax.set(title=label,ylabel="Departures per active cell-hour",xticks=x,xticklabels=folds,ylim=(0,ax.get_ylim()[1]*1.13))
        ax.grid(axis="y",alpha=.18)
    common_legend(fig,axes[0],2)
    fig.suptitle("Frozen forward-fold errors before fitting Stage 2",weight="bold")
    save(root,"forward_residuals.png",fig)


def citywide(root,data):
    index=data.query("group_type == 'all' and scope == 'citywide_totals'").set_index(["system","variant"])
    fig,axes=plt.subplots(1,3,figsize=(12.8,3.9),layout="constrained")
    x=np.arange(len(TITLES))
    for ax,m in zip(axes,("MAE","RMSE","bias"),strict=True):
        for i,sys in enumerate("ABC"):
            p=[index.loc[(sys,v),m] for v in TITLES]
            ax.plot(x,p,"o-",lw=1.5,ms=5,c=COLORS[sys],label=LABELS[sys])
        if m=="bias":ax.axhline(0,ls=":",c="#778793",lw=1)
        ax.set(title="Signed bias" if m=="bias" else m,ylabel="Departures per hour",
               xticks=x,xticklabels=list(TITLES.values()))
        ax.tick_params(axis="x",labelrotation=15);ax.grid(axis="y",alpha=.20)
    common_legend(fig,axes[0])
    fig.suptitle("Citywide errors after summing the common active footprint",weight="bold")
    save(root,"citywide_comparison.png",fig)


def example(root,out):
    # Reuse the previous deterministic choice, which is independent of System C's errors.
    setup=read(REF/"figures/example_rules.json")
    hour=pd.Timestamp(setup["validation_example_hour"])
    with np.load(out/"validation_predictions.npz",allow_pickle=False) as f:
        i=pd.DatetimeIndex(f["hours"]).get_loc(hour)
        active=f["active_mask"].reshape(29,16)
        demand=f["actual"][i].reshape(29,16)
        preds=[f[f"C_{v}"][i].reshape(29,16) for v in ("calendar","structured")]
    errors=[demand-p for p in preds]
    mx=max(v[active].max() for v in [demand,*preds]); lim=max(np.abs(v[active]).max() for v in errors)
    fig,axes=plt.subplots(1,5,figsize=(13.1,4.4),layout="constrained",sharey=True)
    panels=[demand,*preds,*errors]
    for i,(ax,v,title) in enumerate(zip(axes,panels,("Observed","Calendar","Structured","Calendar residual","Structured residual"),strict=True)):
        error=i>=3
        image=ax.imshow(np.ma.masked_where(~active,v),origin="lower",interpolation="nearest",
            cmap=plt.get_cmap("RdBu_r" if error else "Blues").with_extremes(bad="#DEE2E5"),
            vmin=-lim if error else 0,vmax=lim if error else mx)
        if i==2:demand_image=image
        if i==4:residual_image=image
        ax.set(title=title,xlabel="Grid column")
    axes[0].set_ylabel("Grid row")
    fig.colorbar(demand_image,ax=list(axes[:3]),location="bottom",label="Departures per cell-hour")
    fig.colorbar(residual_image,ax=list(axes[3:]),location="bottom",label="Actual − forecast (departures per cell-hour)")
    fig.suptitle(f"Previously fixed validation example · {hour:%Y-%m-%d %H:%M} NYC local time",weight="bold")
    save(root,"fixed_validation_maps.png",fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE)
    out=parser.parse_args().output.resolve()
    root=out/"figures";root.mkdir(exist_ok=False)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"axes.titlecolor":"#17293B","font.size":10})
    data=pd.read_csv(out/"validation_metrics.csv")
    learning(root,out)
    strategy(root,data)
    ablation(root,pd.read_csv(out/"contrasts.csv"))
    residuals(root,out)
    citywide(root,data)
    example(root,out)


if __name__=="__main__":
    main()
