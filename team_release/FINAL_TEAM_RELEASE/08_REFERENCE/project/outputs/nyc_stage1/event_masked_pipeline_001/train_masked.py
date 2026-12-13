"""Prepare the fixed mask, fit new masked CNN–LSTMs and save forward residuals."""

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
OLD = WORKSPACE / "outputs/nyc_stage2/residual_correction_001"
STAGE1 = WORKSPACE / "outputs/nyc_stage1/spatial_resolution_001"
sys.dont_write_bytecode = True
sys.path.insert(0, str(OLD))
import build_forward_folds as forward
import run_corrections as core
from nyc_cnn_lstm_training import ValidationData, build_model, load_data, summarize
from src.model import DemandSequences, evaluate_loss, predict
from src.demand import VAL_START, TEST_START
from mask_loss import TargetLossDataset, target_masked_mse

write = forward.write_json
digest = forward.digest


def prepare_mask(out, hours, grid, shape, event_sha):
    directory = out / "mask"
    directory.mkdir()
    sparse, catalog = core.schedule_features(directory, grid, shape, hours, event_sha)
    mask = np.zeros((len(hours), np.prod(shape)), dtype=bool)
    positions = hours.get_indexer(sparse.target_hour)
    assert (positions >= 0).all() and sparse.latest_known_by.le(sparse.target_hour).all()
    mask[positions, sparse.cell_id.to_numpy()] = True
    assert mask.sum() == len(sparse)
    old = pd.read_parquet(OLD / "event_features_heuristic.parquet")
    rebuilt = sparse.set_index(["target_hour","cell_id"]).loc[
        pd.MultiIndex.from_frame(old[["target_hour","cell_id"]])
    ].reset_index()
    pd.testing.assert_frame_equal(old.reset_index(drop=True), rebuilt[old.columns], check_dtype=False)
    np.savez_compressed(directory / "event_exposure.npz", hours=hours.to_numpy(), exposed=mask)
    links = sparse[["target_hour","cell_id","contributing_event_ids"]].copy()
    links["event_id"] = links.pop("contributing_event_ids").str.split("|")
    venues = pd.read_csv(core.CSV_EVENTS,usecols=["event_id","venue"])
    catalog = catalog.merge(venues,on="event_id",validate="one_to_one")
    links = links.explode("event_id").merge(catalog[["event_id","category","venue","start_time","expected_end_time"]],
                                           on="event_id",validate="many_to_one")
    midpoint = links.target_hour + core.HOUR/2
    links["phase"] = np.where(midpoint < links.start_time,"before",
                             np.where(midpoint < links.expected_end_time,"during","after"))
    assert not links.duplicated(["target_hour","cell_id","event_id"]).any()
    return mask, links, directory


def scopes_summary(scopes, mask, links, hours, directory, event_sha):
    row, distributions = [], []
    for fit_name, role, positions, active in scopes:
        cells = np.flatnonzero(active)
        marked = int(mask[np.ix_(positions,cells)].sum())
        total = int(len(positions)*len(cells))
        removed = marked if role == "optimization" else 0
        row.append({"fit":fit_name,"role":role,"first":str(hours[positions[0]]),"last":str(hours[positions[-1]]),
                    "hours":len(positions),"active_cells":len(cells),"active_cell_hours":total,
                    "exposed_active_cell_hours":marked,"excluded_from_loss":removed,
                    "fraction_excluded":removed/total})
        selected = links[links.target_hour.isin(hours[positions]) & links.cell_id.isin(cells)]
        assert len(selected[["target_hour","cell_id"]].drop_duplicates()) == marked
        for facet in ("category","venue","phase"):
            for item, section in selected.groupby(facet):
                distributions.append({"fit":fit_name,"role":role,"facet":facet,"value":item,
                                      "unique_cell_hours":len(section[["target_hour","cell_id"]].drop_duplicates()),
                                      "event_ids":section.event_id.nunique()})
    pd.DataFrame(row).to_csv(directory / "mask_counts.csv",index=False)
    pd.DataFrame(distributions).to_csv(directory / "mask_distribution.csv",index=False)
    write(directory/"metadata.json",{
        "event_sha256":event_sha,"mask_sha256":digest(directory/"event_exposure.npz"),
        "counts_sha256":digest(directory/"mask_counts.csv"),"distribution_sha256":digest(directory/"mask_distribution.csv"),
        "true_means":"heuristic event exposure; optimization takes the complement and intersects with active support",
        "policy":"Point venues; within 1 km of cell center or containing cell; midpoint within [start−2h,end+3h); known_by <= origin; union.",
        "availability":"Retrospective catalog labeled by heuristic as-of dates; exact historical availability is unverified.",
        "overlap":"Counts deduplicate cell-hour within each facet value; values within a facet may overlap.",
    })


def fit_masked(directory, data, exposure, config, device):
    directory.mkdir(exist_ok=False,parents=True)
    torch.manual_seed(config["seed"])
    model = build_model(config,data).to(device)
    params = sum(p.numel() for p in model.parameters())
    assert params == config["parameters"]
    settings = {**config,"scale":data.scale,"active_cells":int(data.active.sum()),
                "active_cell_ids":np.flatnonzero(data.active).tolist(),
                "loss":"masked target-cell-hour MSE over active and unexposed optimizer targets",
                "selection_loss":"original unmasked active-cell MSE"}
    write(directory/"config.json", settings)
    seq, workers = config["seq_len"], config["num_workers"]
    train = TargetLossDataset(DemandSequences(data.grids,data.train,data.scale,seq), exposure)
    tr = DataLoader(train,batch_size=config["train_batch_size"],shuffle=True,num_workers=workers)
    va = DataLoader(DemandSequences(data.grids,data.val,data.scale,seq),
                    batch_size=config["val_batch_size"],shuffle=False,num_workers=workers)
    opt = torch.optim.Adam(model.parameters(),lr=config["lr"])
    best, state, wait, history, gradient = float("inf"),None,0,[],None
    total_retained = len(data.train)*int(data.active.sum()) - int(exposure[data.train][:,data.active].sum())
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    with (directory/"training.log").open("w",buffering=1) as log:
        for epoch in range(1,config["epoch_cap"]+1):
            model.train()
            finish,denominator,empty = 0.,0,0
            t0 = perf_counter()
            for x,y,keep in tr:
                x,y,keep = x.to(device),y.to(device),keep.to(device)
                effective = model.mask * keep
                n = int(effective.sum().item())
                if not n:
                    empty += 1
                    continue
                opt.zero_grad()
                predicted = model(x)
                inspect = gradient is None and (n < int(data.active.sum())*len(x))
                if inspect:
                    predicted.retain_grad()
                loss = target_masked_mse(predicted,y,effective)
                loss.backward()
                if inspect:
                    if not all(torch.isfinite(t).all().item() for t in (x,y,predicted,predicted.grad,*(p.grad for p in model.parameters()))):
                        raise ValueError("Nonfinite forward/backward values")
                    excluded = model.mask.bool() & ~keep
                    g = predicted.grad
                    assert not torch.count_nonzero(g[excluded])
                    regular = int(torch.count_nonzero(g[effective.bool()]))
                    grad = model.head.weight.grad.norm().item()
                    if not regular or grad <= 0:
                        raise ValueError("Missing nonzero gradients")
                    gradient = {"nonzero_included_output_gradients":regular,"excluded_output_entries":int(excluded.sum().item()),
                                "nonzero_excluded_output_gradients":0,"head_weight_gradient_norm":grad,"finite":True}
                opt.step()
                denominator += n
                finish += loss.item()*n
            assert denominator == total_retained
            val_loss = evaluate_loss(model,va,device)
            if not np.isfinite([finish,val_loss]).all():
                raise ValueError("Nonfinite epoch losses")
            history.append({"epoch":epoch,"train_loss":finish/denominator,"val_loss":val_loss,
                            "participating_cell_hours":denominator,"empty_batches":empty,
                            "seconds":perf_counter()-t0})
            improved = val_loss < best
            if improved:
                best,state,wait = val_loss,copy.deepcopy(model.state_dict()),0
            else:
                wait += 1
            print(f"epoch {epoch}: train {finish/denominator:.8f}, full selection {val_loss:.8f}, {perf_counter()-t0:.1f}s"
                  + (" *" if improved else ""),file=log)
            if wait >= config["patience"]:
                break
    torch.cuda.synchronize(device)
    elapsed = perf_counter()-started
    peak = torch.cuda.max_memory_allocated(device)
    assert gradient is not None and all(torch.isfinite(p).all().item() for p in state.values())
    history = pd.DataFrame(history)
    history.to_csv(directory/"history.csv",index=False)
    model.load_state_dict(state,strict=True)
    checkpoint = directory/"checkpoint.pt"
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},checkpoint)
    restored = build_model(settings,data)
    restored.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    for key,value in restored.state_dict().items():
        torch.testing.assert_close(value,state[key].cpu(),rtol=0,atol=0)
    t1 = perf_counter()
    forecast = predict(restored.to(device),va,device,data.scale)
    torch.cuda.synchronize(device)
    val_seconds = perf_counter()-t1
    np.testing.assert_array_equal(forecast,predict(model,va,device,data.scale))
    assert np.isfinite(forecast).all() and (forecast>=0).all() and not forecast[:,~data.active].any()
    np.savez_compressed(directory/"validation_predictions.npz",predictions=forecast,positions=data.val,
                        hours=data.validation_hours,actual=data.actual,active_mask=data.active)
    result = summarize(history,config,core.score(data.actual[:,data.active],forecast[:,data.active]),elapsed,peak)
    result.update(selection_inference_seconds=val_seconds, checkpoint_sha256=digest(checkpoint),
                  prediction_reload_exact=True, gradient_check=gradient)
    write(directory/"result.json",result)
    print(directory.name,result["epochs_run"],result["best_epoch"],result["MAE"],flush=True)
    return restored,result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE)
    out = parser.parse_args().output.resolve()
    if not out.is_relative_to(WORKSPACE/"outputs/nyc_stage1") or (out/"mask").exists():
        parser.error("Choose a fresh Stage 1 run directory")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    out.mkdir(exist_ok=True,parents=True)
    proof = subprocess.check_output([sys.executable,"-B",str(HERE/"test_masked_loss.py")],text=True)
    (out/"synthetic_mask_test.txt").write_text(proof)
    prior = json.loads((STAGE1/"experiment.json").read_text())
    prev_folds = json.loads((OLD/"forward_folds.json").read_text())
    features_meta = json.loads((OLD/"metadata.json").read_text())
    config,grid = prior["config"],prior["grid"]
    path = STAGE1/"hourly_demand_1000m.parquet"
    assert digest(path)==prior["coarse_data_sha256"]
    git = ["git","--no-optional-locks","-C",str(WORKSPACE/"repo")]
    commit = subprocess.check_output([*git,"rev-parse","HEAD"],text=True).strip()
    assert commit==prior["git_commit"]==prev_folds["source_commit"]
    assert not subprocess.check_output([*git,"status","--porcelain"],text=True).strip()
    data = load_data(path,config,config["seq_len"])
    hours = data.times
    assert hours[-1] < TEST_START
    old_pred = STAGE1/"validation_common_grid.npz"
    with np.load(old_pred,allow_pickle=False) as old:
        for label,computed in [("hours",data.validation_hours),("positions",data.val),("active_mask",data.active),("actual",data.actual)]:
            np.testing.assert_array_equal(old[label],computed)
    assert len(data.train)==prior["splits"]["training_targets"] and data.scale==config["scale"]
    demand = pd.read_parquet(path,filters=[("hour","<",VAL_START)])
    folds = forward.plan_folds(demand,config["seq_len"])
    for (record,_,_,pred,_), previous in zip(folds,prev_folds["folds"],strict=True):
        assert all(record[k]==previous[k] for k in record)
        with np.load(OLD/"folds"/record["fold_id"]/"forward_index.npz",allow_pickle=False) as frozen:
            np.testing.assert_array_equal(frozen["positions"],pred)
    mask,links,mask_dir = prepare_mask(out,hours,grid,tuple(config["grid_shape"]),features_meta["event_sha256"])
    scopes=[("main","optimization",data.train,data.active),("main","checkpoint_selection",data.val,data.active),
            ("main","development_evaluation",data.val,data.active)]
    for record,tr,tail,pred,active in folds:
        scopes.extend((record["fold_id"],role,positions,active) for role,positions in
                      [("optimization",tr),("checkpoint_selection",tail),("forward_prediction",pred)])
    scopes_summary(scopes,mask,links,hours,mask_dir,features_meta["event_sha256"])
    write(out/"fit_plan.json",{
        "shape":config["grid_shape"],"grid":grid,"config":config,"main_active":int(data.active.sum()),
        "main_scale":data.scale,"main_fit_targets":len(data.train),"main_selection_targets":len(data.val),
        "folds":[item[0] for item in folds],"primary_metric":"pooled active cell-hour MAE on July–September development validation",
    })
    device = torch.device("cuda:0")
    print("Mask saved. Fitting main masked Stage 1",flush=True)
    main_model,main_result = fit_masked(out/"main",data,mask,config,device)
    del main_model
    records=[]
    for record,tr,tail,pred,active in folds:
        prefix=hours.searchsorted(pd.Timestamp(record["forecast_start"]))
        directory=out/"folds"/record["fold_id"]
        fold_data=ValidationData(data.grids[:prefix],hours[:prefix],tr,tail,active,record["scale"])
        print("Fitting masked",record["fold_id"],flush=True)
        model,result=fit_masked(directory,fold_data,mask,config,device)
        last=hours.searchsorted(pd.Timestamp(record["forecast_end_exclusive"]))
        loader=DataLoader(DemandSequences(data.grids[:last],pred,record["scale"],config["seq_len"]),
                          batch_size=config["val_batch_size"],shuffle=False,num_workers=config["num_workers"])
        start=perf_counter()
        forecast=predict(model,loader,device,record["scale"])
        assert np.isfinite(forecast).all() and (forecast>=0).all() and not forecast[:,~active].any()
        published=forward.export_fold(directory,record,pred,hours[pred],data.grids[pred].reshape(len(pred),-1),
                                      forecast,active,directory/"checkpoint.pt")
        entry={**record,**published,"checkpoint_selection":result,"forecast_seconds_including_export":perf_counter()-start}
        write(directory/"fold.json",entry)
        records.append(entry)
        del model
    provenance = [path,old_pred,STAGE1/"cnn_lstm_1000m.pt",STAGE1/"experiment.json",OLD/"forward_folds.json",
                  OLD/"run_corrections.py",OLD/"build_forward_folds.py",core.CSV_EVENTS,
                  WORKSPACE/"repo/src/model.py",WORKSPACE/"repo/src/demand.py",Path(__file__).resolve(),
                  HERE/"mask_loss.py",HERE/"test_masked_loss.py",mask_dir/"event_exposure.npz"]
    write(out/"forward_folds.json",{
        "grid_id":forward.GRID_ID,"grid":grid,"shape":config["grid_shape"],"source_commit":commit,"folds":records,
        "provenance":{str(p.relative_to(WORKSPACE)):digest(p) for p in provenance},
        "environment":forward.environment(),
    })


if __name__=="__main__":
    main()
