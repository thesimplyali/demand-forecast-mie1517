"""Independently reload all new models and validate the saved development results."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader

from fit_and_compare import (CANONICAL, FEATURES, HERE, PRIOR, REF, ROOT, byte_hash, core, digest, forecasts,
                             matched_data, old_hgb, read, read_validation, score_and_interval, write)
from train_forward import STAGE1, TEST_START, VAL_START, DemandSequences, ValidationData, build_model, load_data, predict


def verify_folds(out, plan, meta, data):
    mask_path=out/"mask/event_exposure.npz"
    with np.load(mask_path,allow_pickle=False) as file:
        np.testing.assert_array_equal(file["hours"],data.times)
        exposure=file["exposed"]
    archived=(REF/"synthetic_mask_test.txt").read_text()
    assert (out/"synthetic_mask_test.txt").read_text() == archived
    fit=pd.read_csv(out/"mask/mask_counts.csv").set_index(["fit","role"])
    active=data.active; hours=data.times
    assert exposure[data.train][:,active].sum()==11755 and len(data.train)*active.sum()==3185559
    assert fit.loc[("main","development_evaluation")].excluded_from_loss == 0
    device=torch.device("cuda:0")
    for item in meta["folds"]:
        name=item["fold_id"]
        folder=out/"folds"/name
        params=read(folder/"config.json")
        assert params["epoch_cap"]==50 and digest(folder/"config.json")==item["config_sha256"]
        opt,stop,end=[pd.Timestamp(item[k]) for k in ("parameter_end_exclusive","forecast_start","forecast_end_exclusive")]
        eligible = data.train
        e=hours[eligible]
        tr,sel,forward=[eligible[k] for k in (e<opt,(e>=opt)&(e<stop),(e>=stop)&(e<end))]
        assert tr[-1]<sel[0]<=sel[-1]<forward[0]<=forward[-1] and hours[forward[-1]]<VAL_START
        a=data.grids[tr].sum(axis=0).reshape(-1)>0
        assert params["scale"]==float(data.grids[hours<opt].max())==item["scale"]
        np.testing.assert_array_equal(np.flatnonzero(a),item["active_cell_ids"])
        cut=int(hours.searchsorted(stop))
        d=ValidationData(data.grids[:cut],hours[:cut],tr,sel,a,item["scale"])
        model=build_model(params,d)
        checkpoint=folder/"checkpoint.pt"
        assert digest(checkpoint)==item["checkpoint_sha256"]
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
        model=model.to(device)
        with np.load(folder/"forward_index.npz",allow_pickle=False) as source:
            np.testing.assert_array_equal(source["positions"],forward)
            np.testing.assert_array_equal(source["active_mask"],a)
            np.testing.assert_array_equal(source["hours"],hours[forward])
        with np.load(folder/"validation_predictions.npz",allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["positions"],sel)
            np.testing.assert_array_equal(saved["actual"],data.grids[sel].reshape(len(sel),-1))
        ds=DemandSequences(data.grids[:hours.searchsorted(end)],forward,item["scale"],params["seq_len"])
        loader=DataLoader(ds,batch_size=params["val_batch_size"],shuffle=False,num_workers=params["num_workers"])
        pred=predict(model,loader,device,item["scale"])
        df=pd.read_parquet(folder/"forward_residuals.parquet",
                           columns=["target_hour","cell_id","active","actual","stage1_prediction","residual"])
        np.testing.assert_array_equal(df.stage1_prediction,pred.ravel())
        np.testing.assert_array_equal(df.actual,data.grids[forward].ravel())
        np.testing.assert_array_equal(df.residual,df.actual-df.stage1_prediction)
        assert not df.duplicated(["target_hour","cell_id"]).any()
        assert digest(folder/"forward_residuals.parquet")==item["forward_residuals_sha256"]
        for role,ix in (("optimization",tr),("checkpoint_selection",sel),("forward_prediction",forward)):
            row=fit.loc[(name,role)]
            n=int(exposure[ix][:,a].sum())
            assert row.active_cell_hours == len(ix)*a.sum() and row.exposed_active_cell_hours==n
            assert row.excluded_from_loss==(n if role=="optimization" else 0)
        record=item["checkpoint_selection"]
        grad=record["gradient_check"]
        assert record["prediction_reload_exact"] and grad["finite"] and grad["nonzero_excluded_output_gradients"]==0
        assert grad["nonzero_included_output_gradients"]>0
        h=pd.read_csv(folder/"history.csv")
        assert len(h)==record["epochs_run"]<=50 and h.loc[h.val_loss.idxmin(),"epoch"]==record["best_epoch"]
        assert h.participating_cell_hours.eq(len(tr)*a.sum()-item["masks_excluded"]).all()
        assert record["train_and_epoch_validation_seconds"]>0 and record["peak_training_gpu_allocated_bytes"]>0
        del model
    return len(meta["folds"])


def verify_boosters(out, features):
    stage=out/"stage2"
    source=stage/"forward_features.parquet"
    dataset=read(stage/"dataset_provenance.json")
    model_record=read(stage/"models.json")
    assert digest(source)==dataset["file_sha256"]
    assert dataset["active_rows"]==1573353 and dataset["sample_rows"]==model_record["row_count"]==366070
    train=pd.read_parquet(source,filters=[("sampled","==",True)])
    assert not train.duplicated(["target_hour","cell_id"]).any()
    assert (train.target_hour<VAL_START).all() and (train.sample_weight>0).all()
    np.testing.assert_array_equal(train.actual-train.stage1_forecast,train.residual)
    assert byte_hash(train.residual.to_numpy())==model_record["residual_sha256"]==dataset["sample_residual_sha256"]
    assert byte_hash(train.sample_weight.to_numpy())==model_record["weight_sha256"]==dataset["sample_weight_sha256"]
    assert train.near_event.ne(0).sum()==6070 and train.strict_schedule_verified.eq(0).all()
    event=features.set_index(["target_hour","cell_id"]).reindex(pd.MultiIndex.from_frame(train[["target_hour","cell_id"]]))
    np.testing.assert_array_equal(event[core.EVENT_FEATURES].fillna(0).to_numpy(dtype=np.float32),
                                  train[core.EVENT_FEATURES].to_numpy(dtype=np.float32))
    for item in dataset["folds"]:
        subset=train[train.fold==item["fold"]]
        key=np.column_stack((subset.target_hour.array.asi8,subset.cell_id))
        assert byte_hash(key)==item["row_keys_sha256"]
        assert byte_hash(subset.residual.to_numpy())==item["new_labels_sha256"]!=item["old_labels_sha256"]
    loaded={}
    for name,value in model_record["models"].items():
        path=stage/f"hgb_{name}.joblib"
        assert digest(path)==value["sha256"] and value["reloaded_exact"]
        loaded[name]=joblib.load(path)
        assert loaded[name].get_params()==value["parameters"]
    assert loaded["calendar"].get_params()==loaded["structured"].get_params()
    assert loaded["calendar"].n_features_in_==old_hgb.WIDTH and loaded["structured"].n_features_in_==len(FEATURES)
    return loaded,dataset


def verify_scores(out, features, boosters):
    hours,actual,active,exposure,predictions=read_validation()
    rows,ih,ic=matched_data(hours,actual,active,exposure)
    align=["aligned_event_hour","cell_id","phase"]
    for (event,days),control in rows[rows.kind.eq("control")].groupby(["event_id","shift_days"]):
        truth=rows[rows.kind.eq("event") & rows.event_id.eq(event)]
        assert control.target_hour.eq(control.aligned_event_hour+pd.Timedelta(days=days)).all()
        pd.testing.assert_frame_equal(control[align].sort_values(align).reset_index(drop=True),
                                      truth[align].sort_values(align).reset_index(drop=True))
    with np.load(CANONICAL/"validation_predictions.npz",allow_pickle=False) as file:
        predictions["C"],_=forecasts(hours,actual,file["predictions"],active,exposure,features,boosters)
    with np.load(out/"validation_predictions.npz",allow_pickle=False) as saved:
        for k,v in (("hours",hours),("actual",actual),("active_mask",active),("native_exposure",exposure)):
            np.testing.assert_array_equal(saved[k],v)
        for sys,by in predictions.items():
            np.testing.assert_array_equal(by["gated"][~exposure],by["baseline"][~exposure])
            for name,v in by.items():
                np.testing.assert_array_equal(saved[f"{sys}_{name}"],v)
    metrics,contrasts,_=score_and_interval(hours,active,exposure,rows,ih,ic,
        {s:{k:actual.astype(np.float64)-p for k,p in by.items()} for s,by in predictions.items()})
    for fresh,csv in ((metrics,"validation_metrics.csv"),(contrasts,"contrasts.csv")):
        archived=pd.read_csv(out/csv)[fresh.columns]
        pd.testing.assert_frame_equal(fresh,archived,check_dtype=False,rtol=1e-10,atol=1e-10)
    return len(metrics),len(contrasts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=HERE)
    out=p.parse_args().output.resolve()
    run=read(out/"experiment.json")
    info=read(out/"forward_folds.json")
    prep=read(out/"fit_plan.json")
    replay=read(out/"reference_replay.json")
    assert replay["exact_predictions"] and replay["best_epoch"]==32
    assert digest(ROOT/replay["checkpoint"])==replay["sha256"]
    for source,sha in (run["input_hashes"]|info["provenance"]).items():
        assert digest(ROOT/source)==sha
    data=load_data(STAGE1/"hourly_demand_1000m.parquet",prep["config"],prep["config"]["seq_len"])
    assert data.times[-1]<TEST_START
    assert not run["heldout_opened"] and not prep["heldout_opened"]
    features=pd.read_parquet(out/"mask/event_features_heuristic.parquet")
    expected=pd.read_parquet(REF/"mask/event_features_heuristic.parquet")
    pd.testing.assert_frame_equal(features,expected)
    assert features.latest_known_by.le(features.target_hour).all()
    count=verify_folds(out,prep,info,data)
    boosters,training=verify_boosters(out,features)
    scores,contrasts=verify_scores(out,features,boosters)
    write(out/"verification.json",{"status":"pass","reference_reused":True,"checked_folds":count,"strict_fold_forward_replay_exact":True,
        "verified_exclusions":11755,"sample_rows":training["sample_rows"],"active_forward_rows":training["active_rows"],
        "forecast_strategies_verified":12,"validation_score_rows":scores,"bootstrap_contrast_rows":contrasts,
        "matched_event_cases":run["matched_event_cases"],"matched_controls":run["matched_control_windows"],
        "checks":["fold-only normalization","mask and gradients","disjoint selection and forward timestamps",
                  "explicit event and calendar feature partition","exact residuals","matched capacity","identical sample weights",
                  "aligned control hours and cells","exact forecast reconstruction","non-exposed gate equality","paired intervals reproduced"],
        "heldout_opened":False,"last_scored_target":run["last"]})
    print(f"Verified {scores} scores, {contrasts} paired comparisons, and exact replay of all three forward checkpoints.",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=6,user_api="openmp"),threadpool_limits(limits=4,user_api="blas"):
        main()
