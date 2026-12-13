"""Fit the two Stage 2 boosters on masked forward residuals and compare complete systems."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
STAGE2 = WORKSPACE / "outputs/nyc_stage2"
OLD = STAGE2 / "residual_correction_001"
HGB = STAGE2 / "nonlinear_event_correction_001"
ABL = STAGE2 / "event_capacity_ablation_001"
DIAG = STAGE2 / "event_analysis_001"
SPATIAL = WORKSPACE / "outputs/nyc_stage1/spatial_resolution_001"
sys.dont_write_bytecode = True
sys.path.insert(0,str(HGB))
import run_nonlinear as old_hgb

core = old_hgb.core
compare = old_hgb.compare
digest = core.digest
write = core.write_json
VARIANTS = ("baseline","calendar","structured","gated")


def read(path):
    return json.loads(path.read_text())


def training_sample(out, masked, historical, features):
    fresh,_ = core.load_training_folds(out,masked)
    original,_ = core.load_training_folds(OLD,historical)
    provenance = old_hgb.verify_forward("1000m",out,masked,fresh)
    path = HGB/"1000m/sampling_keys.npz"
    prior_proof = read(ABL/"sampling_provenance.json")
    assert digest(path)==prior_proof["sample_keys_sha256"]
    proof,blocks=[],[]
    with np.load(path,allow_pickle=False) as saved:
        for i, ((fold,hours,active,base,actual), (ref_id,ref_hours,ref_active,ref_base,ref_actual)) in enumerate(zip(fresh,original,strict=True)):
            assert fold==ref_id
            for x,y in ((hours,ref_hours),(active,ref_active),(actual,ref_actual)):
                np.testing.assert_array_equal(x,y)
            design,exposed,cover = old_hgb.design(hours,active,base,features)
            ix,w,rec = old_hgb.sample_rows(exposed,"1000m",i)
            np.testing.assert_array_equal(ix,saved[f"{fold}_active_row"])
            np.testing.assert_array_equal(w,saved[f"{fold}_inverse_probability_weight"])
            residual=(actual-base)[ix]
            old_residual=(actual-ref_base)[ix]
            assert not np.array_equal(residual,old_residual)
            h = hashlib.sha256(residual.tobytes()).hexdigest()
            assert hashlib.sha256(old_residual.tobytes()).hexdigest()==prior_proof["folds"][fold]["ordered_target_sha256"]
            ids=np.flatnonzero(active)
            row_hash=hashlib.sha256(np.column_stack((hours.asi8[ix//len(ids)],ids[ix%len(ids)])).tobytes()).hexdigest()
            assert row_hash==prior_proof["folds"][fold]["ordered_hour_cell_key_sha256"]
            proof.append({"fold":fold,**rec,**cover,"sample_row_keys_sha256":row_hash,
                          "masked_targets_sha256":h,"unmasked_targets_sha256":prior_proof["folds"][fold]["ordered_target_sha256"],
                          "different_sampled_residual_values":int((residual!=old_residual).sum())})
            blocks.append(dict(x=design[ix],residual=residual,weights=w))
    x,y,w=old_hgb.joined_sample(blocks)
    weight_hash=hashlib.sha256(w.tobytes()).hexdigest()
    assert weight_hash==prior_proof["normalised_weight_sha256"]
    return x,y,w,proof,weight_hash,provenance


def fit_corrections(out, params, models_a, x,y,w,proof,weight_hash):
    folder=out/"correction"
    folder.mkdir(exist_ok=False)
    models,result={},{}
    for variant,count in (("calendar",old_hgb.WIDTH),("structured",x.shape[1])):
        assert models_a[variant].get_params()==params
        model=HistGradientBoostingRegressor(**params)
        start=perf_counter()
        model.fit(x[:,:count],y,sample_weight=w)
        fit_time=perf_counter()-start
        artifact=folder/f"hgb_{variant}.joblib"
        joblib.dump(model,artifact,compress=3)
        models[variant]=joblib.load(artifact)
        np.testing.assert_array_equal(model.predict(x[:256,:count]),models[variant].predict(x[:256,:count]))
        result[variant]={"parameters":params,"feature_names":(old_hgb.FEATURES+old_hgb.EVENTS)[:count],
                         "sha256":digest(artifact),"fit_seconds":fit_time}
    write(folder/"model_provenance.json",{
        "models":result,"sampled_forward_rows":len(y),"folds":proof,"normalised_weight_sha256":weight_hash,
        "training_support":"identical fold-active rows, event-key sampling and weights as A; labels and forecast features from B",
        "fixed_settings":"refit on all three unchanged forward samples, no selection or search at Stage 2",
    })
    return models,result


def forecasts(hours, actual, baseline, active, exposure, features, models):
    x,mark,_ = old_hgb.design(hours,active,baseline[:,active].ravel(),features)
    np.testing.assert_array_equal(mark,exposure[:,active].ravel())
    start=perf_counter()
    c=models["calendar"].predict(x[:,:old_hgb.WIDTH])
    c_time=perf_counter()-start
    start=perf_counter()
    s=models["structured"].predict(x)
    s_time=perf_counter()-start
    result={"baseline":baseline}
    for key,delta in [("calendar",c),("structured",s),("gated",np.where(mark,s-c,0.))]:
        grid=baseline.copy()
        grid[:,active]=np.maximum(0,baseline[:,active].ravel()+delta).reshape(len(hours),-1)
        assert np.isfinite(grid).all() and (grid>=0).all()
        np.testing.assert_array_equal(grid[:,~active],baseline[:,~active])
        result[key]=grid
    np.testing.assert_array_equal(result["gated"][~exposure],baseline[~exposure])
    return result,{"baseline":0.,"calendar":c_time,"structured":s_time,"gated":c_time+s_time}


def score_system(system, actual, preds, active, exposed, shared):
    obs = np.broadcast_to(active,actual.shape)
    result=[]
    for variant,p in preds.items():
        for label,mask in [("overall",obs),("event_exposed",obs & exposed),("outside_event",obs & ~exposed),
                           ("shared_union_exposed",obs & shared),("outside_shared_union",obs & ~shared)]:
            result.append({"system":system,"variant":variant,"subset":label,"observations":int(mask.sum()),
                           "units":"departures per active 1,000 m cell-hour",**core.score(actual[mask],p[mask])})
        result.append({"system":system,"variant":variant,"subset":"citywide_totals","observations":len(actual),
                       "units":"departures per hour summed over the active footprint",
                       **core.score(actual[:,active].sum(1,dtype=np.float64),p[:,active].sum(1,dtype=np.float64))})
    return result


def matched(hours, obs, actual, forecasts_by_system):
    i,j=hours.get_indexer(obs.target_hour),obs.cell_id.to_numpy()
    assert (i>=0).all()
    np.testing.assert_array_equal(obs.actual,actual[i,j])
    np.testing.assert_array_equal(obs.prediction,forecasts_by_system["A"]["baseline"][i,j])
    metrics,profile,event_stats=[],[],[]
    for system,preds in forecasts_by_system.items():
        reference=obs.assign(prediction=preds["baseline"][i,j])
        archive_names={"uncorrected" if k=="baseline" else k:v for k,v in preds.items()}
        a,b=compare.local_rows("1000m","1000m",reference,hours,actual,archive_names)
        metrics.extend({**x,"system":system} for x in a)
        profile.extend(x.assign(system=system) for x in b)
        for variant,p in preds.items():
            e=obs.actual.to_numpy()-p[i,j]
            stats=obs[["event_id","event_start","kind","venue"]].assign(AE=np.abs(e),SE=e**2,bias=e).groupby(
                ["event_id","event_start","kind","venue"],sort=True).mean().reset_index()
            event_stats.append(stats.assign(system=system,variant=variant))
    frame=pd.DataFrame(metrics).rename(columns={"model":"variant"})
    frame=frame.drop(columns=["evaluation_grid","forecast_resolution"])
    frame["variant"]=frame.variant.replace({"uncorrected":"baseline"})
    profiles=pd.concat(profile,ignore_index=True)
    profiles["model"]=profiles.model.replace({"uncorrected":"baseline"})
    return frame,profiles,pd.concat(event_stats,ignore_index=True)


def paired_interval(table,weight,subset,variant):
    weeks = table.groupby("week",sort=True).sum(numeric_only=True)
    n=len(weeks)
    # Both systems always use the same sampled week indices.
    picks=np.random.default_rng(1517).integers(0,n,size=(2000,n))
    draws=weeks.iloc[picks.ravel()].to_numpy().reshape(2000,n,-1).sum(axis=1)
    total=pd.DataFrame(draws,columns=weeks.columns)
    results=[]
    for metric in ("MAE","RMSE","bias"):
        suffix = "AE" if metric=="MAE" else ("SE" if metric=="RMSE" else "bias")
        transform=np.sqrt if metric=="RMSE" else lambda value:value
        diff=transform(total[f"B_{suffix}"]/total[weight])-transform(total[f"A_{suffix}"]/total[weight])
        sums=weeks.sum()
        effect=transform(sums[f"B_{suffix}"]/sums[weight])-transform(sums[f"A_{suffix}"]/sums[weight])
        results.append({"subset":subset,"variant":variant,"metric":metric,"B_minus_A":float(effect),
                        "lower_95":float(diff.quantile(.025)),"upper_95":float(diff.quantile(.975)),
                        "week_blocks":n,"draws":2000,"seed":1517})
    return results


def paired_uncertainty(hours,actual,active,exposure,all_preds,event_stats):
    out=[]
    hour_weeks=hours.to_period("W-SUN").astype(str)
    for variant in VARIANTS:
        for label,mask in [("overall",np.broadcast_to(active,actual.shape)),
                           ("outside_event",active & ~exposure)]:
            frame=pd.DataFrame({"week":hour_weeks,"weight":mask.sum(1)})
            for system,preds in all_preds.items():
                error=(actual-preds[variant]).astype(np.float64)
                frame[f"{system}_AE"]=(np.abs(error)*mask).sum(1)
                frame[f"{system}_SE"]=(error**2*mask).sum(1)
                frame[f"{system}_bias"]=(error*mask).sum(1)
            out.extend(paired_interval(frame,"weight",label,variant))
        for role,df in event_stats[event_stats.variant.eq(variant)].groupby("kind"):
            e=df.pivot(index=["event_id","event_start"],columns="system",values=["AE","SE","bias"])
            assert len(e)==56
            e.columns=[f"{sys}_{metric}" for metric,sys in e.columns]
            e=e.reset_index().assign(week=lambda x:x.event_start.dt.to_period("W-SUN").astype(str),weight=1)
            out.extend(paired_interval(e,"weight","matched_"+role,variant))
    return pd.DataFrame(out)


def store_differences(out, overall, localized):
    for frame,name,keys in [(overall,"score_differences",["variant","subset"]),
                            (localized,"matched_differences",["variant","group_type","group","window"])]:
        metrics=["MAE","RMSE","bias"]
        groups=[frame[frame.system.eq(label)].set_index(keys) for label in ("A","B")]
        fields = ["observations","units"] if name=="score_differences" else ["cases","windows","cell_hours"]
        pd.testing.assert_frame_equal(groups[0][fields],groups[1][fields])
        dual=pd.concat([g[metrics].add_prefix(s+"_") for s,g in zip(("A","B"),groups)],axis=1)
        diff=groups[1][metrics].subtract(groups[0][metrics]).add_prefix("B_minus_A_")
        groups[0][fields].join(dual).join(diff).reset_index().to_csv(out/f"{name}.csv",index=False)


def cost_tables(out, historical, masked, b_result, timings, prior_main):
    rows=[]
    for sys,fit in [("A",prior_main["runtime"]),("B",b_result)]:
        rows.append({"system":sys,"component":"main CNN–LSTM","device":"GPU",
                     "fit_seconds":fit["train_and_epoch_validation_seconds"],"peak_bytes":fit["peak_training_gpu_allocated_bytes"]})
    for sys,doc in [("A",historical),("B",masked)]:
        for fold in doc["folds"]:
            cost=fold["checkpoint_selection"]
            rows.append({"system":sys,"component":fold["fold_id"]+" forward CNN–LSTM","device":"GPU",
                         "fit_seconds":cost["train_and_epoch_validation_seconds"],"peak_bytes":cost["peak_training_gpu_allocated_bytes"]})
    cal_a=read(ABL/"metadata.json")
    cfg_a=read(HGB/"1000m/model_config.json")
    cfg_b=read(out/"correction/model_provenance.json")["models"]
    for sys, by in [("A",{"calendar":cal_a,"structured":cfg_a["structured"]}),("B",cfg_b)]:
        for variant, item in by.items():
            rows.append({"system":sys,"component":variant+" HGB refit","device":"CPU","fit_seconds":item["fit_seconds"],
                         "peak_bytes":None})
    pd.DataFrame(rows).to_csv(out/"training_cost.csv",index=False)
    gpu = {"A":prior_main["runtime"]["validation_inference_seconds"],"B":b_result["selection_inference_seconds"]}
    pd.DataFrame([{"system":sys,"variant":v,"stage1_saved_inference_seconds":gpu[sys],"stage2_predict_seconds":t}
                  for sys,by in timings.items() for v,t in by.items()]).to_csv(out/"inference_cost.csv",index=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE)
    out=parser.parse_args().output.resolve()
    if not out.is_relative_to(WORKSPACE/"outputs/nyc_stage1") or (out/"correction").exists():
        parser.error("Choose a completed fresh masked Stage 1 run")
    masked=read(out/"forward_folds.json")
    historical=read(OLD/"forward_folds.json")
    prior_main=read(SPATIAL/"experiment.json")
    ref=read(ABL/"metadata.json")
    n=read(HGB/"1000m/model_config.json")
    assert masked["source_commit"]==historical["source_commit"]==ref["git_commit"]
    assert ref["environment"]["scikit_learn"]==sklearn.__version__
    for rel,h in masked["provenance"].items():
        assert digest(WORKSPACE/rel)==h
    freeze_a={"calendar":ABL/"hgb_calendar_31.joblib","structured":HGB/"1000m/hgb_structured.joblib"}
    for k,h in [("calendar",ref["calendar_model_sha256"]),("structured",n["structured"]["sha256"])]:
        assert digest(freeze_a[k])==h
    models_a={k:joblib.load(p) for k,p in freeze_a.items()}
    params=ref["parameters"]
    assert params==HistGradientBoostingRegressor(**old_hgb.COMMON_PARAMS,max_leaf_nodes=31,l2_regularization=1).get_params()
    features=pd.read_parquet(out/"mask/event_features_heuristic.parquet")
    assert not features.duplicated(["target_hour","cell_id"]).any() and features.latest_known_by.le(features.target_hour).all()
    assert pd.read_parquet(out/"mask/event_features_strict.parquet").empty
    x,y,w,proof,weight_hash,source_paths=training_sample(out,masked,historical,features)
    models_b,fit=fit_corrections(out,params,models_a,x,y,w,proof,weight_hash)
    del x,y,w
    print("Fitted both masked-residual boosters. Scoring fixed development validation.",flush=True)

    old=SPATIAL/"validation_common_grid.npz"
    new=out/"main/validation_predictions.npz"
    mask_file=out/"mask/event_exposure.npz"
    comparison=STAGE2/"residual_correction_comparison_001/common_validation_predictions.npz"
    obs_path=DIAG/"primary_cell_hour_errors.parquet"
    with np.load(old,allow_pickle=False) as a,np.load(new,allow_pickle=False) as b,np.load(
        mask_file,allow_pickle=False) as mask,np.load(comparison,allow_pickle=False) as cmp:
        actual,active,hours=a["actual"],a["active_mask"],pd.DatetimeIndex(a["hours"])
        assert hours[0]==core.VAL_START and hours[-1]==core.TEST_START-core.HOUR and len(hours)==2208 and active.sum()==247
        for key in ("hours","positions","active_mask","actual"):
            np.testing.assert_array_equal(a[key],b[key])
        for key in ("hours","active_mask","actual"):np.testing.assert_array_equal(a[key],cmp[key])
        exposure=mask["exposed"][a["positions"]] & active
        np.testing.assert_array_equal(mask["hours"][a["positions"]],hours)
        np.testing.assert_array_equal(exposure,cmp["exposure_1000m"])
        shared=cmp["exposure_union"]
        A,t_a=forecasts(hours,actual,a["pred_1000m"],active,exposure,features,models_a)
        B,t_b=forecasts(hours,actual,b["predictions"],active,exposure,features,models_b)
    with np.load(ABL/"validation_predictions.npz",allow_pickle=False) as previous:
        for key,ap in [("uncorrected","baseline"),("calendar_31","calendar"),("structured_31","structured")]:
            np.testing.assert_array_equal(previous[key],A[ap])
    result=read(out/"main/result.json")
    assert digest(out/"main/checkpoint.pt")==result["checkpoint_sha256"]
    all_preds={"A":A,"B":B}
    np.savez_compressed(out/"validation_predictions.npz",hours=hours.to_numpy(),actual=actual,active_mask=active,
                        native_exposure=exposure,shared_exposure=shared,
                        **{f"{sys}_{v}":values for sys,components in all_preds.items() for v,values in components.items()})
    obs=pd.read_parquet(obs_path,filters=[("model","==","1000m_direct")])
    assert obs.event_id.nunique()==56 and obs.kind.value_counts().to_dict()=={"control":3567,"event":1631}
    control=obs[obs.kind.eq("control")]
    i,j=hours.get_indexer(control.target_hour),control.cell_id.to_numpy()
    assert (i>=0).all() and not exposure[i,j].any()
    for preds in all_preds.values():
        np.testing.assert_array_equal(preds["gated"][i,j],preds["baseline"][i,j])
    overall=pd.DataFrame([row for sys,p in all_preds.items() for row in score_system(sys,actual,p,active,exposure,shared)])
    local,profile,event_stats=matched(hours,obs,actual,all_preds)
    overall.to_csv(out/"validation_metrics.csv",index=False)
    local.to_csv(out/"matched_venue_metrics.csv",index=False)
    profile.to_csv(out/"signed_event_profiles.csv",index=False)
    event_stats.to_parquet(out/"matched_event_components.parquet",index=False)
    paired_uncertainty(hours,actual,active,exposure,all_preds,event_stats).to_csv(out/"paired_week_intervals.csv",index=False)
    store_differences(out,overall,local)
    cost_tables(out,historical,masked,result,{"A":t_a,"B":t_b},prior_main)
    paths=[*source_paths,*freeze_a.values(),ABL/"metadata.json",ABL/"validation_predictions.npz",ABL/"sampling_provenance.json",
           HGB/"1000m/sampling_keys.npz",HGB/"1000m/model_config.json",old,new,mask_file,comparison,obs_path,
           out/"mask/event_features_heuristic.parquet",Path(__file__).resolve()]
    write(out/"experiment.json",{
        "created_utc":datetime.now(timezone.utc).isoformat(),"git_commit":masked["source_commit"],
        "event_sha256":ref["event_sha256"],"system_A":"unmasked CNN–LSTM with fixed 31-leaf ablation models",
        "system_B":"target-loss-masked CNN–LSTM and new fixed 31-leaf boosters",
        "gate":"max(0, baseline + exposed*(raw structured adjustment - raw calendar adjustment))",
        "primary_metric":"pooled active cell-hour MAE","validation":{"hours":len(hours),"active_cells":int(active.sum()),
            "first":str(hours[0]),"last":str(hours[-1]),"native_exposed":int(exposure.sum()),"union_exposed":int(shared.sum()),
            "matched_events":56,"matched_controls":123},
        "hashes":{str(p.resolve().relative_to(WORKSPACE)):digest(p) for p in paths},
        "paired_uncertainty":"B minus A, paired 2,000 Monday–Sunday week blocks. Matched groups use event-start weeks; pooled groups use target-hour weeks.",
        "environment":{"python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__,
                       "joblib":joblib.__version__,"openmp_threads":6,"blas_threads":4},
        "checks":["chronological fold provenance verified","same sample keys and weights","masked residual hashes differ",
                  "original A forecasts reproduced","same target hours/actuals/active support","finite and nonnegative",
                  "gates bitwise identical outside exposure and on controls","no October–December forecasts"],
    })
    print(overall.query("subset == 'overall'").to_string(index=False))
    print(local.query("group_type == 'all'")[["system","variant","window","MAE","RMSE","bias"]].to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=6,user_api="openmp"),threadpool_limits(limits=4,user_api="blas"):
        main()
