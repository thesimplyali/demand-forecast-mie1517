"""Build the longer-trained residual dataset and compare the three complete systems."""

import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from train_forward import CANONICAL, HERE, PRIOR, REF, ROOT

sys.path.insert(0,str(PRIOR/"scripts"))
from analyze_saved import (CITY_UNITS, CELL_UNITS, METRICS, VARIANTS, archive_verify, components, matched_components,
                           matched_data, matched_slices, metrics, paired_blocks, read_validation, score_rows, week)
from run_pipeline import ABL, HGB, core, digest, forecasts, old_hgb, read, write

FEATURES = old_hgb.FEATURES + old_hgb.EVENTS
PAIRS = tuple(("C",a,"C",b) for a,b in (("baseline","calendar"),("calendar","structured"),("baseline","structured")))
PAIRS += tuple(("B",v,"C",v) for v in VARIANTS) + (("A","structured","C","structured"),
                                                    ("A","calendar","C","calendar"))


def byte_hash(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def export_table(path, data):
    with path.open("x") as f:
        pd.DataFrame(data).to_csv(f,index=False)


def days_schema(table):
    entries = {
        "target_hour":("Fold forward target timestamp, local NYC time","Forecast origin equals this hour boundary"),
        "cell_id":("Row-major 1,000 m cell identifier","Fixed grid"),
        "fold":("Chronological fit and selection journal key","Known by forecast origin"),
        "actual":("Observed departures in the target cell-hour","Training response provenance; unavailable as predictor"),
        "residual":("Actual minus frozen forward forecast","Training response; unavailable as predictor"),
        "sampled":("Included in archived weighted sample","Training only; schedule exposure and random draw"),
        "sample_weight":("Inverse sampling probability divided by sample mean weight; 0 if excluded","Training only"),
        "local_hour":("NYC clock hour (0–23)","Known at origin"),
        "day_of_week":("Weekday (Monday=0)","Known at origin"),
        "weekend":("Saturday or Sunday","Known at origin"),
        "month_sin":("Sine of 2π × (month−1)/12","Known at origin"),
        "month_cos":("Cosine of 2π × (month−1)/12","Known at origin"),
        "stage1_forecast":("Frozen CNN–LSTM forward forecast in departures","Inputs end by t−1; fold selection precedes target"),
        "near_event":("Any mapped eligible point event","Heuristic schedule cutoff known_by ≤ origin"),
        "event_count":("Number of contributing event IDs","Heuristic schedule cutoff"),
        "nearest_distance_km":("Spherical distance from cell center to nearest eligible anchor","Schedule coordinates"),
        "hours_since_start":("Target-hour start minus nearest event's scheduled start","Schedule time"),
        "hours_since_expected_end":("Target-hour start minus nearest event's expected end","Published duration or category approximation"),
        "expected_end_uncertain":("Any expected end in the union uses a nonpublished basis","Heuristic schedule metadata"),
        "strict_schedule_verified":("Strict availability eligibility, all zero in archive","Dated field-level schedule verification required"),
    }
    for label in ("before","during","after"):
        entries[f"window_{label}"]=(f"Target-hour midpoint falls in any eligible {label} phase","Scheduled start and expected end")
    for label in core.CATEGORIES:
        entries[f"category_{label}"]=(f"Any contributing event tagged {label}","Catalog category")
    return [{"name":field.name,"dtype":str(field.type),"source":entries[field.name][0],"availability":entries[field.name][1],
             "role":"shared predictor" if field.name in old_hgb.FEATURES else
             "event predictor" if field.name in old_hgb.EVENTS else "training metadata or response"} for field in table.schema]


def training_data(out, features):
    new = read(out/"forward_folds.json")
    previous = read(REF/"forward_folds.json")
    for p,h in new["provenance"].items():
        assert digest(ROOT/p)==h
    latest, stitch = core.load_training_folds(out,new)
    old,_ = core.load_training_folds(REF,previous)
    assert stitch[-1] < core.VAL_START and len(stitch)==6538
    path=HGB/"1000m/sampling_keys.npz"
    assert digest(path)==read(ABL/"sampling_provenance.json")["sample_keys_sha256"]
    prior = read(REF/"correction/model_provenance.json")
    frames, samples, residual_comparison, proof = [], [], [], []
    with np.load(path,allow_pickle=False) as frozen:
        for i,(f,g) in enumerate(zip(latest,old,strict=True)):
            label, clock, active, base, actual = f
            assert label==g[0]
            for b,c in zip(f[1:3]+f[4:],g[1:3]+g[4:],strict=True):
                np.testing.assert_array_equal(b,c)
            x,exposed,_ = old_hgb.design(clock,active,base,features)
            x_old,exposed_old,_ = old_hgb.design(clock,active,g[3],features)
            np.testing.assert_array_equal(x[:,:old_hgb.WIDTH-1],x_old[:,:old_hgb.WIDTH-1])
            np.testing.assert_array_equal(x[:,old_hgb.WIDTH:],x_old[:,old_hgb.WIDTH:])
            np.testing.assert_array_equal(exposed,exposed_old)
            assert not x[~exposed,old_hgb.WIDTH:].any()
            ix,w,rec = old_hgb.sample_rows(exposed,"1000m",i)
            np.testing.assert_array_equal(ix,frozen[f"{label}_active_row"])
            np.testing.assert_array_equal(w,frozen[f"{label}_inverse_probability_weight"])
            times = clock.repeat(int(active.sum()))
            cells = np.tile(np.flatnonzero(active).astype(np.int16),len(clock))
            hashes = byte_hash(np.column_stack((times.asi8[ix],cells[ix])))
            assert hashes==prior["folds"][i]["sample_row_keys_sha256"]
            residual=actual-base
            before=actual-g[3]
            assert byte_hash(before[ix])==prior["folds"][i]["masked_targets_sha256"]
            assert byte_hash(residual[ix]) != byte_hash(before[ix])
            samples.append(dict(x=x[ix],residual=residual[ix],weights=w))
            proof.append({"fold":label,**rec,"row_keys_sha256":hashes,
                          "old_labels_sha256":byte_hash(before[ix]),"new_labels_sha256":byte_hash(residual[ix]),
                          "changed_sampled_labels":int(np.count_nonzero(residual[ix]!=before[ix]))})
            frames.append((label,times,cells,x,actual,residual,ix))
            for sys,err in (("B",before),("C",residual)):
                for subset,values in (("all_active",err),("event_exposed",err[exposed]),("outside_event",err[~exposed])):
                    residual_comparison.append({"fold":label,"system":sys,"subset":subset,"observations":len(values),
                        **metrics(values),"absolute_error_p95":np.quantile(abs(values),.95),"absolute_error_p99":np.quantile(abs(values),.99)})
    x,y,w=old_hgb.joined_sample(samples)
    assert len(y)==366070 and sum(item["sample_exposed"] for item in proof)==6070
    assert byte_hash(w)==prior["normalised_weight_sha256"]
    dest=out/"stage2"
    dest.mkdir(exist_ok=False)
    target=dest/"forward_features.parquet"
    cursor=0
    writer=None
    try:
        for label,times,cells,full,actual,residual,ix in frames:
            sampled=np.zeros(len(residual),dtype=bool)
            sampled[ix]=True
            weights=np.zeros(len(residual),dtype=np.float64)
            weights[ix]=w[cursor:cursor+len(ix)]
            cursor+=len(ix)
            columns={"target_hour":times,"cell_id":cells,"fold":np.repeat(label,len(residual)),
                     "actual":actual,"residual":residual,"sampled":sampled,"sample_weight":weights}
            columns.update({name: full[:,i] for i,name in enumerate(FEATURES)})
            table=pa.table(columns)
            if writer is None:
                writer=pq.ParquetWriter(target,table.schema,compression="zstd")
                write(dest/"feature_schema.json",{"fields":days_schema(table),"grid":"29 x 16, row-major",
                    "event_policy":"1 km spherical distance or containing cell, midpoint in [start−2h, expected end+3h), known_by <= target hour, union",
                    "nonexposed_event_columns":"zero filled","sample":"all exposed plus 120,000 unexposed per fold, frozen seeded rows"})
            writer.write_table(table,row_group_size=120_000)
    finally:
        if writer is not None:
            writer.close()
    assert cursor==len(y)
    stored=pd.read_parquet(target,filters=[("sampled","==",True)])
    np.testing.assert_array_equal(stored[FEATURES].to_numpy(),x)
    np.testing.assert_array_equal(stored.residual,y)
    np.testing.assert_array_equal(stored.sample_weight,w)
    assert not stored.duplicated(["target_hour","cell_id"]).any() and stored.target_hour.max()<core.VAL_START
    export_table(out/"forward_residual_distributions.csv",residual_comparison)
    write(dest/"dataset_provenance.json",{"file_sha256":digest(target),"active_rows":pq.ParquetFile(target).metadata.num_rows,
        "sample_rows":len(y),"sample_exposed":6070,"folds":proof,"sample_matrix_sha256":byte_hash(x),
        "sample_residual_sha256":byte_hash(y),"sample_weight_sha256":byte_hash(w),"sampling_source_sha256":digest(path),
        "last_forward_target":str(stitch[-1]),"trained_from_validated_export":True})
    return stored


def fit(out, sample):
    dest=out/"stage2"
    params=read(ABL/"metadata.json")["parameters"]
    assert params==HistGradientBoostingRegressor(**old_hgb.COMMON_PARAMS,max_leaf_nodes=31,l2_regularization=1).get_params()
    y,w=sample.residual.to_numpy(),sample.sample_weight.to_numpy()
    result,models,usage={},{},[]
    for tag,names in (("calendar",old_hgb.FEATURES),("structured",FEATURES)):
        x=sample[names].to_numpy(dtype=np.float32)
        m=HistGradientBoostingRegressor(**params)
        started=perf_counter()
        m.fit(x,y,sample_weight=w)
        elapsed=perf_counter()-started
        assert m.n_iter_==100
        target=dest/f"hgb_{tag}.joblib"
        joblib.dump(m,target,compress=3)
        models[tag]=joblib.load(target)
        np.testing.assert_array_equal(m.predict(x[:512]),models[tag].predict(x[:512]))
        result[tag]={"sha256":digest(target),"bytes":target.stat().st_size,"fit_seconds":elapsed,
                     "features":names,"parameters":m.get_params(),"reloaded_exact":True}
        splits=np.concatenate([nodes[~nodes["is_leaf"].astype(bool)] for step in m._predictors for nodes in [step[0].nodes]])
        for i,name in enumerate(names):
            take=splits["feature_idx"]==i
            usage.append({"variant":tag,"feature":name,"event_feature":name in old_hgb.EVENTS,"split_count":int(take.sum()),
                          "fraction_of_gain":splits["gain"][take].sum(dtype=np.float64)/splits["gain"].sum(dtype=np.float64)})
    export_table(out/"fitted_feature_usage.csv",usage)
    write(dest/"models.json",{"models":result,"sklearn":sklearn.__version__,"openmp_threads":6,"blas_threads":4,
                              "row_count":len(y),"residual_sha256":byte_hash(y),"weight_sha256":byte_hash(w)})
    return models,result


def score_and_interval(hours, active, exposure, obs, ih, ic, errors):
    rows=pd.DataFrame([{"system":s,"variant":v,**row} for s,by in errors.items() for v,e in by.items()
                      for row in score_rows(hours,active,exposure,obs,ih,ic,e)])
    archive_verify(rows[rows.system.isin(("A","B"))])
    keys=["scope","group_type","group"]
    index=rows.set_index(["system","variant",*keys])
    cases,changes,intervals=[],[],[]
    def add(scope,kind,group,records):
        intervals.extend({**pair,"scope":scope,"group_type":kind,"group":group,**r} for r in records)

    for s,v,t,w in PAIRS:
        pair={"first_system":s,"first_variant":v,"second_system":t,"second_variant":w}
        a,b=[index.loc[(sys,var),:] for sys,var in ((s,v),(t,w))]
        assert a.index.equals(b.index) and a.observations.equals(b.observations)
        for key in a.index:
            aa,bb=a.loc[key],b.loc[key]
            for m in METRICS:
                changes.append({**pair,**dict(zip(keys,key,strict=True)),"metric":m,
                    "first":aa[m],"second":bb[m],"second_minus_first":bb[m]-aa[m],
                    "reduction_pct":100*(aa[m]-bb[m])/aa[m] if m!="bias" and aa[m]>0 else None,
                    "observations":aa.observations,"events":aa.events,"units":aa.units})
        e1,e2=errors[s][v],errors[t][w]
        for scope,which in (("overall",np.broadcast_to(active,exposure.shape)),("event_exposed",exposure),
                            ("outside_event",active & ~exposure)):
            n=which.sum(axis=1)
            keep=n>0
            series=[np.column_stack([(value*which).sum(axis=1) for value in components(e)]) for e in (e1,e2)]
            add(scope,"all","all",paired_blocks(series[0][keep],series[1][keep],week(hours[keep]),n[keep]))
        add("citywide_totals","all","all",paired_blocks(e1[:,active].sum(axis=1),e2[:,active].sum(axis=1),week(hours)))
        for scope,kind,group,keep in matched_slices(obs):
            m1,m2=[matched_components(obs,e[ih,ic],keep) for e in (e1,e2)]
            assert m1.index.equals(m2.index)
            groups=week(m1.index.get_level_values("event_start"))
            add(scope,kind,group,paired_blocks(m1.to_numpy(),m2.to_numpy(),groups,np.ones(len(m1))))
            if t==s=="C" and v=="calendar" and w=="structured" and scope=="matched_event":
                delta=m2.ae-m1.ae
                cases.append({"group_type":kind,"group":group,"cases":len(delta),"week_blocks":groups.nunique(),
                              "lower_event_MAE":int((delta<0).sum()),"higher_event_MAE":int((delta>0).sum()),
                              "ties":int((delta==0).sum()),"median_change":delta.median(),"mean_change":delta.mean()})
    change=pd.DataFrame(changes)
    ci=pd.DataFrame(intervals)
    on=[*pair,*keys,"metric"]
    combined=change.merge(ci[on+["second_minus_first","lower_95","upper_95","week_blocks","bootstrap_draws"]],
                          on=on,how="left",suffixes=("","_resampled"),validate="one_to_one")
    bounded=combined.second_minus_first_resampled.notna()
    np.testing.assert_allclose(combined.loc[bounded,"second_minus_first"],combined.loc[bounded,"second_minus_first_resampled"],
                               rtol=1e-10,atol=1e-10)
    return rows,combined.drop(columns="second_minus_first_resampled"),cases


def costs(out, model_meta, timings, forward):
    time=pd.read_csv(REF/"training_cost.csv").to_dict("records")
    main=read(out/"reference_replay.json")
    time.append({"system":"C","component":"main CNN–LSTM (reused)","device":"GPU","fit_seconds":main["train_seconds_archived"],
                 "peak_bytes":main["peak_gpu_bytes_archived"]})
    for f in forward["folds"]:
        v=f["checkpoint_selection"]
        time.append({"system":"C","component":f'{f["fold_id"]} forward CNN–LSTM',"device":"GPU",
                    "fit_seconds":v["train_and_epoch_validation_seconds"],"peak_bytes":v["peak_training_gpu_allocated_bytes"]})
    for tag,meta in model_meta.items():
        time.append({"system":"C","component":tag+" HGB refit","device":"CPU","fit_seconds":meta["fit_seconds"],"peak_bytes":None})
    export_table(out/"training_cost.csv",time)
    infer=pd.read_csv(REF/"inference_cost.csv").to_dict("records")
    infer.extend({"system":"C","variant":v,"stage1_saved_inference_seconds":main["seconds_inference"],
                  "stage2_predict_seconds":t} for v,t in timings.items())
    export_table(out/"inference_cost.csv",infer)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE)
    out=parser.parse_args().output.resolve()
    assert not (out/"stage2").exists() and not (out/"validation_predictions.npz").exists()
    features=pd.read_parquet(out/"mask/event_features_heuristic.parquet")
    assert features.target_hour.max()<core.TEST_START and features.latest_known_by.le(features.target_hour).all()
    assert not features.duplicated(["target_hour","cell_id"]).any() and pd.read_parquet(out/"mask/event_features_strict.parquet").empty
    sample=training_data(out,features)
    models,model_meta=fit(out,sample)
    print("Both matched boosters fitted on new forward errors.",flush=True)

    hours,actual,active,exposure,preds=read_validation()
    obs,ih,ic=matched_data(hours,actual,active,exposure)
    assert digest(CANONICAL/"validation_predictions.npz")==read(out/"reference_replay.json")["archived_validation_sha256"]
    with np.load(CANONICAL/"validation_predictions.npz",allow_pickle=False) as fresh, np.load(
            REF/"main/validation_predictions.npz",allow_pickle=False) as old, np.load(
            out/"mask/event_exposure.npz",allow_pickle=False) as mask:
        for k,value in (("actual",actual),("active_mask",active),("hours",hours),("positions",old["positions"])):
            np.testing.assert_array_equal(fresh[k],value)
        np.testing.assert_array_equal(mask["exposed"][fresh["positions"]]&active,exposure)
        preds["C"],timings=forecasts(hours,actual,fresh["predictions"],active,exposure,features,models)
    ctrl=obs.kind.eq("control").to_numpy()
    for by in preds.values():
        np.testing.assert_array_equal(by["gated"][~exposure],by["baseline"][~exposure])
        np.testing.assert_array_equal(by["gated"][ih[ctrl],ic[ctrl]],by["baseline"][ih[ctrl],ic[ctrl]])
    rows,changes,cases=score_and_interval(hours,active,exposure,obs,ih,ic,
        {s:{v:actual.astype(np.float64)-p for v,p in by.items()} for s,by in preds.items()})
    np.testing.assert_allclose(rows.query("system=='C' and variant=='baseline' and scope=='overall'")[["MAE","RMSE"]].iloc[0],
        [read(out/"reference_replay.json")[m] for m in ("MAE","RMSE")],rtol=1e-6)
    window_counts=obs.groupby(["event_id","shift_days"]).ngroups
    counts=[]
    for scope,kind,group,which in matched_slices(obs):
        group_rows=obs[which]
        counts.append({"scope":scope,"group_type":kind,"group":group,"windows":group_rows.groupby(["event_id","shift_days"]).ngroups,
                       "event_start_weeks":week(group_rows.event_start).nunique()})
    assert window_counts==179
    rows=rows.merge(pd.DataFrame(counts),on=["scope","group_type","group"],how="left",validate="many_to_one")
    export_table(out/"validation_metrics.csv",rows)
    export_table(out/"contrasts.csv",changes)
    export_table(out/"event_consistency.csv",cases)
    costs(out,model_meta,timings,read(out/"forward_folds.json"))
    np.savez_compressed(out/"validation_predictions.npz",hours=hours.to_numpy(),actual=actual,active_mask=active,native_exposure=exposure,
                        **{f"{s}_{v}":p for s,by in preds.items() for v,p in by.items()})
    targets=[REF/"validation_predictions.npz",out/"reference_replay.json",out/"forward_folds.json",out/"stage2/dataset_provenance.json",
             out/"stage2/models.json",Path(__file__),out/"mask/event_features_heuristic.parquet",ABL/"metadata.json"]
    write(out/"experiment.json",{"system_labels":{"A":"Original unmasked","B":"Archived 25-cap masked","C":"Canonical longer-trained masked"},
        "target_split":"2024Q3 development only","first":str(hours[0]),"last":str(hours[-1]),"hours":len(hours),
        "active_cells":int(active.sum()),"native_exposure":int(exposure.sum()),"matched_event_cases":56,
        "matched_control_windows":123,"matched_cell_hours":[1631,3567],"heldout_opened":False,
        "input_hashes":{str(p.relative_to(ROOT)):digest(p) for p in targets},
        "bootstrap":"Paired percentile 95%, 10,000 draws seed 1517; event-start weeks for matched rows; target weeks for pooled rows.",
        "bias":"actual minus prediction","gate":"max(0, baseline + (raw structured - raw calendar) * exposure)",
        "no_booster_for_gate":True,"source":"Forward targets end June 2024 and are strictly beyond their checkpoint selection tails."})
    print(rows.query("system=='C' and group_type=='all' and scope in ['overall','matched_event','citywide_totals']")
          .round(4).to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=6,user_api="openmp"),threadpool_limits(limits=4,user_api="blas"):
        main()
