"""Validate the existing long-cap reference and fit only its three forward folds."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
REF = ROOT / "outputs/nyc_stage1/event_masked_pipeline_001"
PRIOR = ROOT / "outputs/nyc_team_handoff/final_verification_001"
CANONICAL = PRIOR / "convergence"
sys.dont_write_bytecode = True
sys.path.insert(0, str(REF))

from run_pipeline import read
from train_masked import (STAGE1, TEST_START, VAL_START, DemandSequences, ValidationData, build_model,
                          core, digest, fit_masked, forward, load_data, predict, prepare_mask, scopes_summary, write)


def replay(out, data, config, state, env):
    protocol = read(PRIOR/"convergence_protocol.json")
    result = read(CANONICAL/"result.json")
    ref_cfg = read(CANONICAL/"config.json")
    assert all(config[k] == v for k,v in protocol["config"].items() if k != "loss")
    assert {**config,"loss":ref_cfg["loss"]} == protocol["config"]
    assert result["best_epoch"] == 32 and result["epochs_run"] == 37 and result["patience_met"]
    assert tuple(data.shape) == (29,16) and ref_cfg["seed"] == 0 and data.scale == ref_cfg["scale"] == 787
    np.testing.assert_array_equal(np.flatnonzero(data.active),ref_cfg["active_cell_ids"])
    prefix = hashlib.sha256(data.times.asi8.tobytes())
    prefix.update(data.grids.tobytes())
    assert prefix.hexdigest() == protocol["data_prefix_sha256"]
    for name, known in protocol["inputs_sha256"].items():
        assert digest(ROOT/name) == known
    for key in ("torch","cuda","cudnn","gpu","driver","cudnn_benchmark","cudnn_deterministic",
                "cudnn_allow_tf32","matmul_allow_tf32"):
        assert env[key] == protocol["environment"][key], key
    assert digest(core.CSV_EVENTS) == state["event_sha256"]
    path = CANONICAL/"checkpoint.pt"
    assert digest(path) == result["checkpoint_sha256"]
    model = build_model(config,data)
    assert sum(p.numel() for p in model.parameters()) == 44_545
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    device = torch.device("cuda:0")
    model = model.to(device)
    loader = DataLoader(DemandSequences(data.grids,data.val,data.scale,config["seq_len"]),
                        batch_size=config["val_batch_size"],shuffle=False,num_workers=config["num_workers"])
    t0 = perf_counter()
    actual_prediction = predict(model,loader,device,data.scale)
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - t0
    with np.load(CANONICAL/"validation_predictions.npz",allow_pickle=False) as archived:
        for k,v in [("hours",data.validation_hours),("positions",data.val),("actual",data.actual),("active_mask",data.active)]:
            np.testing.assert_array_equal(archived[k],v)
        np.testing.assert_array_equal(archived["predictions"],actual_prediction)
    fresh = core.score(data.actual[:,data.active],actual_prediction[:,data.active])
    assert all(fresh[key] == result[key] for key in fresh)
    write(out/"reference_replay.json",{
        "checkpoint":str(path.relative_to(ROOT)), "config":str((CANONICAL/"config.json").relative_to(ROOT)),
        "history":str((CANONICAL/"history.csv").relative_to(ROOT)), "sha256":digest(path),
        "archived_validation_predictions":str((CANONICAL/"validation_predictions.npz").relative_to(ROOT)),
        "archived_validation_sha256":digest(CANONICAL/"validation_predictions.npz"), "max_abs_drift":0,
        "strict_reload":True, "exact_predictions":True, "parameters":44545, **fresh,
        "filtered_demand_prefix_sha256":prefix.hexdigest(),
        "historical_coarse_parquet_sha256":read(STAGE1/"experiment.json")["coarse_data_sha256"],
        "historical_coarse_parquet_sha256_note":"Revalidated the pre-test data prefix, using the previous full-file hash as a provenance identifier.",
        "event_sha256":state["event_sha256"],"mask_sha256":state["mask_sha256"],
        "best_epoch":result["best_epoch"],"seconds_inference":elapsed,
        "train_seconds_archived":result["train_and_epoch_validation_seconds"],
        "peak_gpu_bytes_archived":result["peak_training_gpu_allocated_bytes"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE)
    out = parser.parse_args().output.resolve()
    assert out.is_relative_to(ROOT/"outputs/nyc_stage1") and not (out/"folds").exists()
    out.mkdir(parents=True,exist_ok=True)
    git = ["git","--no-optional-locks","-C",str(ROOT/"repo")]
    assert not subprocess.check_output(git+["status","--porcelain"],text=True).strip()
    commit = subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()
    assert commit == read(PRIOR/"verification.json")["repo_commit"]
    env = forward.environment()
    base = read(REF/"fit_plan.json")
    config = {**base["config"],"epoch_cap":50}
    data = load_data(STAGE1/"hourly_demand_1000m.parquet",config,config["seq_len"])
    hours=data.times
    assert hours[-1] < TEST_START

    state = read(REF/"mask/metadata.json")
    replay(out,data,config,state,env)
    print("Existing 50-cap reference strictly reloaded and replayed bitwise.",flush=True)
    proof = subprocess.check_output([sys.executable,"-B",str(REF/"test_masked_loss.py")],text=True)
    (out/"synthetic_mask_test.txt").write_text(proof)
    mask,links,mask_dir = prepare_mask(out,hours,base["grid"],tuple(base["shape"]),state["event_sha256"])
    with np.load(REF/"mask/event_exposure.npz",allow_pickle=False) as archived:
        np.testing.assert_array_equal(archived["hours"],hours)
        np.testing.assert_array_equal(archived["exposed"],mask)
    assert int(mask[data.train][:,data.active].sum()) == 11755

    prefix = int(hours.searchsorted(VAL_START))
    raw = data.grids[:prefix].reshape(prefix,-1)
    folds = forward.plan_folds(pd.DataFrame(raw,index=hours[:prefix]),config["seq_len"])
    archived = read(REF/"forward_folds.json")
    scopes=[("main","optimization",data.train,data.active),("main","checkpoint_selection",data.val,data.active),
            ("main","development_evaluation",data.val,data.active)]
    for (record,tr,tail,pred,active), old in zip(folds,archived["folds"],strict=True):
        assert all(old[k]==v for k,v in record.items())
        assert hours[tr[-1]] < hours[tail[0]] <= hours[tail[-1]] < hours[pred[0]] <= hours[pred[-1]] < VAL_START
        with np.load(REF/"folds"/record["fold_id"]/"forward_index.npz",allow_pickle=False) as original:
            np.testing.assert_array_equal(original["positions"],pred)
            np.testing.assert_array_equal(original["active_mask"],active)
        scopes.extend((record["fold_id"],role,indices,active) for role,indices in
                      [("optimization",tr),("checkpoint_selection",tail),("forward_prediction",pred)])
    scopes_summary(scopes,mask,links,hours,mask_dir,state["event_sha256"])
    pd.testing.assert_frame_equal(pd.read_csv(mask_dir/"mask_counts.csv"),pd.read_csv(REF/"mask/mask_counts.csv"))
    write(out/"fit_plan.json",{**base,"config":config,"reference":str(CANONICAL.relative_to(ROOT)),
                              "cutoff":"data read with hour < 2024-10-01","heldout_opened":False})
    paths=[Path(__file__),ROOT/"repo/src/model.py",ROOT/"repo/src/demand.py",ROOT/"tools/nyc_cnn_lstm_training.py",
           REF/"train_masked.py",REF/"mask_loss.py",REF/"test_masked_loss.py",Path(forward.__file__),
           Path(core.__file__),core.CSV_EVENTS,CANONICAL/"checkpoint.pt",CANONICAL/"config.json",
           CANONICAL/"validation_predictions.npz",mask_dir/"event_exposure.npz",mask_dir/"mask_counts.csv"]
    provenance={str(p.resolve().relative_to(ROOT)):digest(p) for p in paths}
    device=torch.device("cuda:0")
    records=[]
    for record,tr,tail,pred,active in folds:
        prefix = int(hours.searchsorted(pd.Timestamp(record["forecast_start"])))
        directory = out/"folds"/record["fold_id"]
        fold_data = ValidationData(data.grids[:prefix],hours[:prefix],tr,tail,active,record["scale"])
        print("Fitting",record["fold_id"],flush=True)
        model,result = fit_masked(directory,fold_data,mask,config,device)
        last = int(hours.searchsorted(pd.Timestamp(record["forecast_end_exclusive"])))
        loader = DataLoader(DemandSequences(data.grids[:last],pred,record["scale"],config["seq_len"]),
                            batch_size=config["val_batch_size"],shuffle=False,num_workers=config["num_workers"])
        t0=perf_counter()
        forecast=predict(model,loader,device,record["scale"])
        seconds=perf_counter()-t0
        assert np.isfinite(forecast).all() and (forecast>=0).all() and not forecast[:,~active].any()
        saved=forward.export_fold(directory,record,pred,hours[pred],data.grids[pred].reshape(len(pred),-1),
                                  forecast,active,directory/"checkpoint.pt")
        item={**record,**saved,"checkpoint_selection":result,"forward_inference_seconds":seconds,
              "config_sha256":digest(directory/"config.json"),"history_sha256":digest(directory/"history.csv"),
              "masks_excluded":int(mask[tr][:,active].sum())}
        write(directory/"fold.json",item)
        records.append(item)
        del model
    write(out/"forward_folds.json",{"grid_id":forward.GRID_ID,"grid":base["grid"],"shape":base["shape"],
                                  "source_commit":commit,"folds":records,"provenance":provenance,"environment":env})


if __name__=="__main__":
    main()
