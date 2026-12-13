"""Train the post-event adapter on top of a frozen baseline and score it on the validation quarter, for one city and
grid size. The event-flag baseline is scored on the same cell-hours for comparison.

Run from this folder (in Colab: see README.md):
    python train_adapter.py --city chicago --cell 1000

Model selection uses only the training period. Each adapter is trained on targets before April 2024. The number of
epochs is chosen on April-June 2024. The adapter is then refit on the whole training period for that many epochs.
Validation (July-September 2024) is scored once at the end.

The one-time final test, after the design is frozen, also scores October-December 2024 with the same trained
models. It needs the data folder that includes the test quarter:
    python train_adapter.py --data data_test --city chicago --cell 1000 --final-test --out outputs/final_test/chicago_1000
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "m1cw"), str(HERE)]

import numpy as np
import pandas as pd
import torch

from features import CALENDAR
from src.demand import DAY, SEQ_LEN, VAL_START, WEEK
from adapter import data as D
from adapter import report
from adapter.cities import CELLS, CITIES, EXPECTED, label
from adapter.metrics import score, seed_bootstrap
from adapter.model import EventAdapter, activate, combine, frozen_parts, load_baseline

END_OF_DATA = pd.Timestamp("2025-01-01")
PREDICTIONS = {"val": "post_event_predictions_validation.csv.gz", "test": "post_event_predictions_test.csv.gz"}


def paths(root, city, cell):
    city_dir, grid_dir = Path(root) / city, Path(root) / city / label(cell)
    return {"events": city_dir / "events.csv", "llm": city_dir / "llm_panel_features.csv",
            "weather": city_dir / "weather.csv", "demand": grid_dir / "demand.npz",
            "baseline": grid_dir / "baseline.pt", "flag": grid_dir / "flag.pt",
            "fixture_baseline": grid_dir / "fixture_baseline.npz", "fixture_flag": grid_dir / "fixture_flag.npz"}


def demand_inputs(grids, positions, scale):
    """The baseline's demand input for each target position: 6 recent hours x (that hour, a day and a week earlier)."""
    steps = np.asarray(positions)[:, None] + np.arange(-SEQ_LEN, 0)
    x = np.stack([grids[steps], grids[steps - DAY], grids[steps - WEEK]], axis=2)
    return torch.from_numpy(x / scale).float()


def external_for(external, positions):
    steps = np.asarray(positions)[:, None] + np.arange(-SEQ_LEN, 0)
    return torch.from_numpy(external[steps]).float()


@torch.no_grad()
def run_frozen(model, activation, grids, external, positions, scale, device, flag=None, crop=None, batch=32):
    """For the target positions: the baseline's hidden state and head output before its activation, both on the
    crop (if a crop is given), and its forecast (normalised) on the full grid, on the CPU. `flag` (hours, cells) is
    the event mask, for the event-flag baseline."""
    hidden, z, forecast = [], [], []
    for i in range(0, len(positions), batch):
        p = positions[i:i + batch]
        x, e = demand_inputs(grids, p, scale).to(device), external_for(external, p).to(device)
        f = None if flag is None else torch.from_numpy(flag[p]).to(device)
        h, zz = frozen_parts(model, x, e, f)
        out = activate(zz, activation) * model.mask
        if activation == "relu" and flag is None:  # M1-CW's own forward pass (ReLU, no flag) must agree
            assert torch.allclose(out, model(x, e), atol=1e-6), "hidden-state path differs from the baseline"
        if crop is not None:
            hidden.append(crop(h))
            z.append(crop(zz))
        forecast.append(out.cpu())
    return (torch.cat(hidden) if crop is not None else None, torch.cat(z) if crop is not None else None,
            torch.cat(forecast))


def subset(split, keep):
    """The target hours of a split where `keep` is True."""
    idx = np.flatnonzero(keep)
    out = {}
    for k, v in split.items():
        if k in ("active", "activation"):
            out[k] = v
        elif torch.is_tensor(v):
            out[k] = v[torch.from_numpy(idx).to(v.device)]
        else:
            out[k] = v[idx]
    return out


def masked_loss(pred, target, weight):
    return ((pred - target) ** 2 * weight).sum() / weight.sum().clamp_min(1.0)


def new_adapter(channels, args, seed, device):
    torch.manual_seed(seed)
    return EventAdapter(64, len(channels), args.width).to(device)


def forward(model, data, idx, channels):
    return combine(data["z"][idx], model(data["hidden"][idx], data["x"][idx][:, channels]), data["w"][idx],
                   data["active"], data["activation"])


def train_epoch(model, opt, data, channels, batch, gen):
    model.train()
    n = len(data["y"])
    order = torch.randperm(n, generator=gen)
    total = 0.0
    for i in range(0, n, batch):
        b = order[i:i + batch].to(data["y"].device)
        loss = masked_loss(forward(model, data, b, channels), data["y"][b], data["w"][b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item() * len(b)
    return total / n


def fit_adapter(fit, holdout, full, channels, args, seed, device, log):
    """Choose the number of epochs on the holdout block, then refit on the whole training period."""
    model = new_adapter(channels, args, seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    gen = torch.Generator().manual_seed(seed)
    base = best = evaluate_loss(model, holdout, channels)  # epoch 0: the untrained adapter is the baseline
    best_epoch, history = 0, [{"epoch": 0, "train_mse": float("nan"), "holdout_mse": best}]
    for epoch in range(1, args.epochs + 1):
        train_mse = train_epoch(model, opt, fit, channels, args.batch, gen)
        holdout_mse = evaluate_loss(model, holdout, channels)
        if not np.isfinite(holdout_mse):
            raise FloatingPointError(f"holdout loss is {holdout_mse} at epoch {epoch}; lower --lr")
        history.append({"epoch": epoch, "train_mse": train_mse, "holdout_mse": holdout_mse})
        if holdout_mse < best - 1e-12:
            best, best_epoch = holdout_mse, epoch
        elif epoch - best_epoch >= args.patience:
            break

    model = new_adapter(channels, args, seed, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(best_epoch):
        train_epoch(model, opt, full, channels, args.batch, gen)
    log(f"    seed {seed}: {best_epoch} epochs (holdout MSE {best:.3e} vs baseline {base:.3e}, "
        f"{100 * (best / base - 1):+.1f}%), refit on the whole training period")
    return model, pd.DataFrame(history), {"best_epoch": best_epoch, "holdout_mse": best, "holdout_mse_baseline": base}


@torch.no_grad()
def evaluate_loss(model, split, channels, batch=256):
    model.eval()
    num = den = 0.0
    for i in range(0, len(split["y"]), batch):
        s = slice(i, i + batch)
        pred = forward(model, split, s, channels)
        num += (((pred - split["y"][s]) ** 2) * split["w"][s]).sum().item()
        den += split["w"][s].sum().item()
    return num / max(den, 1.0)


@torch.no_grad()
def predict(model, split, channels, batch=256):
    model.eval()
    return torch.cat([forward(model, split, slice(i, i + batch), channels) for i in range(0, len(split["y"]), batch)])


def parse_seeds(text):
    """'0-19' or '0,1,2'."""
    if "-" in text:
        lo, hi = map(int, text.split("-"))
        return list(range(lo, hi + 1))
    return [int(s) for s in text.split(",")]


def evaluation_set(part, positions, hours, grids, ev, crop, models, external, mask, scale, device):
    """One row per post-event cell-hour of an evaluation split, and both baselines' forecasts for all its hours."""
    (base, base_act), (flag, flag_act) = models
    full = run_frozen(base, base_act, grids, external, positions, scale, device)[2][:, 0].numpy() * scale
    full_flag = run_frozen(flag, flag_act, grids, external, positions, scale, device, flag=mask)[2][:, 0].numpy() * scale
    i, r, c = np.nonzero(part["w"][:, 0].cpu().numpy().astype(bool))
    cell = crop.full_cell(r, c)
    rr, cc = np.divmod(cell, grids.shape[2])
    ev_rows = ev.iloc[part["owner"][i, r, c]]
    target_hours = hours[part["pos"][i]]
    full_index = {p: k for k, p in enumerate(positions)}
    k_full = np.array([full_index[p] for p in part["pos"][i]])
    rows = pd.DataFrame({
        "target_hour": target_hours, "cell": cell,
        "event": ev_rows["event_id"].to_numpy(), "date": ev_rows["start_time"].dt.normalize().to_numpy(),
        "venue_name": ev_rows["venue"].to_numpy(), "league": ev_rows["subcategory"].to_numpy(),
        "phase": np.floor((target_hours + pd.Timedelta(minutes=30) - pd.DatetimeIndex(ev_rows["expected_end_time"]))
                          / pd.Timedelta(hours=1)).astype(int),
        "actual": grids[part["pos"][i], rr, cc],
        "baseline": activate(part["z"][:, 0], base_act).cpu().numpy()[i, r, c] * scale,
        "flag": full_flag[k_full, rr, cc]})
    assert np.allclose(rows["baseline"], full[k_full, rr, cc], atol=1e-3)
    return {"part": part, "rows": rows, "idx": (i, r, c), "full_rc": (rr, cc), "k_full": k_full, "full": full,
            "full_flag": full_flag, "actual": grids[positions], "scores": []}


def full_grid_score(es, forecast, act):
    """Scores on every active cell-hour of the split; outside the window the forecast is the baseline's."""
    full = es["full"].copy()
    rr, cc = es["full_rc"]
    full[es["k_full"], rr, cc] = forecast
    return score(es["actual"][:, act].ravel(), full[:, act].ravel())


def describe(name, split):
    w = split["w"][:, 0].cpu().numpy().astype(bool)
    return {f"{name}_hours": int(len(split["pos"])), f"{name}_cell_hours": int(w.sum()),
            f"{name}_events": int(len(np.unique(split["owner"][w])))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=HERE / "data")
    ap.add_argument("--city", choices=list(CITIES), required=True)
    ap.add_argument("--cell", type=int, choices=CELLS, required=True, help="grid size in metres")
    ap.add_argument("--out", type=Path, help="default: outputs/<city>_<cell>")
    ap.add_argument("--variants", default="llm", help="comma list of: timing, venue, llm")
    ap.add_argument("--seeds", default="0-19", help="a range such as 0-19, or a comma list")
    ap.add_argument("--epochs", type=int, default=300, help="most epochs when choosing the number of epochs")
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--holdout-start", default="2024-04-01", help="training targets from here on choose the epochs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="build and check all inputs, then stop before training")
    ap.add_argument("--final-test", action="store_true",
                    help="also score the reserved October-December 2024 test quarter (once, after the design is frozen)")
    args = ap.parse_args()
    city, cell = args.city, args.cell
    out = args.out or HERE / "outputs" / f"{city}_{cell}"
    channel_sets = D.variants(city)
    variants = args.variants.split(",")
    seeds = parse_seeds(args.seeds)
    assert set(variants) <= set(channel_sets), variants
    assert not set(variants) & set(report.META + report.BASELINES), "a variant name would overwrite a row column"
    holdout_start = pd.Timestamp(args.holdout_start)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    log_file = open(out / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    t0 = time.time()
    p = paths(args.data, city, cell)
    expected = EXPECTED[(city, cell)]
    log(f"{city}, {cell} m grid; device: {device}"
        f"{' (' + torch.cuda.get_device_name(device) + ')' if device.type == 'cuda' else ''}")

    # --- the two frozen baselines -----------------------------------------------------------------------------------
    base, meta, base_act, base_flagged = load_baseline(p["baseline"], device)
    flag, flag_meta, flag_act, flag_flagged = load_baseline(p["flag"], device)
    assert not base_flagged and flag_flagged, "expected the masked baseline and the event-flag baseline"
    assert len(meta["features"]) == len(CALENDAR) + 4 and flag_meta["features"][:-1] == meta["features"]
    geometry = ("shape", "origin_lat", "origin_lng", "dlat", "dlng")
    assert all(meta["grid"][k] == flag_meta["grid"][k] for k in geometry), "the two baselines use different grids"
    for key in ("active_cell_ids", "weather_scaler"):
        assert meta[key] == flag_meta[key], f"the two baselines differ in {key}"
    assert base_act == flag_act and meta["target_transform"]["scale"] == flag_meta["target_transform"]["scale"]
    scale = float(meta["target_transform"]["scale"])
    grid = D.Grid(meta["grid"])
    log(f"baselines: {base_act} output, grid {grid.shape[0]} x {grid.shape[1]}, scale {scale:g}")

    # --- demand and splits -------------------------------------------------------------------------------------------
    # Normal runs refuse the reserved October-December 2024 test quarter; --final-test scores it once.
    hours, grids = D.load_demand(p["demand"], grid.shape, allow_test=args.final_test)
    split = D.splits(hours)
    active = np.zeros(grid.n, bool)
    active[meta["active_cell_ids"]] = True
    act = active.reshape(grid.shape)
    assert np.array_equal(grids[split["train"]].reshape(len(split["train"]), -1).sum(0) > 0, active), \
        "active cells differ from the baseline's training data"
    assert grids[hours < VAL_START].max() == scale, "demand grid does not match the baseline's training data"
    assert hours[split["train"]].min() < holdout_start <= hours[split["train"]].max() < hours[split["val"]].min()
    if args.final_test:
        assert hours.max() == pd.Timestamp("2024-12-31 23:00") and len(split["test"]), "the final test needs Oct-Dec 2024"
        eval_names = ["val", "test"]
        log("FINAL TEST: the October-December 2024 quarter is scored once, with the recipe fixed on validation")
    else:
        assert split["val"].size and not len(split["test"]), "validation must exist and test must be empty"
        eval_names = ["val"]
    external, raw_weather = D.external_inputs(city, hours, p["weather"], meta["weather_scaler"])
    log(f"demand: {len(hours)} hours to {hours.max()}, targets: "
        + ", ".join(f"{k} {len(split[k])}" for k in ["train"] + eval_names))

    # --- events, the mask the baselines were trained with, and the post-event window ------------------------------
    ev = D.load_events(city, grid, p["events"], p["llm"], until=END_OF_DATA if args.final_test else D.TEST_START)
    mask = D.exposure_mask(hours, ev, grid)
    masked = int(mask[split["train"]][:, active].sum())
    assert masked == expected["masked_entries"], f"rebuilt mask has {masked} entries, expected {expected['masked_entries']}"
    crop = D.Crop(grid, np.concatenate(ev["cells"].to_list()))
    log(f"events: {len(ev)} point-venue events ({int(ev['repeat_start'].sum())} repeated starts get no post-event "
        f"window); rebuilt mask matches the baselines' training ({masked} masked training entries); adapter works on "
        f"the {crop.shape[0]} x {crop.shape[1]} cells around the venues")

    active_t = crop(torch.from_numpy(act).float().to(device))[None, None]
    splits, info = {}, {"city": city, "cell_m": cell, "activation": base_act, "masked_training_entries": masked,
                        "final_test": args.final_test, "crop": [crop.r0, crop.r1, crop.c0, crop.c1]}
    for name in ["train"] + eval_names:
        pos, x, window, owner = D.post_event_inputs(city, hours, ev, split[name], crop)
        w = window & crop(act)
        assert crop(mask[pos].reshape(len(pos), *grid.shape))[w].all(), "a post-event cell-hour is outside the mask"
        steps = pos[:, None] + np.arange(-SEQ_LEN, 0)
        missing = np.isnan(raw_weather[np.unique(steps)]).mean()
        assert missing < 0.05, f"{name}: {missing:.1%} of weather inputs fall back to the median"
        hidden, z, _ = run_frozen(base, base_act, grids, external, pos, scale, device, crop=crop)
        splits[name] = {"pos": pos, "hidden": hidden, "z": z, "x": torch.from_numpy(x).to(device),
                        "w": torch.from_numpy(w[:, None]).float().to(device), "owner": owner,
                        "y": torch.from_numpy(crop(grids[pos])[:, None] / scale).float().to(device),
                        "active": active_t, "activation": base_act}
        info[f"{name}_weather_fallback"] = float(missing)
        # the baseline never fitted these cell-hours in any period, so its error there should be similar in all
        info[f"{name}_baseline_post_event_MAE"] = float(np.abs(activate(z[:, 0], base_act).cpu().numpy()[w] * scale
                                                               - crop(grids[pos])[w]).mean())
    log("baseline MAE on post-event cell-hours: "
        + ", ".join(f"{k} {info[k + '_baseline_post_event_MAE']:.3f}" for k in ["train"] + eval_names))
    in_holdout = hours[splits["train"]["pos"]] >= holdout_start
    fit_part, holdout_part = subset(splits["train"], ~in_holdout), subset(splits["train"], in_holdout)
    parts = [("fit", fit_part), ("holdout", holdout_part)] + [(k, splits[k]) for k in ["train"] + eval_names]
    for name, part in parts:
        info.update(describe(name, part))
        log(f"{name}: {info[name + '_hours']} hours with post-event cells, {info[name + '_cell_hours']} post-event "
            f"cell-hours, {info[name + '_events']} events")

    # both baselines' forecasts for every hour of each evaluation split (full-grid scores), and the post-event rows
    models = ((base, base_act), (flag, flag_act))
    evals = {k: evaluation_set(splits[k], split[k], hours, grids, ev, crop, models, external, mask, scale, device)
             for k in eval_names}
    for k, es in evals.items():
        info[f"baseline_{k}_MAE_all_active"] = float(np.abs(es["full"] - es["actual"])[:, act].mean())
        info[f"flag_{k}_MAE_all_active"] = float(np.abs(es["full_flag"] - es["actual"])[:, act].mean())
    for model in ("baseline", "flag"):
        got, want = info[f"{model}_val_MAE_all_active"], expected[f"{model}_val_mae"]
        log(f"{model} validation MAE on all active cell-hours: {got:.4f} (baseline release: {want:.4f})")
        assert abs(got - want) < 2e-3, f"{model} forecasts do not reproduce the release"
    if args.final_test:
        log(f"baseline / flag test MAE on all active cell-hours: {info['baseline_test_MAE_all_active']:.3f} / "
            f"{info['flag_test_MAE_all_active']:.3f}")
    D.save_json(out / "run_info.json", {**info, "args": vars(args), "channels": channel_sets})
    if args.dry_run:
        log(f"dry run finished in {time.time() - t0:.0f}s")
        log_file.close()
        return

    # --- train each variant and seed (validation and test only score the trained models) ------------------------
    fits, histories = [], []
    (out / "adapters").mkdir(exist_ok=True)
    for variant in variants:
        channels = [channel_sets["llm"].index(n) for n in channel_sets[variant]]
        log(f"variant {variant}: {len(channels)} event inputs")
        for seed in seeds:
            model, history, chosen = fit_adapter(fit_part, holdout_part, splits["train"], channels, args, seed,
                                                 device, log)
            histories.append(history.assign(variant=variant, seed=seed))
            fits.append({"variant": variant, "seed": seed, **chosen})
            torch.save({"state_dict": model.state_dict(), "variant": variant, "channels": channel_sets[variant],
                        "seed": seed, "width": args.width, "city": city, "cell_m": cell, "crop": info["crop"],
                        **chosen}, out / "adapters" / f"{variant}_seed{seed}.pt")
            name = f"{variant}/seed{seed}"
            for es in evals.values():
                i, r, c = es["idx"]
                es["rows"][name] = predict(model, es["part"], channels)[:, 0].cpu().numpy()[i, r, c] * scale
                es["scores"].append({"forecast": name, **full_grid_score(es, es["rows"][name].to_numpy(), act)})
        seed_cols = [f"{variant}/seed{s}" for s in seeds]
        for es in evals.values():
            es["rows"][variant] = es["rows"][seed_cols].mean(axis=1)  # seed-averaged forecast
            es["scores"].append({"forecast": variant, **full_grid_score(es, es["rows"][variant].to_numpy(), act)})
        for ref in report.BASELINES:
            c = seed_bootstrap(evals["val"]["rows"], [ref], seed_cols)
            log(f"  validation post-event MAE change vs {ref}, one adapter: {c['delta_MAE']:+.3f} "
                f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]")

    fits = pd.DataFrame(fits)
    fits.to_csv(out / "epoch_selection.csv", index=False)
    pd.concat(histories).to_csv(out / "training_history.csv", index=False)
    epochs = fits.groupby("variant")[["best_epoch", "holdout_mse", "holdout_mse_baseline"]].agg(["mean", "std"])

    # --- outputs per evaluation split -------------------------------------------------------------------------------
    where = f"{city}, {cell} m grid"
    titles = {"val": f"{where}, validation (July-September 2024)",
              "test": f"{where}, TEST (October-December 2024), scored once"}
    for k, es in evals.items():
        prefix = "" if k == "val" else "test_"
        rows = es["rows"]
        es["scores"][:0] = [{"forecast": "baseline", **score(es["actual"][:, act].ravel(), es["full"][:, act].ravel())},
                            {"forecast": "flag", **score(es["actual"][:, act].ravel(), es["full_flag"][:, act].ravel())}]
        scores = pd.DataFrame(es["scores"])
        table, comparisons, text = report.summary(rows, variants, seeds, titles[k])
        table.to_csv(out / f"{prefix}post_event_scores.csv", index=False)
        comparisons.to_csv(out / f"{prefix}post_event_contrasts.csv", index=False)
        scores.to_csv(out / f"{prefix}full_grid_scores.csv", index=False)
        rows.to_csv(out / PREDICTIONS[k], index=False)
        with open(out / f"{prefix}summary.md", "w") as f:
            f.write(text + "\n")
            f.write("## All active cell-hours (seed-averaged forecasts)\n\n```\n"
                    + scores.set_index("forecast").loc[report.BASELINES + variants, ["MAE", "RMSE"]].round(4).to_string()
                    + "\n```\n\n")
            f.write("## Epochs chosen on April-June 2024, and the holdout loss there (mean and sd over seeds)\n\n```\n"
                    + epochs.reindex(variants).to_string() + "\n```\n")
        log((out / f"{prefix}summary.md").read_text())
    log(f"finished in {time.time() - t0:.0f}s")
    log_file.close()


if __name__ == "__main__":
    main()
