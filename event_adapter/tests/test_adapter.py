"""Checks that need no training. Run from the event_adapter folder:  python tests/test_adapter.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "m1cw"), str(HERE)]

import numpy as np
import pandas as pd
import torch

from adapter import data as D
from adapter.cities import CELLS, CITIES, EXPECTED, ONTARIO_HOLIDAYS
from adapter.metrics import cluster_bootstrap, seed_bootstrap
from adapter.model import EventAdapter, activate, combine, frozen_parts, load_baseline
from train_adapter import demand_inputs, external_for, paths, train_epoch

DATA = HERE / "data"


def test_bootstrap():
    rows = pd.DataFrame({"date": [1, 1, 2, 3], "actual": [10.0, 4, 6, 8], "a": [9.0, 4, 6, 8], "b": [10.0, 6, 6, 8]})
    r = cluster_bootstrap(rows, "a", "b", draws=500)
    assert np.isclose(r["delta_MAE"], (0 + 2 - 1) / 4) and r["clusters"] == 3 and r["ci_low"] <= r["ci_high"]
    assert cluster_bootstrap(rows, "a", "a")["delta_MAE"] == 0
    # with one column per side the seed bootstrap is the date bootstrap
    one = seed_bootstrap(rows, ["a"], ["b"], draws=500)
    assert np.isclose(one["delta_MAE"], r["delta_MAE"]) and np.isclose(one["ci_low"], r["ci_low"])
    # two seeds each: point = mean MAE(b seeds) - mean MAE(a seeds); seed pairs compared one by one
    rows = rows.assign(a2=rows["a"] + 1.0, b2=rows["actual"])  # a2 errors: 0,1,1,1 -> 0.75; b2 errors 0 -> 0
    two = seed_bootstrap(rows, ["a", "a2"], ["b", "b2"], draws=500)
    assert np.isclose(two["delta_MAE"], (0.5 + 0) / 2 - (0.25 + 0.75) / 2)
    assert np.isclose(two["share_of_seed_pairs_better"], 3 / 4)  # b (0.5) loses to a (0.25), beats a2; b2 beats both
    assert two["ci_low"] <= two["delta_MAE"] <= two["ci_high"]


def test_model_parts():
    """For a ReLU and a Softplus baseline: the untrained adapter returns the baseline exactly, cells outside the
    window are never changed, and only the adapter gets gradients."""
    for city in ("nyc", "chicago"):
        torch.manual_seed(0)
        base, meta, act, _ = load_baseline(paths(DATA, city, 1000)["baseline"])
        shape = tuple(meta["grid"]["shape"])
        x = torch.rand(2, 6, 3, *shape) * 0.05
        e = torch.randn(2, 6, len(meta["features"]))
        hidden, z = frozen_parts(base, x, e)
        assert hidden.shape == (2, 64, *shape) and z.shape == (2, 1, *shape)
        baseline = activate(z, act) * base.mask
        if act == "relu":
            assert torch.allclose(baseline, base(x, e), atol=1e-6)

        k = len(D.variants(city)["llm"])
        adapter = EventAdapter(64, k)
        events = torch.randn(2, k, *shape)
        window = (torch.rand(2, 1, *shape) > 0.9).float()
        assert torch.equal(combine(z, adapter(hidden, events), window, base.mask, act), baseline)
        for p in adapter.parameters():
            torch.nn.init.normal_(p)
        out = combine(z, adapter(hidden, events), window, base.mask, act)
        outside = (window == 0).expand_as(out)
        assert torch.equal(out[outside], baseline[outside])
        out.sum().backward()
        assert all(p.grad is not None for p in adapter.parameters())
        assert all(p.grad is None for p in base.parameters())

        # the training loop's batching, with an optimizer that never steps (no training)
        class NoStep:
            def zero_grad(self): pass
            def step(self): pass
        data = {"hidden": hidden.repeat(20, 1, 1, 1), "z": z.repeat(20, 1, 1, 1), "x": events.repeat(20, 1, 1, 1),
                "w": window.repeat(20, 1, 1, 1), "y": torch.rand(40, 1, *shape), "active": base.mask,
                "activation": act}
        before = [p.clone() for p in adapter.parameters()]
        mse = train_epoch(adapter, NoStep(), data, list(range(k)), 32, torch.Generator().manual_seed(0))
        assert np.isfinite(mse) and all(torch.equal(p, q) for p, q in zip(before, adapter.parameters()))


def test_baselines(city, cell):
    """The rebuilt demand, calendar, weather and event-flag inputs reproduce each baseline's packaged example
    forecast, and the rebuilt mask matches its training."""
    p = paths(DATA, city, cell)
    base, meta, act, flagged = load_baseline(p["baseline"])
    flag, flag_meta, flag_act, flag_flagged = load_baseline(p["flag"])
    assert not flagged and flag_flagged and act == flag_act == ("relu" if city == "nyc" else "softplus")
    grid = D.Grid(meta["grid"])
    hours, grids = D.load_demand(p["demand"], grid.shape)
    split = D.splits(hours)
    assert len(split["train"]) == 12897 and len(split["val"]) == 2208 and len(split["test"]) == 0
    active = np.zeros(grid.n, bool)
    active[meta["active_cell_ids"]] = True
    ev = D.load_events(city, grid, p["events"], p["llm"])
    mask = D.exposure_mask(hours, ev, grid)
    assert mask[split["train"]][:, active].sum() == EXPECTED[(city, cell)]["masked_entries"]
    external, _ = D.external_inputs(city, hours, p["weather"], meta["weather_scaler"])
    scale = meta["target_transform"]["scale"]
    for name, model, fixture in (("baseline", base, p["fixture_baseline"]), ("flag", flag, p["fixture_flag"])):
        with np.load(fixture) as f:
            t = int(np.flatnonzero(hours == f["target_hour"][0])[0])
            assert np.array_equal(demand_inputs(grids, [t], 1.0)[0].numpy(), f["demand_counts"][0].astype(np.float32))
            np.testing.assert_allclose(external_for(external, [t]).numpy(), f["external_features"], atol=1e-5)
            assert np.array_equal(mask[t], f["event_flag"][0])
            fl = torch.from_numpy(mask[[t]]) if name == "flag" else None
            _, z = frozen_parts(model, demand_inputs(grids, [t], scale), external_for(external, [t]), fl)
            forecast = (activate(z, act) * model.mask).numpy() * scale
            np.testing.assert_allclose(forecast, f["prediction"], rtol=1e-4, atol=2e-3)


def test_inputs(city, cell=1000):
    p = paths(DATA, city, cell)
    _, meta, _, _ = load_baseline(p["baseline"])
    grid = D.Grid(meta["grid"])
    hours, _ = D.load_demand(p["demand"], grid.shape)
    split = D.splits(hours)
    ev = D.load_events(city, grid, p["events"], p["llm"])
    if city == "nyc":
        assert len(ev) == 481 and (ev["location_type"] == "venue").all()  # the NYC venue events before October 2024
        # doubleheaders: game 2 is listed 5 minutes after game 1 and gets no post-event window of its own
        assert sorted(ev.loc[ev["repeat_start"], "event_id"]) == ["MLB-717857", "MLB-745708", "MLB-745713"]
    mask = D.exposure_mask(hours, ev, grid)
    crop = D.Crop(grid, np.concatenate(ev["cells"].to_list()))
    pos, x, window, owner = D.post_event_inputs(city, hours, ev, split["val"], crop)
    names = D.variants(city)["llm"]
    assert x.shape == (len(pos), len(names), *crop.shape) and len(pos) > 0
    assert np.isin(pos, split["val"]).all()
    assert ((owner >= 0) == window).all()
    assert not ev["repeat_start"].to_numpy()[owner[window]].any()
    w = window.reshape(len(pos), -1)
    assert crop(mask[pos].reshape(len(pos), *grid.shape)).reshape(len(pos), -1)[w].all(), "window outside the mask"
    xi = x.reshape(len(pos), len(names), -1)
    # outside the window every input is zero; inside, exactly one phase, one event type and one venue are set
    assert (xi.transpose(0, 2, 1)[~w] == 0).all()
    for group in ([f"phase_{q:+d}" for q in D.PHASES], [f"league_{t}" for t in CITIES[city]["leagues"].values()],
                  [D.venue_channel(v) for v in CITIES[city]["venues"]]):
        assert (xi[:, [names.index(g) for g in group]].transpose(0, 2, 1)[w].sum(1) == 1).all()
    assert (xi[:, names.index("distance_km")][w] <= D.RADIUS_KM + 1e-9).all()
    # every variant's channels are a prefix of the next one's
    v = D.variants(city)
    assert v["venue"][:len(v["timing"])] == v["timing"] and v["llm"][:len(v["venue"])] == v["venue"]
    # one example: phase follows from the event's expected end
    i, c = np.argwhere(w)[0]
    e = ev.iloc[owner.reshape(len(pos), -1)[i, c]]
    mid = hours[pos[i]] + pd.Timedelta(minutes=30)
    assert xi[i, names.index(f"phase_{int(np.floor((mid - e.expected_end_time) / pd.Timedelta(hours=1))):+d}"), c] == 1


def test_ontario_holidays():
    try:
        import holidays
    except ImportError:
        return "skipped (the holidays package is not installed)"
    days = pd.to_datetime(sorted(holidays.CA(subdiv="ON", years=(2023, 2024))))
    assert days.equals(ONTARIO_HOLIDAYS), sorted(set(days) ^ set(ONTARIO_HOLIDAYS))
    return "ok"


if __name__ == "__main__":
    test_bootstrap()
    print("bootstrap: ok")
    print("Ontario holidays:", test_ontario_holidays())
    test_model_parts()
    print("model parts (ReLU and Softplus): ok")
    for city in CITIES:
        test_inputs(city)
        print(f"{city} event inputs: ok")
        for cell in CELLS:
            test_baselines(city, cell)
            print(f"{city} {cell} m: both baselines reproduce their example forecasts, mask matches: ok", flush=True)
