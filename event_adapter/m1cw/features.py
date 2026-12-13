"""New York calendar and prior station observations aligned to canonical civil hours."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

TZ = "America/New_York"
CALENDAR = ["hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "weekend", "month_sin", "month_cos",
            "observed_us_federal_holiday"]
WEATHER = ["air_temperature_c", "previous_hour_precipitation_mm", "reported_sky_cover_proxy_pct", "wind_speed_kmh"]
LATENCY = pd.Timedelta(hours=1)
STALE_LIMIT = pd.Timedelta(hours=6)
CLOUD = {"CLR": 0, "SKC": 0, "NCD": 0, "NSC": 0, "FEW": 18.75, "SCT": 43.75, "BKN": 75, "OVC": 100}


def local_clock(hours):
    # Canonical demand uses civil positions. A repeated/fictitious label gets no physical instant.
    return pd.DatetimeIndex(hours).tz_localize(TZ, ambiguous="NaT", nonexistent="NaT")


def calendar_features(hours):
    clock = pd.DatetimeIndex(hours)
    if clock.tz is not None:
        clock = clock.tz_convert(TZ).tz_localize(None)
    days = USFederalHolidayCalendar().holidays(clock.min().normalize(), clock.max().normalize())
    columns = []
    for values, period in ((clock.hour, 24), (clock.dayofweek, 7), (clock.month - 1, 12)):
        angle = 2 * np.pi * np.asarray(values) / period
        columns.extend((np.sin(angle), np.cos(angle)))
        if period == 7:
            columns.append(clock.dayofweek >= 5)
    columns.append(clock.normalize().isin(days))
    return np.column_stack(columns).astype(np.float32)


def station_observations(path):
    raw = pd.read_csv(path, dtype={"p01i": str})
    assert raw.station.eq("NYC").all()
    assert raw.lat.nunique() == raw.lon.nunique() == 1
    utc = pd.DatetimeIndex(pd.to_datetime(raw.valid, utc=True))
    assert not utc.hasnans
    precipitation = pd.to_numeric(raw.p01i.replace("T", "0"), errors="coerce") * 25.4
    cloud_layers = pd.concat([raw[k].map(CLOUD) for k in ("skyc1", "skyc2", "skyc3", "skyc4")], axis=1)
    obs = pd.DataFrame({
        WEATHER[0]: (raw.tmpf - 32) * 5 / 9, WEATHER[1]: precipitation,
        WEATHER[2]: cloud_layers.max(axis=1), WEATHER[3]: raw.sknt * 1.852,
    }).set_axis(utc)
    bounds = ((-45, 55), (0, 200), (0, 100), (0, 240))
    for name,(lower,upper) in zip(WEATHER,bounds,strict=True):
        assert obs[name].dropna().between(lower,upper).all(), name
    # A duplicate UTC timestamp has one deterministic value per variable.
    counts = {"reports":len(raw), "duplicate_reports":int(utc.duplicated().sum()),
              "trace_precip_reports":int(raw.p01i.eq("T").sum()),
              "latitude":float(raw.lat.iloc[0]),"longitude":float(raw.lon.iloc[0]),
              "first_report_utc":str(utc.min()),"last_report_utc":str(utc.max()),
              "observed_reports_by_variable":obs.notna().sum().to_dict()}
    return obs.groupby(level=0).last().sort_index(),counts


def align_weather(hours, obs):
    local = local_clock(hours)
    utc = local.tz_convert("UTC")
    cuts = utc - LATENCY
    values = np.full((len(hours),len(WEATHER)),np.nan,dtype=np.float64)
    source = np.full(values.shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    valid = ~cuts.isna()
    for j,name in enumerate(WEATHER):
        reports = obs[name].dropna()
        pick = reports.index.get_indexer(cuts[valid], method="pad", tolerance=STALE_LIMIT)
        used = pick>=0
        dest = np.flatnonzero(valid)[used]
        found = reports.index[pick[used]]
        assert (found + LATENCY <= utc[dest]).all()
        values[dest,j] = reports.iloc[pick[used]].to_numpy()
        source[dest,j] = found.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    return values,source


def weather_scaler(values, training_steps):
    fit = values[np.unique(training_steps)]
    median = np.nanmedian(fit,axis=0)
    assert np.isfinite(median).all(), "Missing weather feature throughout training"
    filled = np.where(np.isnan(fit),median,fit)
    std = filled.std(axis=0)
    assert (std>0).all() and np.isfinite(std).all()
    return {"names":WEATHER,"median":median.tolist(),"mean":filled.mean(axis=0).tolist(),"std":std.tolist(),
            "unique_training_step_hours":len(fit)}


def transform_weather(values, scale):
    assert scale["names"]==WEATHER
    values = np.where(np.isnan(values),scale["median"],values)
    result = ((values-scale["mean"])/scale["std"]).astype(np.float32)
    assert np.isfinite(result).all()
    return result
