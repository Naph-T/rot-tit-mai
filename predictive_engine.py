"""
predictive_engine.py  --  COMPONENT 2: Data Science
=======================================================================
Bangkok CCTV Traffic & Rain Dashboard

ROLE IN THE PROJECT
-------------------
Joins the two prepared datasets and answers the project's questions:

    "When is each road busy?"   and   "Does rain make it busier, and how soon?"

    data/cctv_clean.csv (run_real.py / data_engineering.py) ─┐
                                                              ├─► merge on time
    data/weather.csv    (dynamic_scraper.py)                 ─┘        │
                                                                       ▼
       1. Hybrid Kalman filter : noisy vehicle_count -> clean congestion index
       2. Temporal patterns    : hour-of-day profile per camera, weekday vs weekend
       3. Rain effect          : congestion vs the camera's own dry-weather normal
       4. Time-lag analysis    : how long after rain starts does traffic change
       5. Random Forest        : does adding weather improve a congestion model
                                                                       │
                                                                       ▼
                               EngineResult  ──►  app.py (Streamlit dashboard)

WHY "HYBRID" KALMAN
-------------------
A textbook Kalman filter uses one fixed measurement-noise value R. Our
measurements come from an object detector whose error depends on the SCENE
(glare, shadow and dark frames are noisier than clear ones). So we combine

  * a MODEL-BASED part  : local-linear-trend state space  [level, trend]
  * a DATA-DRIVEN part  : R_t is learned from the data per scene condition
                          and switched frame by frame.

Two estimates are produced per camera:
  * count_filtered : causal (uses only past frames)  -> the LIVE signal
  * count_smoothed : RTS smoother (uses past+future) -> historical analysis

TWO LIMITS OF THE COUNTS THAT SHAPE THE ANALYSIS
------------------------------------------------
* After dark the detector misses most vehicles (a jammed road at 19:30 can be
  counted as 2 cars). Frames from DAY_END_H onwards are therefore flagged
  `is_dark`, shown in the dashboard, but left out of every statistic.
* Cameras that face parked cars never read zero. The congestion index is
  measured from each camera's own quiet level to its own busy level, so a
  constant number of parked vehicles cancels out.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from pykalman import KalmanFilter
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

from data_engineering import CAMERAS_CSV, CCTV_CLEAN_CSV, RANDOM_SEED
from dynamic_scraper import WEATHER_CSV

logger = logging.getLogger("predictive_engine")

# ---------------------------------------------------------------------------
# Analysis parameters
# ---------------------------------------------------------------------------
DAY_START_H, DAY_END_H = 6, 18   # daylight window used for every statistic
PROFILE_BIN_MIN = 30             # the "normal day" profile is built in 30-min bins
RAIN_MEMORY_MIN = 60             # roads stay wet / slow for a while after rain stops
LAG_RANGE_MIN = (-60, 180)       # lags scanned between rain and congestion
ANOMALY_BAND = 0.15              # +-15 index points counts as "unusual" on the map
FRAME_INTERVAL_MIN = 10          # measured from the data in load_and_merge()


# ---------------------------------------------------------------------------
# 1. Load & merge
# ---------------------------------------------------------------------------
def build_city_weather(weather: pd.DataFrame, interval_min: int) -> pd.DataFrame:
    """Collapse the station observations into ONE city-wide series on the CCTV
    time grid.

    Rain is taken as "raining at either station" (showers are local and the
    cameras lie between the two airports); temperature, humidity and wind are
    station averages. Half-hourly observations are carried forward onto the
    10-minute grid, for at most 30 minutes.
    """
    w = weather.copy()
    w["slot"] = w["timestamp"].dt.floor("30min")
    city = w.groupby("slot").agg(
        rain=("is_rain", "max"), rain_intensity=("rain_intensity", "max"),
        stations_raining=("is_rain", "sum"), temp_c=("temp_c", "mean"),
        humidity_pct=("humidity_pct", "mean"), wind_kmh=("wind_kmh", "mean"),
        condition=("condition", lambda s: s.iloc[int(np.argmax(w.loc[s.index, "rain_intensity"]))]))
    grid = pd.date_range(city.index.min(), city.index.max() + pd.Timedelta(minutes=20),
                         freq=f"{interval_min}min")
    city = city.reindex(grid).ffill(limit=max(1, 30 // interval_min - 1) + 1)
    city["rain"] = city["rain"].fillna(False).astype(bool)
    steps = max(1, RAIN_MEMORY_MIN // interval_min)
    # Rain now or in the last hour: the state that matters for drivers.
    city["rain_recent"] = city["rain"].rolling(steps + 1, min_periods=1).max().astype(bool)
    return city.rename_axis("timestamp").reset_index()


def load_and_merge() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Join CCTV counts with city-wide weather on the timestamp.

    Returns (merged frame, raw station weather, city weather series).
    Time slots in which NO camera delivered an image (the nightly gap of the
    BMA export) are dropped instead of being bridged by the filter.
    """
    global FRAME_INTERVAL_MIN
    cctv = pd.read_csv(CCTV_CLEAN_CSV, parse_dates=["timestamp"], dtype={"camera_id": str})
    weather = pd.read_csv(WEATHER_CSV, parse_dates=["timestamp"])
    FRAME_INTERVAL_MIN = max(1, int(round(cctv.groupby("camera_id")["timestamp"].diff()
                                          .dt.total_seconds().median() / 60)))
    has_image = cctv.groupby("timestamp")["vehicle_count"].transform("count") > 0
    cctv = cctv[has_image]

    city = build_city_weather(weather, FRAME_INTERVAL_MIN)
    merged = cctv.merge(city, on="timestamp", how="left")
    merged["rain"] = merged["rain"].fillna(False).astype(bool)
    merged["rain_recent"] = merged["rain_recent"].fillna(False).astype(bool)
    merged["rain_intensity"] = merged["rain_intensity"].fillna(0).astype(int)

    ts = merged["timestamp"]
    merged["date"] = ts.dt.date
    merged["hour"] = ts.dt.hour
    merged["is_weekend"] = ts.dt.dayofweek >= 5
    merged["is_dark"] = ~ts.dt.hour.between(DAY_START_H, DAY_END_H - 1)
    # The brightness rule misses lit streets at night; the clock does not.
    merged.loc[merged["is_dark"], "environmental_condition"] = "night"
    merged = merged.sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    return merged, weather, city


# ---------------------------------------------------------------------------
# 2. Hybrid Kalman filter
# ---------------------------------------------------------------------------
def estimate_condition_noise(df: pd.DataFrame) -> pd.Series:
    """DATA-DRIVEN half of the hybrid filter.

    For every frame, compare the raw count with a centred rolling median of
    its neighbours (a rough noise-free reference) and express the residual
    relative to the traffic level. The robust spread (MAD) of that residual
    per scene condition is the condition's relative noise level.
    """
    ref = (df.groupby(["camera_id", "date"])["vehicle_count"]
           .transform(lambda s: s.rolling(9, center=True, min_periods=3).median()))
    rel_resid = (df["vehicle_count"] - ref) / (ref + 1.0)
    mad = rel_resid.groupby(df["environmental_condition"]).agg(
        lambda s: (s - s.median()).abs().median())
    return (1.4826 * mad).clip(lower=0.03).rename("relative_noise_sd")


def kalman_smooth_series(counts: np.ndarray, conditions: np.ndarray,
                         cond_noise: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Run the hybrid Kalman filter on ONE camera-day.

    State x_t = [level, trend]        level_t = level_{t-1} + trend_{t-1} + w1
    Obs   z_t = level_t + v_t         v_t ~ N(0, R_t),  R_t depends on condition

    Missing frames are masked: the filter skips their update step and carries
    the state forward. Returns (filtered_level, smoothed_level).
    """
    if np.isnan(counts).all():
        return np.full(len(counts), np.nan), np.full(len(counts), np.nan)
    z = np.ma.masked_invalid(counts.astype(float))
    # Rough level, only used to scale the measurement noise.
    rough = (pd.Series(counts).rolling(9, center=True, min_periods=1).median()
             .interpolate(limit_direction="both").fillna(0).to_numpy())
    rel_sd = pd.Series(conditions).map(cond_noise).fillna(cond_noise.max()).to_numpy()
    r_t = (rel_sd * rough + 1.0) ** 2                       # time-varying R_t
    # Process noise scaled to how fast this camera's traffic really moves.
    step_var = float(np.nanvar(np.diff(rough))) + 1e-3

    kf = KalmanFilter(
        transition_matrices=np.array([[1.0, 1.0], [0.0, 1.0]]),
        observation_matrices=np.array([[1.0, 0.0]]),
        transition_covariance=np.diag([0.5 * step_var, 0.05 * step_var]),
        observation_covariance=r_t.reshape(-1, 1, 1),
        initial_state_mean=[rough[0], 0.0],
        initial_state_covariance=np.diag([r_t[0], 1.0]),
    )
    filtered, _ = kf.filter(z)
    smoothed, _ = kf.smooth(z)
    return np.clip(filtered[:, 0], 0, None), np.clip(smoothed[:, 0], 0, None)


def apply_hybrid_kalman(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Smooth every camera, one day at a time, and derive a congestion index.

    congestion = (count - quiet level) / (busy level - quiet level)

    with quiet = the camera's 5th and busy = its 98th percentile of daylight
    counts. 0 means "as empty as this camera gets", 1 "as full as it gets",
    which makes a narrow soi and an 8-lane junction comparable and removes a
    constant number of parked vehicles.
    """
    cond_noise = estimate_condition_noise(df)
    out = df.copy()
    filt = np.full(len(out), np.nan)
    smooth = np.full(len(out), np.nan)
    counts = out["vehicle_count"].to_numpy()
    conds = out["environmental_condition"].to_numpy()
    for _, idx in out.groupby(["camera_id", "date"], sort=False).indices.items():
        filt[idx], smooth[idx] = kalman_smooth_series(counts[idx], conds[idx], cond_noise)
    out["count_filtered"], out["count_smoothed"] = filt, smooth

    day = out[~out["is_dark"]]
    quiet = day.groupby("camera_id")["count_smoothed"].quantile(0.05)
    busy = day.groupby("camera_id")["count_smoothed"].quantile(0.98)
    span = (busy - quiet).clip(lower=1.0)
    q, s = out["camera_id"].map(quiet), out["camera_id"].map(span)
    out["congestion_raw"] = ((out["vehicle_count"] - q) / s).clip(lower=0)
    out["congestion_live"] = ((out["count_filtered"] - q) / s).clip(lower=0)   # causal
    out["congestion"] = ((out["count_smoothed"] - q) / s).clip(lower=0)        # offline analysis
    return out, cond_noise


# ---------------------------------------------------------------------------
# 3. Temporal patterns
# ---------------------------------------------------------------------------
def add_expected_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Attach each frame's "normal" congestion and its deviation from it.

    expected = mean congestion of the SAME camera at the SAME time of day
               (30-minute bin) on the OTHER days of the same type (weekday /
               weekend), counting only dry frames.
    anomaly  = congestion - expected          (index points)

    Leaving the frame's own day out keeps a rainy afternoon from being
    compared with itself.
    """
    out = df.copy()
    out["tod_bin"] = (out["timestamp"].dt.hour * 60 + out["timestamp"].dt.minute) // PROFILE_BIN_MIN
    usable = (~out["rain_recent"]) & out["congestion"].notna()
    val = out["congestion"].where(usable, 0.0)
    cnt = usable.astype(float)
    all_keys = [out["camera_id"], out["is_weekend"], out["tod_bin"]]
    day_keys = [out["camera_id"], out["date"], out["tod_bin"]]
    s_all, n_all = val.groupby(all_keys).transform("sum"), cnt.groupby(all_keys).transform("sum")
    s_day, n_day = val.groupby(day_keys).transform("sum"), cnt.groupby(day_keys).transform("sum")
    n_other = n_all - n_day
    out["expected"] = ((s_all - s_day) / n_other).where(n_other > 0)
    out["anomaly"] = out["congestion"] - out["expected"]
    return out


def temporal_patterns(df: pd.DataFrame) -> dict:
    """Hour-of-day and day-by-day summaries for the dashboard."""
    day = df[~df["is_dark"]]
    hourly = (df.groupby(["is_weekend", "hour"])
              .agg(congestion=("congestion", "mean"), vehicles=("count_smoothed", "mean"),
                   is_dark=("is_dark", "first")).reset_index())
    hourly["day_type"] = np.where(hourly["is_weekend"], "Weekend", "Weekday")
    heat = df.groupby(["date", "hour"])["congestion"].mean().unstack("hour")
    cam_hour = day.groupby(["camera_id", "hour"])["congestion"].mean().unstack("hour")
    per_camera = pd.DataFrame({
        "peak_hour": cam_hour.idxmax(axis=1),
        "peak_congestion": cam_hour.max(axis=1),
        "mean_congestion": day.groupby("camera_id")["congestion"].mean(),
        "mean_vehicles": day.groupby("camera_id")["count_smoothed"].mean(),
    }).reset_index()
    return {"hourly": hourly, "heatmap": heat, "per_camera": per_camera}


# ---------------------------------------------------------------------------
# 4. Rain vs congestion
# ---------------------------------------------------------------------------
def city_series(df: pd.DataFrame) -> pd.DataFrame:
    """One row per daylight time slot: the average anomaly over all cameras,
    next to the weather at that moment.

    Weather is the same for every camera at a given time, so the 100 cameras
    are NOT 100 independent measurements of a shower. Statistics are computed
    on this series, where each time slot counts once.
    """
    day = df[~df["is_dark"] & df["anomaly"].notna()]
    city = day.groupby("timestamp").agg(
        anomaly=("anomaly", "mean"), congestion=("congestion", "mean"),
        expected=("expected", "mean"), cameras=("anomaly", "size"),
        rain=("rain", "first"), rain_recent=("rain_recent", "first"),
        rain_intensity=("rain_intensity", "first"), date=("date", "first")).reset_index()
    return city


def rain_effect(df: pd.DataFrame, city: pd.DataFrame, n_boot: int = 2000) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Compare congestion during rain with the dry-weather normal.

    Returns
    -------
    table      : mean anomaly per weather state (dry / light rain / rain or storm)
    test       : difference rain - dry with a bootstrap 95% interval (days are
                 resampled, because slots within a day are correlated) and a
                 Mann-Whitney U test on the time-slot series
    per_camera : each camera's own rain - dry difference
    """
    state = np.select([city["rain_intensity"] >= 2, city["rain"], city["rain_recent"]],
                      ["Rain / thunderstorm", "Light rain", "Within 1 h after rain"], "Dry")
    table = (city.assign(state=state).groupby("state")
             .agg(mean_anomaly=("anomaly", "mean"), median_anomaly=("anomaly", "median"),
                  time_slots=("anomaly", "size"), mean_congestion=("congestion", "mean"),
                  expected=("expected", "mean")).reset_index())
    order = ["Dry", "Light rain", "Rain / thunderstorm", "Within 1 h after rain"]
    table = table.set_index("state").reindex([s for s in order if s in set(state)]).reset_index()

    wet, dry = city[city["rain"]], city[~city["rain_recent"]]
    test = {"n_rain_slots": int(len(wet)), "n_dry_slots": int(len(dry)),
            "rain_days": int(wet["date"].nunique()),
            "rain_hours": round(len(wet) * FRAME_INTERVAL_MIN / 60, 1)}
    if len(wet) >= 5 and len(dry) >= 5:
        test["diff"] = float(wet["anomaly"].mean() - dry["anomaly"].mean())
        test["relative_change"] = float(test["diff"] / max(dry["congestion"].mean(), 1e-9))
        test["p_value"] = float(mannwhitneyu(wet["anomaly"], dry["anomaly"]).pvalue)
        rng = np.random.default_rng(RANDOM_SEED)
        days = city["date"].unique()
        by_day = {d: g for d, g in city.groupby("date")}
        boots = []
        for _ in range(n_boot):
            sample = pd.concat([by_day[d] for d in rng.choice(days, len(days))])
            w, d = sample[sample["rain"]], sample[~sample["rain_recent"]]
            if len(w) and len(d):
                boots.append(w["anomaly"].mean() - d["anomaly"].mean())
        test["ci_low"], test["ci_high"] = (float(v) for v in np.percentile(boots, [2.5, 97.5]))

    day = df[~df["is_dark"] & df["anomaly"].notna()]
    per_camera = pd.DataFrame({
        "rain_anomaly": day[day["rain"]].groupby("camera_id")["anomaly"].mean(),
        "dry_anomaly": day[~day["rain_recent"]].groupby("camera_id")["anomaly"].mean(),
        "rain_frames": day[day["rain"]].groupby("camera_id")["anomaly"].size(),
    })
    per_camera["rain_effect"] = per_camera["rain_anomaly"] - per_camera["dry_anomaly"]
    return table, test, per_camera.reset_index()


def _shift_within_day(city: pd.DataFrame, col: str, minutes: int) -> pd.Series:
    """Value of `col` `minutes` earlier on the same day (never across a night)."""
    return city.groupby("date")[col].shift(round(minutes / FRAME_INTERVAL_MIN))


def rain_lag_correlation(city: pd.DataFrame) -> pd.DataFrame:
    """Time-lag correlation between rain and the congestion anomaly.

    For each lag L, correlate rain at time t - L with the anomaly at time t.
    A peak at L > 0 means traffic responds L minutes AFTER the rain; a peak at
    L < 0 would mean traffic changes before the rain is reported.
    """
    work = city.assign(rain_num=city["rain"].astype(float))
    rows = []
    for lag in range(LAG_RANGE_MIN[0], LAG_RANGE_MIN[1] + 1, FRAME_INTERVAL_MIN):
        x = _shift_within_day(work, "rain_num", lag)
        ok = x.notna() & work["anomaly"].notna()
        corr = np.corrcoef(x[ok], work.loc[ok, "anomaly"])[0, 1] if ok.sum() > 10 and x[ok].std() > 0 else np.nan
        rows.append({"lag_min": lag, "correlation": float(corr), "n": int(ok.sum())})
    return pd.DataFrame(rows)


def rain_event_study(city: pd.DataFrame, dry_before_min: int = 60) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Line every rain ONSET up at minute 0 and average the anomaly around it.

    An onset is the first rainy slot after at least `dry_before_min` dry
    minutes on the same day. Returns (average curve, list of onsets).
    """
    steps = dry_before_min // FRAME_INTERVAL_MIN
    prev_wet = city.groupby("date")["rain"].transform(
        lambda s: s.astype(float).shift(1).rolling(steps, min_periods=1).max())
    onset = city["rain"] & ~(prev_wet.fillna(0) > 0)
    # A day that starts with rain already falling has no observable onset.
    onset &= city.groupby("date").cumcount() > 0
    events = city.loc[onset, ["timestamp", "rain_intensity"]].reset_index(drop=True)
    lookup = city.set_index("timestamp")["anomaly"]
    rows = []
    for t0 in events["timestamp"]:
        for off in range(-60, LAG_RANGE_MIN[1] + 1, FRAME_INTERVAL_MIN):
            t = t0 + pd.Timedelta(minutes=off)
            if t in lookup.index and t.date() == t0.date():
                rows.append({"onset": t0, "offset_min": off, "anomaly": lookup[t]})
    long = pd.DataFrame(rows)
    if long.empty:
        return pd.DataFrame(columns=["offset_min", "anomaly", "events"]), events
    # Express each event relative to its own level in the hour before the rain.
    base = long[long["offset_min"] < 0].groupby("onset")["anomaly"].mean().rename("base")
    long = long.join(base, on="onset")
    long["anomaly_vs_before"] = long["anomaly"] - long["base"].fillna(0)
    curve = long.groupby("offset_min").agg(anomaly=("anomaly_vs_before", "mean"),
                                           events=("onset", "nunique")).reset_index()
    return curve, events


# ---------------------------------------------------------------------------
# 5. Random Forest: does weather help to predict congestion?
# ---------------------------------------------------------------------------
BASE_FEATURES = ["profile", "hour_sin", "hour_cos", "is_weekend", "busy_level"]
WEATHER_FEATURES = ["rain", "rain_recent", "rain_intensity", "temp_c", "humidity_pct", "wind_kmh"]


def _make_rf() -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_leaf=20,
                                     max_features=0.7, n_jobs=-1, random_state=RANDOM_SEED)),
    ])


def congestion_model(df: pd.DataFrame, test_days: int = 2) -> tuple[dict, pd.DataFrame]:
    """Train on the first days, test on the last `test_days` (no shuffling:
    random splits would leak neighbouring frames between train and test).

    Three predictors of a camera's congestion at a given time are compared:
      profile      : the camera's typical value at that time of day (train days)
      RF, no rain  : Random Forest on profile + clock features
      RF + weather : the same forest with the scraped weather added
    If weather carries information beyond the daily rhythm, the third must
    beat the second on the held-out days.
    """
    day = df[~df["is_dark"] & df["congestion"].notna()].copy()
    dates = sorted(day["date"].unique())
    test_dates = set(dates[-test_days:])
    is_test = day["date"].isin(test_dates)

    # Profile from TRAINING days only, so the test days stay unseen.
    train = day[~is_test]
    prof = train.groupby(["camera_id", "is_weekend", "tod_bin"])["congestion"].mean().rename("profile")
    day = day.join(prof, on=["camera_id", "is_weekend", "tod_bin"])
    fallback = train.groupby(["camera_id", "tod_bin"])["congestion"].mean().rename("profile_any")
    day = day.join(fallback, on=["camera_id", "tod_bin"])
    day["profile"] = day["profile"].fillna(day["profile_any"])
    hour = day["timestamp"].dt.hour + day["timestamp"].dt.minute / 60
    day["hour_sin"], day["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    day["busy_level"] = day["camera_id"].map(train.groupby("camera_id")["count_smoothed"].quantile(0.98))
    for col in ["rain", "rain_recent", "is_weekend"]:
        day[col] = day[col].astype(int)

    tr, te = day[~is_test], day[is_test & day["profile"].notna()]
    y_tr, y_te = tr["congestion"], te["congestion"]
    rf_base = _make_rf().fit(tr[BASE_FEATURES], y_tr)
    rf_wx = _make_rf().fit(tr[BASE_FEATURES + WEATHER_FEATURES], y_tr)
    pred = {"Typical profile": te["profile"].to_numpy(),
            "Random Forest, no weather": rf_base.predict(te[BASE_FEATURES]),
            "Random Forest + weather": rf_wx.predict(te[BASE_FEATURES + WEATHER_FEATURES])}
    wet = (te["rain_recent"] == 1).to_numpy()
    rows = []
    for name, p in pred.items():
        rows.append({"model": name, "mae": float(mean_absolute_error(y_te, p)),
                     "r2": float(r2_score(y_te, p)),
                     "mae_rain": float(mean_absolute_error(y_te[wet], p[wet])) if wet.any() else np.nan,
                     "mae_dry": float(mean_absolute_error(y_te[~wet], p[~wet])) if (~wet).any() else np.nan})
    imp = permutation_importance(rf_wx, te[BASE_FEATURES + WEATHER_FEATURES], y_te, n_repeats=5,
                                 random_state=RANDOM_SEED, scoring="neg_mean_absolute_error", n_jobs=-1)
    importance = (pd.DataFrame({"feature": BASE_FEATURES + WEATHER_FEATURES,
                                "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False).reset_index(drop=True))
    metrics = {"models": pd.DataFrame(rows), "importance": importance,
               "n_train": int(len(tr)), "n_test": int(len(te)),
               "train_days": [str(d) for d in dates[:-test_days]],
               "test_days": [str(d) for d in sorted(test_dates)],
               "test_rain_share": float(wet.mean())}
    return metrics, day


# ---------------------------------------------------------------------------
# 6. Snapshot for the map
# ---------------------------------------------------------------------------
def live_status(df: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """State of every camera at the replay time `now`, using the causal
    (past-only) Kalman estimate."""
    cur = df[df["timestamp"] == now].copy()
    live_anomaly = cur["congestion_live"] - cur["expected"]
    cur["status"] = np.select([cur["is_dark"], live_anomaly > ANOMALY_BAND, live_anomaly < -ANOMALY_BAND],
                              ["After dark (unreliable)", "Busier than usual", "Quieter than usual"],
                              "Typical")
    cur.loc[cur["congestion_live"].isna(), "status"] = "No image"
    cur["live_anomaly"] = live_anomaly
    return cur[["camera_id", "status", "congestion_live", "expected", "live_anomaly", "vehicle_count",
                "count_filtered", "environmental_condition"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 7. Orchestration
# ---------------------------------------------------------------------------
@dataclass
class EngineResult:
    """Everything app.py needs, produced by one call to run_engine()."""
    data: pd.DataFrame                    # merged + Kalman + profile, one row per camera-slot
    cameras: pd.DataFrame                 # camera locations
    weather: pd.DataFrame                 # scraped station observations
    city_weather: pd.DataFrame            # city-wide weather on the CCTV grid
    city: pd.DataFrame                    # city-average anomaly per daylight slot
    condition_noise: pd.Series            # learned relative noise per scene condition
    patterns: dict                        # hourly / heatmap / per-camera summaries
    rain_table: pd.DataFrame              # anomaly by weather state
    rain_test: dict                       # rain - dry difference, CI, p-value
    rain_per_camera: pd.DataFrame
    lag_correlation: pd.DataFrame
    event_curve: pd.DataFrame
    rain_events: pd.DataFrame
    model: dict                           # Random Forest comparison + importance
    summary: dict = field(default_factory=dict)


def run_engine() -> EngineResult:
    """Run Component 2 end to end (about a minute for 100 cameras x 7 days)."""
    merged, weather, city_weather = load_and_merge()
    logger.info("Merged frame: %s rows, %d cameras", f"{len(merged):,}", merged["camera_id"].nunique())

    data, cond_noise = apply_hybrid_kalman(merged)
    data = add_expected_profile(data)
    patterns = temporal_patterns(data)
    logger.info("Kalman filter and daily profiles done")

    city = city_series(data)
    table, test, per_cam = rain_effect(data, city)
    lag = rain_lag_correlation(city)
    curve, events = rain_event_study(city)
    model, _ = congestion_model(data)
    logger.info("Rain analysis and Random Forest done")

    cameras = pd.read_csv(CAMERAS_CSV, dtype={"camera_id": str})
    wk = patterns["hourly"][~patterns["hourly"]["is_weekend"] & ~patterns["hourly"]["is_dark"]]
    we = patterns["hourly"][patterns["hourly"]["is_weekend"] & ~patterns["hourly"]["is_dark"]]
    best_lag = lag.loc[lag["correlation"].abs().idxmax()] if lag["correlation"].notna().any() else None
    mm = model["models"].set_index("model")
    summary = {
        "n_cameras": int(data["camera_id"].nunique()),
        "n_frames": int(data["vehicle_count"].notna().sum()),
        "period_start": str(data["timestamp"].min()), "period_end": str(data["timestamp"].max()),
        "frame_interval_min": FRAME_INTERVAL_MIN,
        "weekday_peak_hour": int(wk.loc[wk["congestion"].idxmax(), "hour"]),
        "weekday_mean_congestion": float(wk["congestion"].mean()),
        "weekend_mean_congestion": float(we["congestion"].mean()) if len(we) else np.nan,
        "rain_share_daylight": float(city["rain"].mean()),
        "rain_diff": test.get("diff", np.nan), "rain_ci_low": test.get("ci_low", np.nan),
        "rain_ci_high": test.get("ci_high", np.nan), "rain_p_value": test.get("p_value", np.nan),
        "rain_relative_change": test.get("relative_change", np.nan),
        "cameras_busier_in_rain": float((per_cam["rain_effect"] > 0).mean()),
        "lag_peak_min": int(best_lag["lag_min"]) if best_lag is not None else None,
        "lag_peak_corr": float(best_lag["correlation"]) if best_lag is not None else np.nan,
        # A "peak" at the first or last lag scanned is a trend, not a reaction time.
        "lag_at_edge": bool(best_lag is not None and int(best_lag["lag_min"]) in LAG_RANGE_MIN),
        "n_rain_onsets": int(len(events)),
        # Rainy daylight slots that had to be left out because no dry day of the
        # same type exists to compare with (both weekend afternoons were wet).
        "rain_slots_without_baseline": int(
            data.loc[~data["is_dark"] & data["rain"], "timestamp"].nunique() - city["rain"].sum()),
        "mae_profile": float(mm.loc["Typical profile", "mae"]),
        "mae_rf": float(mm.loc["Random Forest, no weather", "mae"]),
        "mae_rf_weather": float(mm.loc["Random Forest + weather", "mae"]),
        "weather_source": str(weather["source"].iloc[0]),
    }
    return EngineResult(data, cameras, weather, city_weather, city, cond_noise, patterns, table, test,
                        per_cam, lag, curve, events, model, summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    pd.set_option("display.width", 200)
    res = run_engine()
    print("\nLearned measurement noise by condition:\n", res.condition_noise.round(3).to_string())
    print("\nCongestion by hour (daylight):\n",
          res.patterns["hourly"].pivot(index="hour", columns="day_type", values="congestion").round(2).to_string())
    print("\nAnomaly by weather state:\n", res.rain_table.round(3).to_string(index=False))
    print("\nRain test:", {k: round(v, 4) if isinstance(v, float) else v for k, v in res.rain_test.items()})
    print("\nLag correlation:\n", res.lag_correlation.round(3).T.to_string(header=False))
    print("\nRain onsets:\n", res.rain_events.to_string(index=False))
    print("\nEvent study:\n", res.event_curve.round(3).T.to_string(header=False))
    print("\nModels:\n", res.model["models"].round(4).to_string(index=False))
    print("\nPermutation importance:\n", res.model["importance"].round(4).to_string(index=False))
    print("\nSummary:")
    for k, v in res.summary.items():
        print(f"  {k:28s} {v:.3f}" if isinstance(v, float) else f"  {k:28s} {v}")
