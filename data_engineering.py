"""
data_engineering.py -- step 1: from photos to a clean table
=======================================================================
Rot Tit Mai? (Bangkok traffic from the BMA cameras)

Turns the raw CCTV photos (100 cameras, all kinds of angles, glare,
shadows, wet roads, night) into one tidy table. run_real.py calls this
with the YOLO vehicle counter:

    photo -> vehicle counter -> raw JSON -> cleaning -> data/cctv_clean.csv
                                                        data/cameras.csv

Cleaning (clean_cctv_data): fix types, drop bad rows and duplicates, mask
impossible counts, and give every camera the same 10-minute timeline with
missing photos marked.

The file also still has the small traffic SIMULATOR we used to build and
test the pipeline before the vehicle counter was ready (sections 1-3). It is
only used if you run this file on its own with --simulate, and it then
writes to data/simulated/ so it can never overwrite the real data.

Timestamps are naive datetimes in Bangkok local time (UTC+7) everywhere in
this project, so the three data sources can be joined without tz juggling.
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("data_engineering")

# ---------------------------------------------------------------------------
# Shared configuration (imported by the other three modules)
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent / "data"
CAMERAS_CSV = DATA_DIR / "cameras.csv"
CCTV_RAW_JSONL = DATA_DIR / "cctv_raw.jsonl"
CCTV_CLEAN_CSV = DATA_DIR / "cctv_clean.csv"
GROUND_TRUTH_CSV = DATA_DIR / "ground_truth.csv"

N_CAMERAS = 100
FRAME_INTERVAL_MIN = 2          # one CCTV snapshot every 2 minutes
SIM_DAYS = 3                    # length of the simulated collection period
SIM_START = "2026-11-09 00:00"  # a Monday (Bangkok local time)
RANDOM_SEED = 513

# The only values `environmental_condition` may take after cleansing.
CANONICAL_CONDITIONS = ["clear", "shadow", "glare", "wet_road", "rain", "night"]

# Prompt you would send with each image when calling a real vision model.
VISION_PROMPT = (
    "You are a traffic analyst. Look at this Bangkok CCTV frame and reply with "
    "ONLY a JSON object with keys: timestamp (ISO-8601, read from the overlay "
    "if visible), camera_id, vehicle_count (integer, count every car, bus, "
    "truck, motorcycle and tuk-tuk on the road), environmental_condition "
    f"(one of {CANONICAL_CONDITIONS}), confidence (0-1)."
)

# 25 major Bangkok junctions. Each anchors 4 simulated cameras (=100).
# NOTE: coordinates are approximate placeholders. Replace data/cameras.csv
# with the real camera list of your dataset (columns: camera_id, name, zone,
# lat, lon) and every module will pick it up automatically.
_JUNCTIONS = [
    ("Asok", 13.7370, 100.5604), ("Ratchaprasong", 13.7446, 100.5403),
    ("Pathumwan", 13.7461, 100.5300), ("Sala Daeng", 13.7286, 100.5345),
    ("Sathorn", 13.7218, 100.5296), ("Victory Monument", 13.7649, 100.5383),
    ("Lat Phrao", 13.8162, 100.5612), ("Ratchada-Lat Phrao", 13.8066, 100.5735),
    ("Rama 9", 13.7575, 100.5653), ("Din Daeng", 13.7697, 100.5530),
    ("Pratunam", 13.7510, 100.5415), ("Phetchaburi", 13.7493, 100.5634),
    ("Ekkamai", 13.7196, 100.5852), ("Thong Lo", 13.7243, 100.5786),
    ("Phrom Phong", 13.7305, 100.5697), ("On Nut", 13.7056, 100.6011),
    ("Bang Na", 13.6686, 100.6046), ("Khlong Toei", 13.7225, 100.5540),
    ("Wongwian Yai", 13.7262, 100.4935), ("Saphan Khwai", 13.7937, 100.5497),
    ("Chatuchak", 13.8025, 100.5538), ("Bang Sue", 13.8029, 100.5388),
    ("Hua Lamphong", 13.7377, 100.5170), ("Sam Yan", 13.7325, 100.5290),
    ("Ari", 13.7797, 100.5446),
]

# How badly each scene condition corrupts the vision model's count:
# (relative noise std, multiplicative bias). Glare / rain / night frames are
# the noisy ones -- this is the noise the Kalman filter must later remove.
_CONDITION_NOISE = {
    "clear": (0.06, 1.00), "shadow": (0.12, 0.97), "glare": (0.20, 0.90),
    "wet_road": (0.15, 1.05), "rain": (0.22, 0.92), "night": (0.18, 0.88),
}


# ---------------------------------------------------------------------------
# 1. Camera metadata
# ---------------------------------------------------------------------------
def build_camera_metadata(seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create the 100-camera reference table (id, name, zone, lat, lon).

    `capacity` (vehicles visible when the frame is full) and `faces_east`
    (morning-glare exposure) are simulator-only attributes.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for j, (zone, lat, lon) in enumerate(_JUNCTIONS):
        for k in range(N_CAMERAS // len(_JUNCTIONS)):
            idx = j * 4 + k + 1
            rows.append({
                "camera_id": f"CAM_{idx:03d}",
                "name": f"{zone} #{k + 1}",
                "zone": zone,
                # ~300 m jitter so the 4 cameras of a junction do not overlap
                "lat": round(lat + rng.normal(0, 0.0028), 6),
                "lon": round(lon + rng.normal(0, 0.0028), 6),
                "capacity": int(rng.integers(30, 80)),
                "faces_east": bool(rng.random() < 0.4),
            })
    return pd.DataFrame(rows)


def load_camera_metadata(path: Path = CAMERAS_CSV) -> pd.DataFrame:
    """Load data/cameras.csv, creating the placeholder table if it is absent."""
    if path.exists():
        return pd.read_csv(path, dtype={"camera_id": str})
    cams = build_camera_metadata()
    path.parent.mkdir(parents=True, exist_ok=True)
    cams.to_csv(path, index=False)
    return cams


# ---------------------------------------------------------------------------
# 2. Traffic simulator (stands in for the physical world)
# ---------------------------------------------------------------------------
def _bump(minute_of_day: np.ndarray, centre_h: float, width_min: float) -> np.ndarray:
    """Gaussian bump over the day, used to build rush-hour profiles."""
    return np.exp(-0.5 * ((minute_of_day - centre_h * 60) / width_min) ** 2)


def simulate_ground_truth(cameras: pd.DataFrame, days: int = SIM_DAYS,
                          seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Simulate the TRUE traffic state at every camera, every 2 minutes.

    Returns a long DataFrame: timestamp, camera_id, true_congestion (0..~1.1,
    share of road capacity in use), true_count, environmental_condition.

    Ingredients: morning/lunch/evening peaks, per-camera scale and phase,
    random incidents (sharp onsets -- these create most arbitrage windows),
    city-wide rain showers, and small AR(1) fluctuations.
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range(SIM_START, periods=days * 24 * 60 // FRAME_INTERVAL_MIN,
                       freq=f"{FRAME_INTERVAL_MIN}min")
    n_c, n_t = len(cameras), len(ts)
    mod = (ts.hour * 60 + ts.minute).to_numpy(dtype=float)       # minute of day
    day_idx = ((ts - ts[0]).days).to_numpy()

    # --- city-wide rain: one shower on ~60% of days, afternoon/evening -----
    rain = np.zeros(n_t, dtype=bool)
    wet = np.zeros(n_t, dtype=bool)
    for d in range(days):
        if rng.random() < 0.6:
            start = d * 720 + int(rng.integers(14 * 30, 19 * 30))  # in 2-min steps
            dur = int(rng.integers(30, 60))                        # 60-120 min
            rain[start:start + dur] = True
            wet[start + dur:start + dur + 30] = True               # road stays wet 1 h

    congestion = np.zeros((n_c, n_t))
    for i in range(n_c):
        shift = rng.normal(0, 15)                                  # peak phase (min)
        scale = rng.uniform(0.75, 1.10)
        base = (0.18 + 0.50 * _bump(mod - shift, 8.0, 55)
                + 0.15 * _bump(mod - shift, 12.5, 80)
                + 0.55 * _bump(mod - shift, 18.0, 70)) * scale
        # --- incidents: 8-min ramp up, 15-40 min hold, 20-min decay --------
        inc = np.zeros(n_t)
        for d in range(days):
            for _ in range(rng.poisson(1.2)):
                s = d * 720 + int(rng.integers(6 * 30, 21 * 30))
                amp, hold = rng.uniform(0.25, 0.50), int(rng.integers(8, 20))
                shape = np.concatenate([np.linspace(0, amp, 4), np.full(hold, amp),
                                        np.linspace(amp, 0, 10)])
                e = min(n_t, s + len(shape))
                inc[s:e] = np.maximum(inc[s:e], shape[: e - s])
        # --- AR(1) micro-fluctuations ---------------------------------------
        eps = rng.normal(0, 0.012, n_t)
        ar = np.zeros(n_t)
        for t in range(1, n_t):
            ar[t] = 0.85 * ar[t - 1] + eps[t]
        congestion[i] = np.clip(base + inc + 0.12 * rain + ar, 0.02, 1.15)

    # --- scene condition per camera/frame (what the image LOOKS like) -------
    cond = np.full((n_c, n_t), "clear", dtype=object)
    cond[:, (mod >= 15 * 60) & (mod < 17 * 60)] = "shadow"
    east = cameras["faces_east"].to_numpy()
    glare_t = (mod >= 6.5 * 60) & (mod < 8.5 * 60)
    cond[np.ix_(east, glare_t)] = "glare"
    cond[:, (mod >= 19 * 60) | (mod < 5.5 * 60)] = "night"
    cond[:, wet] = "wet_road"
    cond[:, rain] = "rain"

    cap = cameras["capacity"].to_numpy()[:, None]
    truth = pd.DataFrame({
        "timestamp": np.tile(ts, n_c),
        "camera_id": np.repeat(cameras["camera_id"].to_numpy(), n_t),
        "true_congestion": congestion.ravel().round(4),
        "true_count": (congestion * cap).ravel().round(1),
        "environmental_condition": cond.ravel(),
    })
    truth["day_index"] = np.tile(day_idx, n_c)
    return truth


# ---------------------------------------------------------------------------
# 3. GenAI Vision extraction (SIMULATED)
# ---------------------------------------------------------------------------
def extract_with_genai_vision(camera_id: str, timestamp: datetime, true_count: float,
                              condition: str, rng: np.random.Generator) -> str:
    """SIMULATE one GenAI Vision API call and return its raw text response.

    A real call would upload the image with `VISION_PROMPT` and get back a JSON
    string. We reproduce that contract, including everything that makes real
    LLM output messy, so the cleansing code below is exercised properly:

      * count noise/bias that depends on the scene (glare, rain, night ...)
      * inconsistent label spelling ("Wet Road", "GLARE", "wet-road")
      * inconsistent timestamp formats
      * counts returned as text ("approx. 23 vehicles"), nulls, hallucinated
        outliers, and the occasional truncated (invalid) JSON
    """
    rel_sd, bias = _CONDITION_NOISE[condition]
    count = int(max(0, round(true_count * bias + rng.normal(0, rel_sd * true_count + 1.0))))

    r = rng.random()
    if r < 0.010:
        count_field = None                                   # model refused / unsure
    elif r < 0.020:
        count_field = f"approx. {count} vehicles"            # prose instead of int
    elif r < 0.025:
        count_field = int(rng.choice([-1, 999, 1500]))       # hallucinated outlier
    else:
        count_field = count

    label = condition
    r = rng.random()
    if r < 0.05:
        label = condition.upper()
    elif r < 0.10:
        label = condition.replace("_", " ").title()
    elif r < 0.13:
        label = condition.replace("_", "-")

    ts_text = (timestamp.strftime("%d/%m/%Y %H:%M") if rng.random() < 0.05
               else timestamp.strftime("%Y-%m-%dT%H:%M:%S+07:00"))

    payload = json.dumps({
        "timestamp": ts_text, "camera_id": camera_id, "vehicle_count": count_field,
        "environmental_condition": label,
        "confidence": round(float(np.clip(1 - rel_sd * 2 + rng.normal(0, 0.05), 0.2, 0.99)), 2),
    })
    if rng.random() < 0.003:
        payload = payload[: len(payload) // 2]               # truncated response
    return payload


def generate_raw_responses(truth: pd.DataFrame, seed: int = RANDOM_SEED) -> list[str]:
    """Run the simulated vision call for every frame -> list of raw JSON strings.

    Also injects pipeline-level defects: ~1.5% dropped frames (camera offline)
    and ~1% duplicated responses (retry storms).
    """
    rng = np.random.default_rng(seed + 1)
    raw: list[str] = []
    for cam, ts, cnt, cond in zip(truth["camera_id"], truth["timestamp"],
                                  truth["true_count"], truth["environmental_condition"]):
        if rng.random() < 0.015:
            continue                                         # frame never arrived
        resp = extract_with_genai_vision(cam, ts.to_pydatetime(), cnt, cond, rng)
        raw.append(resp)
        if rng.random() < 0.01:
            raw.append(resp)                                 # duplicate
    return raw


# ---------------------------------------------------------------------------
# 3b. REAL-IMAGE PATH (use this with your own CCTV folder)
# ---------------------------------------------------------------------------
# Expected layout (the BMA traffic-camera export used in this project):
#
#   cctv_images/cctv_images/<camera_id>/<camera_id>_<location>_<direction>_<YYYYMMDD>_<HHMMSS>.jpg
#   e.g.            .../1028/1028_แยกสะพานแดง_แยกสะพานแดง_20260825_061012.jpg
#
# The camera id and capture time are taken from the FILE NAME (reliable),
# never from what the vision model thinks it read off the image overlay.
_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_NAME_RE = re.compile(r"^(?P<cam>[^_]+)_(?P<loc>.+)_(?P<dir>[^_]+)_(?P<d>\d{8})_(?P<t>\d{6})$")
VISION_CACHE_JSONL = DATA_DIR / "vision_cache.jsonl"


def parse_image_name(path: Path) -> Optional[dict]:
    """'1028_แยกสะพานแดง_แยกสะพานแดง_20260825_061012.jpg' -> camera id, location,
    direction of travel and capture time. Returns None if the name does not fit."""
    m = _NAME_RE.match(path.stem)
    if not m:
        return None
    try:
        ts = datetime.strptime(m["d"] + m["t"], "%Y%m%d%H%M%S")
    except ValueError:
        return None
    return {"camera_id": m["cam"], "name": m["loc"].replace("-", " "),
            "direction": m["dir"].replace("-", " "), "timestamp": ts, "path": path}


def index_image_folder(image_dir: str | Path) -> pd.DataFrame:
    """List every usable image under `image_dir` (any nesting depth) as a table:
    camera_id, name, direction, timestamp, path. No image is opened."""
    rows = []
    for path in Path(image_dir).rglob("*"):
        if path.suffix.lower() in _IMG_EXT:
            info = parse_image_name(path)
            if info:
                rows.append(info)
            else:
                logger.warning("Skipping file with unexpected name: %s", path.name)
    if not rows:
        raise FileNotFoundError(f"No images named <id>_<location>_<direction>_<date>_<time> under {image_dir}")
    idx = pd.DataFrame(rows).sort_values(["camera_id", "timestamp"]).reset_index(drop=True)
    idx["camera_id"] = idx["camera_id"].astype(str)
    return idx


def infer_frame_interval(index: pd.DataFrame) -> int:
    """Typical minutes between consecutive frames of a camera, snapped to a
    round value (the BMA export is ~10 minutes)."""
    gaps = index.groupby("camera_id")["timestamp"].diff().dt.total_seconds().dropna() / 60
    med = float(gaps.median()) if len(gaps) else FRAME_INTERVAL_MIN
    return min([1, 2, 5, 10, 15, 20, 30, 60], key=lambda v: abs(v - med))


def build_camera_metadata_from_images(index: pd.DataFrame,
                                      existing: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Camera table for the real dataset, taken from the folder itself.

    File names give id, location and direction but NOT coordinates, so
    lat/lon start empty. Fill them in data/cameras.csv (for example from the
    BMA camera list); coordinates you have already filled in are preserved
    when the pipeline is re-run.
    """
    cams = (index.groupby("camera_id").agg(name=("name", "first"), direction=("direction", "first"),
                                           n_images=("path", "size")).reset_index())
    cams["zone"] = cams["name"]
    cams["lat"], cams["lon"] = np.nan, np.nan
    if existing is not None and {"camera_id", "lat", "lon"} <= set(existing.columns):
        known = existing.astype({"camera_id": str}).set_index("camera_id")[["lat", "lon"]].dropna()
        cams["lat"] = cams["camera_id"].map(known["lat"])
        cams["lon"] = cams["camera_id"].map(known["lon"])
    cams = cams[["camera_id", "name", "direction", "zone", "lat", "lon", "n_images"]]
    # Keep anything fetch_camera_coords.py added (English name, coordinate source).
    if existing is not None:
        extra = [c for c in existing.columns if c not in cams.columns]
        if extra:
            cams = cams.merge(existing.astype({"camera_id": str})[["camera_id"] + extra],
                              on="camera_id", how="left")
    return cams


def extract_from_image_folder(index: pd.DataFrame, vision_fn: Callable[[Path, str], str],
                              limit_per_camera: Optional[int] = None,
                              cache_path: Path = VISION_CACHE_JSONL) -> list[str]:
    """Run a REAL vision model over the indexed images.

    Parameters
    ----------
    index            : table from `index_image_folder`.
    vision_fn        : your function `(image_path, prompt) -> raw JSON text`.
                       Wrap whichever GenAI vision SDK the course allows.
    limit_per_camera : process only the first N frames of each camera. Use a
                       small number first -- the full dataset is ~61,000 API
                       calls -- then raise it; finished frames are not redone.
    cache_path       : every answer is appended here immediately, so a run
                       that crashes or hits a rate limit RESUMES where it
                       stopped instead of paying for the same images again.

    Returns raw JSON strings that go through exactly the same cleansing as
    the simulated responses.
    """
    cache: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                cache[rec["file"]] = rec["response"]
            except (json.JSONDecodeError, KeyError):
                continue
    todo = index.groupby("camera_id").head(limit_per_camera) if limit_per_camera else index
    logger.info("%d images selected, %d already in cache", len(todo),
                sum(p.name in cache for p in todo["path"]))
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    raw: list[str] = []
    started, new_calls = time.monotonic(), 0
    with cache_path.open("a", encoding="utf-8") as fh:
        for n, row in enumerate(todo.itertuples(), 1):
            key = row.path.name
            if key not in cache:
                try:
                    text = vision_fn(row.path, VISION_PROMPT)
                except Exception as exc:  # one bad frame must not kill the run
                    logger.warning("Vision call failed for %s: %s", key, exc)
                    continue
                cache[key] = text
                new_calls += 1
                fh.write(json.dumps({"file": key, "response": text}, ensure_ascii=False) + "\n")
                fh.flush()
            text = cache[key]
            try:
                obj = json.loads(text[text.find("{"): text.rfind("}") + 1])
                if not isinstance(obj, dict):
                    raise ValueError("not a JSON object")
            except (json.JSONDecodeError, ValueError):
                raw.append(text)          # counted as malformed by the parser
                continue
            obj["camera_id"] = row.camera_id                       # file name wins
            obj["timestamp"] = row.timestamp.strftime("%Y-%m-%dT%H:%M:%S")
            raw.append(json.dumps(obj))
            if n % 200 == 0 and new_calls:
                per_img = (time.monotonic() - started) / new_calls
                logger.info("  %d / %d images | %.2f s per image | about %.0f min left",
                            n, len(todo), per_img, per_img * (len(todo) - n) / 60)
    return raw


# ---------------------------------------------------------------------------
# 4. Cleansing & structuring
# ---------------------------------------------------------------------------
def parse_raw_responses(raw: Iterable[str]) -> pd.DataFrame:
    """Parse raw JSON strings into a DataFrame, discarding unparseable ones."""
    records, bad = [], 0
    for line in raw:
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
            else:
                bad += 1
        except (json.JSONDecodeError, TypeError):
            bad += 1
    logger.info("Parsed %d responses, discarded %d malformed", len(records), bad)
    df = pd.DataFrame.from_records(records)
    df.attrs["n_malformed"] = bad
    return df


def _coerce_count(value) -> float:
    """'approx. 23 vehicles' -> 23.0 ; None / garbage -> NaN."""
    if value is None or isinstance(value, bool):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"-?\d+(?:\.\d+)?", str(value))
    return float(m.group()) if m else np.nan


def _normalise_condition(value) -> str:
    """Map any spelling variant onto CANONICAL_CONDITIONS (else 'unknown')."""
    key = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    return key if key in CANONICAL_CONDITIONS else "unknown"


def _parse_timestamp(series: pd.Series, interval_min: int = FRAME_INTERVAL_MIN) -> pd.Series:
    """Parse mixed-format timestamps to naive Bangkok-local datetimes, snapped
    down to the frame grid (06:21:00 -> 06:20 on a 10-minute grid)."""
    s = series.astype(str).str.strip()
    iso = pd.to_datetime(s.str.replace(r"(Z|[+-]\d{2}:?\d{2})$", "", regex=True),
                         format="ISO8601", errors="coerce")
    dmy = pd.to_datetime(s, format="%d/%m/%Y %H:%M", errors="coerce")
    return iso.fillna(dmy).dt.floor(f"{interval_min}min")


def clean_cctv_data(raw_df: pd.DataFrame, cameras: pd.DataFrame,
                    interval_min: int = FRAME_INTERVAL_MIN) -> tuple[pd.DataFrame, dict]:
    """Cleanse the parsed responses into the final structured table.

    Steps
    -----
    1. Type coercion      : timestamps, numeric counts, canonical conditions.
    2. Validity filtering : unknown camera ids, unparseable timestamps.
    3. De-duplication     : one row per (camera_id, timestamp).
    4. Outlier masking    : negative counts and counts far above what the
                            camera has ever plausibly seen become NaN
                            (per-camera rule: > 2.5 x its 99th percentile, so
                            genuine gridlock peaks are never masked).
    5. Regular time grid  : every camera gets a row for every frame slot;
                            dropped frames appear as NaN with is_missing=True.

    Missing counts are deliberately LEFT as NaN: the Kalman filter in
    predictive_engine.py handles gaps natively (it just skips the update
    step), which is more principled than interpolating here.

    Returns (clean_df, quality_report).
    """
    df = raw_df.copy()
    report = {"raw_rows": len(df), "malformed_json": raw_df.attrs.get("n_malformed", 0)}

    # 1. coercion ------------------------------------------------------------
    df["camera_id"] = df["camera_id"].astype(str)
    df["timestamp"] = _parse_timestamp(df["timestamp"], interval_min)
    df["vehicle_count"] = df["vehicle_count"].map(_coerce_count)
    df["environmental_condition"] = df["environmental_condition"].map(_normalise_condition)
    df["confidence"] = pd.to_numeric(df.get("confidence"), errors="coerce")

    # 2. validity ------------------------------------------------------------
    valid = df["timestamp"].notna() & df["camera_id"].isin(cameras["camera_id"])
    report["invalid_rows"] = int((~valid).sum())
    df = df[valid]

    # 3. duplicates ----------------------------------------------------------
    before = len(df)
    df = df.drop_duplicates(["camera_id", "timestamp"], keep="first")
    report["duplicates_removed"] = before - len(df)

    # 4. outliers ------------------------------------------------------------
    report["null_counts"] = int(df["vehicle_count"].isna().sum())
    p99 = df.groupby("camera_id")["vehicle_count"].transform(lambda s: s.quantile(0.99))
    outlier = (df["vehicle_count"] < 0) | (df["vehicle_count"] > 2.5 * p99.clip(lower=10))
    report["outliers_masked"] = int(outlier.sum())
    df.loc[outlier, "vehicle_count"] = np.nan

    # 5. regular grid --------------------------------------------------------
    grid = pd.date_range(df["timestamp"].min(), df["timestamp"].max(),
                         freq=f"{interval_min}min")
    full = pd.MultiIndex.from_product([cameras["camera_id"], grid],
                                      names=["camera_id", "timestamp"])
    df = df.set_index(["camera_id", "timestamp"]).reindex(full).reset_index()
    df["is_missing"] = df["vehicle_count"].isna()
    # A dropped frame has no label; carry the neighbouring frame's label over.
    df["environmental_condition"] = (df["environmental_condition"].replace("unknown", np.nan)
                                     .groupby(df["camera_id"]).transform(lambda s: s.ffill().bfill())
                                     .fillna("clear"))
    report["final_rows"] = len(df)
    report["missing_after_clean_pct"] = round(100 * df["is_missing"].mean(), 2)

    cols = ["timestamp", "camera_id", "vehicle_count", "environmental_condition",
            "confidence", "is_missing"]
    return df[cols].sort_values(["camera_id", "timestamp"]).reset_index(drop=True), report


# ---------------------------------------------------------------------------
# 5. Orchestration
# ---------------------------------------------------------------------------
def run_pipeline(image_dir: Optional[str] = None,
                 vision_fn: Optional[Callable[[Path, str], str]] = None,
                 limit_per_camera: Optional[int] = None,
                 save: bool = True) -> tuple[pd.DataFrame, dict]:
    """Run Component 1 end to end and (optionally) write the CSVs to data/.

    * No arguments           -> fully simulated run (100 cameras x 3 days).
    * image_dir + vision_fn  -> your real images through your vision model.
                                data/cameras.csv is rebuilt from the folder
                                and the frame interval is measured from the
                                file names (about 10 minutes for this dataset).
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if image_dir and vision_fn:
        index = index_image_folder(image_dir)
        interval = infer_frame_interval(index)
        existing = pd.read_csv(CAMERAS_CSV) if CAMERAS_CSV.exists() else None
        cameras = build_camera_metadata_from_images(index, existing)
        logger.info("Found %d images from %d cameras, one frame every ~%d min",
                    len(index), len(cameras), interval)
        raw = extract_from_image_folder(index, vision_fn, limit_per_camera)
        truth = None
    else:
        # A camera table left over from a real-image run does not fit the simulator.
        cameras = load_camera_metadata() if CAMERAS_CSV.exists() else None
        if cameras is None or "capacity" not in cameras.columns:
            cameras = build_camera_metadata()
        interval = FRAME_INTERVAL_MIN
        truth = simulate_ground_truth(cameras)
        raw = generate_raw_responses(truth)

    clean, report = clean_cctv_data(parse_raw_responses(raw), cameras, interval)
    report["source"] = "real_images" if truth is None else "simulated"
    report["frame_interval_min"] = interval
    report["cameras_without_coordinates"] = int(cameras["lat"].isna().sum())

    if save and truth is None:
        cameras.to_csv(CAMERAS_CSV, index=False, encoding="utf-8-sig")   # Excel-friendly Thai
        CCTV_RAW_JSONL.write_text("\n".join(raw), encoding="utf-8")
        clean.to_csv(CCTV_CLEAN_CSV, index=False)
    elif save:
        # simulated run: keep it away from the real files
        sim_dir = DATA_DIR / "simulated"
        sim_dir.mkdir(exist_ok=True)
        cameras.to_csv(sim_dir / CAMERAS_CSV.name, index=False, encoding="utf-8-sig")
        (sim_dir / CCTV_RAW_JSONL.name).write_text("\n".join(raw), encoding="utf-8")
        clean.to_csv(sim_dir / CCTV_CLEAN_CSV.name, index=False)
        truth.to_csv(sim_dir / GROUND_TRUTH_CSV.name, index=False)
    return clean, report


if __name__ == "__main__":
    import sys
    if "--simulate" not in sys.argv:
        print("This file is the cleaning step. To rebuild the real data run:  python run_real.py\n"
              "(To try the pipeline on simulated traffic instead: python data_engineering.py --simulate,\n"
              " which writes to data/simulated/ and leaves the real data alone.)")
        sys.exit(0)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    clean_df, quality = run_pipeline()
    print("\nData-quality report:")
    for k, v in quality.items():
        print(f"  {k:26s} {v}")
    print("\nClean CCTV table:")
    print(clean_df.head(8).to_string(index=False))
