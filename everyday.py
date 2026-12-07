"""
everyday.py -- shared code for the dashboard pages (views/*.py)

Loads the data once (the analysis takes about a minute the first time) and
has the small helpers that turn congestion numbers into plain words, like
"usually busy 16:00-18:00".
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import data_engineering as de
import dynamic_scraper as ds
import predictive_engine as pe

HERE = Path(__file__).resolve().parent
# The full photo folder (1.5 GB) only exists on our own computers. Online (Streamlit Cloud) the app
# uses photo_sample/: one photo per camera per hour on Mon 31 Aug, with the boxes already found.
SAMPLE_DIR = HERE / "photo_sample"
SAMPLE_DAY = "2026-08-31"
USING_SAMPLE = not (HERE / "cctv_images").exists() or os.environ.get("RTM_PHOTO_SAMPLE") == "1"
IMAGE_DIR = SAMPLE_DIR if USING_SAMPLE else HERE / "cctv_images"
NEARBY_CSV = de.DATA_DIR / "camera_nearby.csv"

DAY_START, DAY_END = pe.DAY_START_H, pe.DAY_END_H   # 06:00-18:00 (the counter is bad after dark)
BIN = pe.PROFILE_BIN_MIN                            # typical day in 30-minute steps

# Congestion 0-1 -> words. Each camera is measured against its own quietest
# and busiest moments, so "busy" means busy for that road.
# The cut-offs are roughly the bottom third and the top quarter of all values.
QUIET_BELOW, BUSY_FROM = 0.35, 0.65
LEVELS = ["Quiet", "Moderate", "Busy"]
LEVEL_COLOR = {"Quiet": "#2a78d6", "Moderate": "#e8a33d", "Busy": "#d03b3b", "No data": "#c3c2b7"}
GREY = "#898781"
RAIN_BAND = "rgba(42,120,214,0.16)"
DARK_BAND = "rgba(137,135,129,0.20)"
MARGIN = dict(l=10, r=10, t=10, b=10)
WALK_M_PER_MIN = 80


def level(x: float) -> str:
    if x is None or pd.isna(x):
        return "No data"
    if x < QUIET_BELOW:
        return "Quiet"
    return "Busy" if x >= BUSY_FROM else "Moderate"


def hhmm(minutes: int) -> str:
    minutes = int(minutes)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def walk(metres: float) -> str:
    mins = max(1, round(metres / WALK_M_PER_MIN))
    return f"{metres:,.0f} m, about {mins} min on foot"


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def engine() -> pe.EngineResult:
    if not ds.WEATHER_CSV.exists():
        ds.get_weather_data()
    return pe.run_engine()


def _clean_en(name) -> str | None:
    if not isinstance(name, str) or not name.strip():
        return None
    name = re.sub(r"^\d+/\d+\s*", "", name)        # leftovers like "17/5000 " in the BMA list
    return re.sub(r"\s+", " ", name).strip()


@st.cache_data(show_spinner=False)
def cameras() -> pd.DataFrame:
    cams = engine().cameras.copy()
    if "name_en" not in cams.columns:
        cams["name_en"] = np.nan
    cams["name_en"] = cams["name_en"].map(_clean_en)
    cams["title"] = cams["name_en"].fillna(cams["name"])
    cams["label"] = cams["title"] + " · " + cams["direction"]
    if NEARBY_CSV.exists():
        cams = cams.merge(pd.read_csv(NEARBY_CSV, dtype={"camera_id": str}), on="camera_id", how="left")
    return cams.sort_values("title").reset_index(drop=True)


def cam_label(camera_id: str) -> str:
    return _labels().get(camera_id, camera_id)


def short_name(camera_id: str, width: int = 28) -> str:
    """Short name for chart axes: 'Ratchada-Sutthisan Interse… (118)'."""
    title = _titles().get(camera_id, camera_id)
    title = title if len(title) <= width else title[:width - 1].rstrip() + "…"
    return f"{title} ({camera_id})"


@st.cache_data(show_spinner=False)
def _titles() -> dict:
    c = cameras()
    return dict(zip(c["camera_id"], c["title"]))


@st.cache_data(show_spinner=False)
def _labels() -> dict:
    c = cameras()
    return dict(zip(c["camera_id"], c["label"]))


@st.cache_data(show_spinner=False)
def profile() -> pd.DataFrame:
    """Typical day per camera: average congestion in each 30-minute step,
    separately for weekdays and weekends (daytime only)."""
    d = engine().data
    d = d[~d["is_dark"] & d["congestion"].notna()].copy()
    d["minute"] = d["tod_bin"] * BIN
    d["day_type"] = np.where(d["is_weekend"], "Weekend", "Weekday")
    p = (d.groupby(["camera_id", "day_type", "minute"])
         .agg(congestion=("congestion", "mean"), vehicles=("count_smoothed", "mean"),
              days=("date", "nunique")).reset_index())
    p["level"] = p["congestion"].map(level)
    return p


def n_days(day_type: str) -> int:
    d = engine().data
    return int(d.loc[d["is_weekend"] == (day_type == "Weekend"), "date"].nunique())


# ---------------------------------------------------------------------------
# turning a typical day into words
# ---------------------------------------------------------------------------
def stretches(minutes) -> list[tuple[int, int]]:
    """[420, 450, 480, 600] -> [(420, 510), (600, 630)]  (start, end) in minutes."""
    out = []
    for m in sorted(minutes):
        if out and m == out[-1][1]:
            out[-1] = (out[-1][0], m + BIN)
        else:
            out.append((m, m + BIN))
    return out


def say_times(spans) -> str:
    parts = [f"{hhmm(a)}–{hhmm(b)}" for a, b in spans]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def describe_day(day: pd.Series) -> str:
    """day: congestion indexed by minute -> one or two plain sentences."""
    day = day.dropna()
    if day.empty:
        return "Not enough photos from this camera to say."
    busy = stretches(day.index[day >= BUSY_FROM])
    quiet = stretches(day.index[day < QUIET_BELOW])
    if busy:
        text = f"Usually busy {say_times(busy)}."
    else:
        text = f"Never really jammed in the daytime. Worst around {hhmm(day.idxmax())}."
    if quiet:
        text += f" Quiet {say_times(quiet)}."
    else:
        text += f" Calmest around {hhmm(day.idxmin())}."
    return text


def nearby_lines(row: pd.Series) -> list[str]:
    """What's around a junction, from OpenStreetMap."""
    lines = []
    if pd.notna(row.get("station_m")):
        line = row.get("station_line")
        line = "" if line in (None, "Rail") or pd.isna(line) else f"{line} "
        lines.append(f"🚆 Nearest train: **{line}{row['station']}**, {walk(row['station_m'])}")
    for kind, icon in [("school", "🏫"), ("mall", "🛍️"), ("market", "🧺"), ("hospital", "🏥")]:
        n = row.get(f"{kind}s_500m")
        if pd.notna(n) and n > 0:
            names = row.get(f"{kind}_names")
            names = f": {names}" if isinstance(names, str) and names else ""
            lines.append(f"{icon} {int(n)} {kind}{'s' if n > 1 else ''} within 500 m{names}")
    return lines


# ---------------------------------------------------------------------------
# the photos
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def photos(camera_id: str) -> pd.DataFrame:
    """Every photo of one camera: time slot -> file path."""
    folder = IMAGE_DIR / str(camera_id)
    rows = []
    if folder.exists():
        for p in folder.glob("*.jpg"):
            info = de.parse_image_name(p)
            if info:
                rows.append({"taken": pd.Timestamp(info["timestamp"]), "path": str(p), "file": p.name})
    df = pd.DataFrame(rows, columns=["taken", "path", "file"])
    df["slot"] = df["taken"].dt.floor(f"{pe.FRAME_INTERVAL_MIN}min")
    return df.sort_values("taken").reset_index(drop=True)


COUNT_CACHE_JSONL = de.DATA_DIR / "count_cache.jsonl"   # corrected counts (apply_count_model.py)


def _read_cache(path) -> dict:
    out = {}
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    out[rec["file"]] = json.loads(rec["response"])
                except (json.JSONDecodeError, KeyError, AttributeError):
                    continue
    return out


@st.cache_data(show_spinner=False)
def detections() -> dict:
    """Per photo: count = our corrected estimate (None for a blank frame), blank = camera glitch,
    by_type = what plain YOLO picked out by itself (before the correction)."""
    plain, fixed = _read_cache(de.VISION_CACHE_JSONL), _read_cache(COUNT_CACHE_JSONL)
    out = {}
    for f, p in plain.items():
        c = fixed.get(f)
        out[f] = {"count": c["vehicle_count"] if c else p.get("vehicle_count"),
                  "blank": bool(c and c.get("blank_frame")),
                  "by_type": p.get("by_type") or {}}
    return out


BOX_COLORS = {"small": "#2a78d6", "large": "#1f9d55", "odd": "#e08a00"}   # car/motorcycle, bus/truck, other label
_ODD_LABELS = {"train", "boat", "cell phone", "suitcase", "airplane"}   # what YOLO calls cars in bad photos


@st.cache_resource(show_spinner=False)
def _yolo():
    from ultralytics import YOLO
    return YOLO(str(HERE / "yolo11s.pt"))


BOX_ZOOM = 3   # photos are enlarged 3x before YOLO looks at them


def find_boxes(model, path) -> list:
    """YOLO on one photo, enlarged 3x and with test-time augmentation (finds about twice as many
    cars in a jam as the plain run). Returns [label, x1, y1, x2, y2] in the photo's own pixels."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    big = im.resize((im.width * BOX_ZOOM, im.height * BOX_ZOOM), Image.LANCZOS)
    r = model.predict(np.asarray(big)[:, :, ::-1], conf=0.10, imgsz=960, augment=True,
                      agnostic_nms=True, verbose=False)[0]
    return [[model.names[int(c)], *[round(v / BOX_ZOOM, 1) for v in b]]
            for c, b in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist())]


@st.cache_data(show_spinner=False)
def _saved_boxes() -> dict:
    f = SAMPLE_DIR / "boxes.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


@st.cache_data(show_spinner=False, max_entries=200)
def boxed_photo(path: str):
    """The photo with a box around each vehicle YOLO found (saved boxes for the sample photos,
    otherwise YOLO runs now). Returns (image, {"car": n, ...}, n_other_label), or None if YOLO
    can't run here."""
    from PIL import Image, ImageDraw
    boxes = _saved_boxes().get(Path(path).name)
    if boxes is None:
        try:
            boxes = find_boxes(_yolo(), path)
        except Exception:
            return None
    im = Image.open(path).convert("RGB")
    big = im.resize((im.width * BOX_ZOOM, im.height * BOX_ZOOM), Image.LANCZOS)
    draw, by_type, odd = ImageDraw.Draw(big), {}, 0
    for name, *b in boxes:
        b = [v * BOX_ZOOM for v in b]
        if name in ("car", "motorcycle", "bicycle"):
            color = BOX_COLORS["small"]
        elif name in ("bus", "truck"):
            color = BOX_COLORS["large"]
        elif name in _ODD_LABELS:
            color, odd = BOX_COLORS["odd"], odd + 1
        else:
            continue
        if name not in _ODD_LABELS:
            by_type[name] = by_type.get(name, 0) + 1
        draw.rectangle(b, outline=color, width=4)
    return big, by_type, odd


def say_vehicles(by_type: dict) -> str:
    if not by_type:
        return "nothing"
    plural = {"car": "cars", "motorcycle": "motorcycles", "bus": "buses", "truck": "trucks", "bicycle": "bicycles"}
    parts = [f"{by_type[k]} {plural[k] if by_type[k] > 1 else k}" for k in plural if by_type.get(k)]
    return ", ".join(parts)


def rain_spans(day) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Start/end of each stretch of rain on a given date."""
    w = engine().city_weather
    w = w[w["timestamp"].dt.date == day]
    step = pd.Timedelta(minutes=pe.FRAME_INTERVAL_MIN)
    spans, start, prev = [], None, None
    for t, wet in zip(w["timestamp"], w["rain"]):
        if wet and start is None:
            start = t
        if not wet and start is not None:
            spans.append((start, prev + step))
            start = None
        prev = t
    if start is not None:
        spans.append((start, prev + step))
    return spans


def shade_rain(fig, day, lo, hi) -> None:
    for a, b in rain_spans(day):
        a, b = max(a, lo), min(b, hi)
        if a < b:
            fig.add_vrect(x0=a, x1=b, fillcolor=RAIN_BAND, line_width=0, layer="below")
