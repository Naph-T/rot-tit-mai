"""
apply_count_model.py -- better vehicle counts from the YOLO boxes
=======================================================================
Rot Tit Mai? (Bangkok traffic from the BMA cameras)

The plain YOLO count (run_real.py) misses a lot: cars called "cell phone" or
"boat" in the rain, riders found without their motorcycle, small far cars.
We hand-counted 158 photos (count_check/) and fitted a small Poisson model
that turns everything YOLO saw in a photo (all labels, all confidence levels,
image brightness/sharpness) into a vehicle count. Tested on cameras it had
not seen, it cut the average error from 8.3 to about 4.8 vehicles per photo.

    detect_all.py  -> data/detections_all.jsonl  (all YOLO boxes per photo)
    this file      -> data/count_cache.jsonl, data/cctv_raw.jsonl, data/cctv_clean.csv

Blank (pure white) frames from camera glitches become missing, not 0.
data/cameras.csv and data/vision_cache.jsonl (the old plain counts) are not touched.

usage:  python apply_count_model.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import data_engineering as de

HERE = Path(__file__).resolve().parent
CHECK = HERE / "count_check"
DETECTIONS = de.DATA_DIR / "detections_all.jsonl"
COUNT_CACHE = de.DATA_DIR / "count_cache.jsonl"

VEH = {"car", "motorcycle", "bus", "truck", "bicycle"}
ODD = {"train", "boat", "cell phone", "suitcase", "airplane"}   # labels YOLO gives vehicles in bad photos
TWO_WHEEL = {"motorcycle", "bicycle"}


def overlap_of(a, b):
    """share of box a covered by box b"""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0


def lone_riders(d, conf=0.15):
    """people that are not on a detected motorcycle/bicycle (= rider whose bike YOLO missed)"""
    wheels = [x["box"] for x in d if x["conf"] >= 0.05 and x["cls"] in TWO_WHEEL]
    return sum(p["cls"] == "person" and p["conf"] >= conf and not any(overlap_of(p["box"], w) > 0.2 for w in wheels)
               for p in d)


def features(d, brightness, contrast, sharpness):
    """Same numbers as count_check/evaluate_counters.py (without the extra TTA / 960 runs)."""
    f = {f"veh_{t}": sum(x["cls"] in VEH and x["conf"] >= t for x in d) for t in (0.05, 0.15, 0.3, 0.5)}
    for c in ["car", "motorcycle", "bus", "truck"]:
        f[f"{c}_15"] = sum(x["cls"] == c and x["conf"] >= 0.15 for x in d)
    f["odd_15"] = sum(x["cls"] in ODD and x["conf"] >= 0.15 for x in d)
    f["person_15"] = sum(x["cls"] == "person" and x["conf"] >= 0.15 for x in d)
    f["riders_15"] = lone_riders(d)
    f["veh_area"] = sum((x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1])
                        for x in d if x["cls"] in VEH and x["conf"] >= 0.15) / (352 * 288)
    f.update(brightness=brightness, contrast=contrast, sharpness=sharpness)
    return f


def make_model():
    return make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=2000))


def training_table():
    idx = pd.read_csv(CHECK / "index.csv", dtype={"camera_id": str})
    dets = json.load(open(CHECK / "detections.json", encoding="utf-8"))
    truth = {p["id"]: p["final"] for p in json.load(open(CHECK / "truth.json", encoding="utf-8"))["photos"]}
    rows = []
    for r in idx.itertuples():
        t = truth.get(r.id)
        if not t or not t.get("usable", True):
            continue
        rec = dets[r.id]
        rows.append({"camera_id": r.camera_id, "truth": t["total"], "old": r.yolo_count,
                     **features(rec["s640"], rec["brightness"], rec["contrast"], rec["sharpness"])})
    return pd.DataFrame(rows)


def main():
    if not DETECTIONS.exists():
        sys.exit("data/detections_all.jsonl is missing: run python detect_all.py first")

    # 1. fit on the hand counts, and check it on cameras it has not seen
    train = training_table()
    cols = [c for c in train.columns if c not in ("camera_id", "truth", "old")]
    X, y = train[cols].to_numpy(float), train["truth"].to_numpy(float)
    cv = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, train["camera_id"]):
        cv[te] = make_model().fit(X[tr], y[tr]).predict(X[te])
    print(f"hand-counted photos: {len(y)}  average error  old count {np.abs(train['old'] - y).mean():.1f}"
          f"  ->  new count {np.abs(cv - y).mean():.1f} vehicles (tested on unseen cameras)")
    model = make_model().fit(X, y)
    lo, hi = X.min(axis=0), X.max(axis=0)   # keep inputs inside what the model has seen

    # 2. predict every photo
    index = de.index_image_folder(HERE / "cctv_images")
    wanted = set(index["path"].map(lambda p: p.name))
    old = {}
    for line in de.VISION_CACHE_JSONL.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        old[rec["file"]] = json.loads(rec["response"])
    files, feats, blank = [], [], []
    for line in DETECTIONS.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if rec["file"] not in wanted:
            continue
        d = [{"cls": b[0], "conf": b[1], "box": b[2:]} for b in rec["boxes"]]
        files.append(rec["file"])
        blank.append(rec["blank"])
        feats.append(features(d, rec["brightness"], rec["contrast"], rec["sharpness"]))
    F = np.clip(pd.DataFrame(feats)[cols].to_numpy(float), lo, hi)
    pred = model.predict(F)
    missing = wanted - set(files)
    print(f"photos: {len(wanted)}  with detections: {len(files)}  blank -> missing: {sum(blank)}"
          f"  no detections (-> missing): {len(missing)}")

    with COUNT_CACHE.open("w", encoding="utf-8") as fh:
        for f, p, b in zip(files, pred, blank):
            o = old.get(f, {})
            resp = {"vehicle_count": None if b else round(float(p), 1),
                    "environmental_condition": o.get("environmental_condition", "unknown"),
                    "confidence": o.get("confidence"), "blank_frame": b,
                    "plain_yolo_count": o.get("vehicle_count")}
            fh.write(json.dumps({"file": f, "response": json.dumps(resp)}, ensure_ascii=False) + "\n")

    # 3. same cleaning as before (outliers, duplicates, regular 10-minute grid)
    def no_new_calls(path, prompt):
        raise RuntimeError("photo has no detections")

    raw = de.extract_from_image_folder(index, no_new_calls, cache_path=COUNT_CACHE)
    cameras = pd.read_csv(de.CAMERAS_CSV, dtype={"camera_id": str})
    clean, report = de.clean_cctv_data(de.parse_raw_responses(raw), cameras, de.infer_frame_interval(index))
    de.CCTV_RAW_JSONL.write_text("\n".join(raw), encoding="utf-8")
    clean.to_csv(de.CCTV_CLEAN_CSV, index=False)
    for k, v in report.items():
        print(f"  {k:26s} {v}")
    print(f"saved {de.CCTV_CLEAN_CSV}")


if __name__ == "__main__":
    main()
