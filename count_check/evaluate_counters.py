"""Score vehicle-count methods against the hand-counted test set.

usage: python evaluate_counters.py <label_set dir> <truth.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

lab = Path(sys.argv[1])
idx = pd.read_csv(lab / "index.csv", dtype={"camera_id": str})
dets = json.load(open(lab / "detections.json"))
truth = {p["id"]: p for p in json.load(open(sys.argv[2]))["photos"]}

VEH = {"car", "motorcycle", "bus", "truck", "bicycle"}
ODD = {"train", "boat", "cell phone", "suitcase", "airplane"}
TWO_WHEEL = {"motorcycle", "bicycle"}


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def overlap_of(a, b):
    """share of box a covered by box b"""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0


def count(d, conf=0.15, odd=False, riders=False, dedup=False):
    boxes = [x for x in d if x["conf"] >= conf and (x["cls"] in VEH or (odd and x["cls"] in ODD))]
    if dedup:  # same object found twice as car + truck etc.
        boxes = sorted(boxes, key=lambda x: -x["conf"])
        kept = []
        for b in boxes:
            if all(iou(b["box"], k["box"]) < 0.6 for k in kept):
                kept.append(b)
        boxes = kept
    n = len(boxes)
    if riders:
        wheels = [x["box"] for x in d if x["conf"] >= 0.05 and x["cls"] in TWO_WHEEL]
        for p in d:
            if p["cls"] == "person" and p["conf"] >= conf:
                if not any(overlap_of(p["box"], w) > 0.2 for w in wheels):
                    n += 1
    return n


def features(rec, cfg="s640"):
    d = rec[cfg]
    f = {f"veh_{t}": sum(x["cls"] in VEH and x["conf"] >= t for x in d) for t in (0.05, 0.15, 0.3, 0.5)}
    for c in ["car", "motorcycle", "bus", "truck"]:
        f[f"{c}_15"] = sum(x["cls"] == c and x["conf"] >= 0.15 for x in d)
    f["odd_15"] = sum(x["cls"] in ODD and x["conf"] >= 0.15 for x in d)
    f["person_15"] = sum(x["cls"] == "person" and x["conf"] >= 0.15 for x in d)
    f["riders_15"] = count(d, 0.15, riders=True) - count(d, 0.15)
    f["veh_area"] = sum((x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1])
                        for x in d if x["cls"] in VEH and x["conf"] >= 0.15) / (352 * 288)
    f["tta_veh_15"] = sum(x["cls"] in VEH and x["conf"] >= 0.15 for x in rec["s640_tta"])
    f["s960_veh_15"] = sum(x["cls"] in VEH and x["conf"] >= 0.15 for x in rec["s960"])
    f.update(brightness=rec["brightness"], contrast=rec["contrast"], sharpness=rec["sharpness"])
    return f


rows = []
for r in idx.itertuples():
    t = truth.get(r.id)
    if not t or not t["final"] or not t["final"].get("usable", True):
        continue
    rec = dets[r.id]
    row = {"id": r.id, "kind": r.kind, "camera_id": r.camera_id, "rain": r.rain,
           "truth": t["final"]["total"], "truth_moving": t["final"]["total"] - t["final"].get("parked", 0),
           "a": t["a_total"], "b": t["b_total"], "cached": r.yolo_count}
    for cfg in ["s640", "s960", "s640_tta"]:
        for conf in [0.05, 0.10, 0.15, 0.25]:
            row[f"{cfg}|c{conf}"] = count(rec[cfg], conf)
        row[f"{cfg}|c0.15+odd"] = count(rec[cfg], 0.15, odd=True)
        row[f"{cfg}|c0.15+riders"] = count(rec[cfg], 0.15, riders=True)
        row[f"{cfg}|c0.15+odd+riders"] = count(rec[cfg], 0.15, odd=True, riders=True)
        row[f"{cfg}|c0.10+odd+riders+dedup"] = count(rec[cfg], 0.10, odd=True, riders=True, dedup=True)
    row.update({f"f_{k}": v for k, v in features(rec).items()})
    rows.append(row)
df = pd.DataFrame(rows)
print(f"usable photos with a hand count: {len(df)}  (of {len(idx)})")
agree = (df["a"] - df["b"]).abs()
print(f"hand counters agree within 2: {(agree <= 2).mean():.0%}; median gap {agree.median():.0f}; "
      f"mean truth {df['truth'].mean():.1f} vehicles")


def score(pred, name, y=df["truth"]):
    err = pred - y
    big = y >= 8
    return {"method": name, "MAE": err.abs().mean(), "median_AE": err.abs().median(),
            "bias": err.mean(), "rel_err": (err.abs() / y.clip(lower=1)).median(),
            "corr": np.corrcoef(pred, y)[0, 1],
            "collapsed_%": ((pred <= 0.25 * y) & big).sum() / max(big.sum(), 1) * 100,
            "MAE_rain": err[df["rain"]].abs().mean(), "MAE_collapsed_set": err[df["kind"] == "collapsed"].abs().mean()}


methods = [c for c in df.columns if "|" in c]
table = [score(df["cached"], "CURRENT (cached run)")] + [score(df[c], c) for c in methods]

# learned correction ("training" on the hand counts), camera-grouped 5-fold CV
X = df[[c for c in df.columns if c.startswith("f_")]].to_numpy(float)
y = df["truth"].to_numpy(float)
groups = df["camera_id"].to_numpy()
for name, make in [("LEARNED Poisson GLM", lambda: make_pipeline(StandardScaler(), PoissonRegressor(alpha=1.0, max_iter=2000))),
                   ("LEARNED boosted trees (poisson)", lambda: HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=8))]:
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
    df[name] = pred
    table.append(score(pd.Series(pred, index=df.index), name + " [CV]"))

res = pd.DataFrame(table).sort_values("MAE")
pd.set_option("display.width", 250)
print(res.round(2).to_string(index=False))
df.to_csv(lab / "scored.csv", index=False)
