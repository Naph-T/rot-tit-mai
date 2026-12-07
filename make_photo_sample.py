"""Makes photo_sample/ for the online version of the dashboard.

The full cctv_images folder is 1.5 GB, too big for GitHub. This copies one photo per camera per
hour (06:00-18:00) on Mon 31 Aug, and saves the boxes YOLO finds in each one, so the online
version can show boxes without installing YOLO.

    python make_photo_sample.py          (about 20 minutes on a laptop CPU)
"""
import json
import shutil
from pathlib import Path

import pandas as pd

import data_engineering as de
import everyday as ev

SRC = ev.HERE / "cctv_images"


def main():
    from ultralytics import YOLO
    model = YOLO(str(ev.HERE / "yolo11s.pt"))
    day = pd.Timestamp(ev.SAMPLE_DAY)
    hours = [day + pd.Timedelta(hours=h) for h in range(ev.DAY_START, ev.DAY_END + 1)]

    picked = []
    for folder in sorted(p for p in SRC.iterdir() if p.is_dir()):
        shots = []
        for p in folder.glob(f"*_{day:%Y%m%d}_*.jpg"):
            info = de.parse_image_name(p)
            if info:
                shots.append((pd.Timestamp(info["timestamp"]), p))
        for h in hours:
            near = [(abs(t - h), p) for t, p in shots if abs(t - h) <= pd.Timedelta(minutes=30)]
            if near:
                picked.append(min(near)[1])
    picked = list(dict.fromkeys(picked))
    print(f"{len(picked)} photos")

    if ev.SAMPLE_DIR.exists():
        shutil.rmtree(ev.SAMPLE_DIR)
    boxes = {}
    for i, p in enumerate(picked, 1):
        out = ev.SAMPLE_DIR / p.parent.name / p.name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        boxes[p.name] = ev.find_boxes(model, p)
        if i % 100 == 0:
            print(f"  {i}/{len(picked)}", flush=True)
    (ev.SAMPLE_DIR / "boxes.json").write_text(json.dumps(boxes, ensure_ascii=False), encoding="utf-8")
    mb = sum(f.stat().st_size for f in ev.SAMPLE_DIR.rglob("*") if f.is_file()) / 1e6
    print(f"done: {len(picked)} photos, {mb:.0f} MB in {ev.SAMPLE_DIR}")


if __name__ == "__main__":
    main()
