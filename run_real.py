"""
run_real.py -- count the vehicles in every CCTV photo
=======================================================================
Rot Tit Mai? (Bangkok traffic from the BMA cameras)

Counts vehicles in every image of the BMA dataset with a local object
detector (YOLO, pretrained on COCO) and feeds the result into the
cleaning step in data_engineering.py.

    cctv_images/cctv_images/<camera>/<camera>_<place>_<direction>_<date>_<time>.jpg
            │
            ▼  yolo_vision_fn()  -> {"vehicle_count": 17, "environmental_condition": "night", ...}
            ▼  data_engineering.run_pipeline()  (parse, cleanse, regular time grid)
            ▼
    data/cameras.csv, data/cctv_clean.csv
            ▼  fetch_camera_coords.py   (lat / lon from the BMA camera map)
            ▼  dynamic_scraper.py       (Playwright: weather for the same dates)
            ▼  fetch_nearby_places.py   (OpenStreetMap: stations, schools, malls nearby)
            ▼  predictive_engine.py ──► app.py

WHY A LOCAL MODEL FOR COUNTING (and where GenAI fits)
-----------------------------------------------------
* ~61,000 images: a local detector is free, needs no API key, cannot be
  rate-limited and gives the same answer every time it is re-run.
* `environmental_condition` here is a simple brightness rule (night / glare /
  shadow / clear). Rain and wet roads cannot be told from brightness; those
  labels are the job for a GenAI vision model on a sample of frames.

USAGE (run from the project folder)
-----------------------------------
    pip install ultralytics
    python run_real.py --limit 20     # trial: first 20 frames of each camera
    python run_real.py                # everything (finished frames are skipped)

Results are saved image by image in data/vision_cache.jsonl, so you can stop
with Ctrl+C and continue later. To start over with another model, delete
that file.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

import data_engineering as de

logger = logging.getLogger("run_real")

# COCO class ids that count as a vehicle on the road.
VEHICLE_CLASSES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def classify_condition(rgb: np.ndarray) -> str:
    """Rough scene label from pixel brightness only.

    night  : dark frame overall
    glare  : daytime frame with a large blown-out (near-white) area
    shadow : daytime frame that is mostly dark with some bright patches
    clear  : everything else
    """
    gray = rgb.mean(axis=2)
    mean, blown, dark = gray.mean(), (gray > 245).mean(), (gray < 50).mean()
    if mean < 70:
        return "night"
    if blown > 0.08:
        return "glare"
    if dark > 0.35:
        return "shadow"
    return "clear"


def make_yolo_vision_fn(weights: str = "yolov8n.pt", confidence: float = 0.25):
    """Build the `vision_fn(image_path, prompt) -> JSON text` that
    data_engineering.run_pipeline expects, backed by a YOLO detector.

    The model is loaded once here and reused for every image. The first run
    downloads the weights file (a few MB) automatically.
    """
    from ultralytics import YOLO          # imported here so --help works without it
    model = YOLO(weights)

    def vision_fn(image_path: Path, prompt: str) -> str:
        # Open with PIL (not OpenCV): OpenCV cannot read Thai file names on Windows.
        with Image.open(image_path) as im:
            rgb = np.asarray(im.convert("RGB"))
        # Ultralytics expects BGR channel order for numpy input.
        result = model.predict(rgb[:, :, ::-1], conf=confidence, imgsz=640, verbose=False)[0]
        classes = result.boxes.cls.tolist()
        scores = result.boxes.conf.tolist()
        keep = [(int(c), s) for c, s in zip(classes, scores) if int(c) in VEHICLE_CLASSES]
        by_type: dict[str, int] = {}
        for c, _ in keep:
            by_type[VEHICLE_CLASSES[c]] = by_type.get(VEHICLE_CLASSES[c], 0) + 1
        return json.dumps({
            "vehicle_count": len(keep),
            "environmental_condition": classify_condition(rgb),
            "confidence": round(float(np.mean([s for _, s in keep])), 2) if keep else None,
            "by_type": by_type,
        })

    return vision_fn


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    ap = argparse.ArgumentParser(description="Count vehicles in the real CCTV images")
    # Defaults point next to this script, so it works from any current folder.
    here = Path(__file__).resolve().parent
    ap.add_argument("--images", default=str(here / "cctv_images"),
                    help="folder that contains the camera folders")
    ap.add_argument("--limit", type=int, default=None, help="only the first N frames per camera")
    ap.add_argument("--weights", default="yolo11s.pt",
                    help="yolo11s.pt (used for the project, ~0.12 s per image on CPU); "
                         "yolov8n.pt is faster but misses more vehicles")
    ap.add_argument("--conf", type=float, default=0.15,
                    help="detection confidence threshold; lower (e.g. 0.15) finds more small "
                         "vehicles and motorcycles but also more false alarms")
    args = ap.parse_args()
    if not Path(args.weights).exists() and (here / args.weights).exists():
        args.weights = str(here / args.weights)      # reuse the weights already downloaded here

    clean, report = de.run_pipeline(image_dir=args.images,
                                    vision_fn=make_yolo_vision_fn(args.weights, args.conf),
                                    limit_per_camera=args.limit)
    print("\nData-quality report:")
    for k, v in report.items():
        print(f"  {k:28s} {v}")
    print("\nAverage vehicles per frame, by hour of day:")
    print(clean.groupby(clean["timestamp"].dt.hour)["vehicle_count"].mean().round(1).to_string())
    print(f"\nSaved {de.CCTV_CLEAN_CSV} and {de.CAMERAS_CSV}")
