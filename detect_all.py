"""
detect_all.py -- run the detector on every photo and keep ALL of its labels

run_real.py only kept car / motorcycle / bus / truck / bicycle. Looking at the
photos we found the detector often sees the vehicle but calls it something
else (a white car from above -> "cell phone", a bus -> "train"), or finds the
rider but not the motorcycle. To fix the counts we need everything it saw, so
this saves every box (confidence >= 0.03) plus a few simple image numbers
(brightness, contrast, sharpness) per photo.

    python detect_all.py          # about 2 hours on a laptop CPU, can be stopped and resumed

Output: data/detections_all.jsonl (one line per photo)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "detections_all.jsonl"


def image_stats(im: Image.Image) -> dict:
    gray = im.convert("L")
    g = np.asarray(gray, dtype=float)
    edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=float)
    small = np.asarray(gray.resize((88, 72)), dtype=float)
    return {"brightness": round(float(g.mean()), 1), "contrast": round(float(g.std()), 1),
            "sharpness": round(float(edges.var()), 1),
            "blank": bool(small.std() < 6)}     # flat white/grey frame from the camera


def main():
    from ultralytics import YOLO
    model = YOLO(str(HERE / "yolo11s.pt"))
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["file"])
            except (json.JSONDecodeError, KeyError):
                pass
    files = sorted((HERE / "cctv_images").rglob("*.jpg"))
    todo = [f for f in files if f.name not in done]
    print(f"{len(files)} photos, {len(done)} already done, {len(todo)} to go")
    start = time.monotonic()
    with OUT.open("a", encoding="utf-8") as fh:
        for n, f in enumerate(todo, 1):
            try:
                with Image.open(f) as im:
                    im = im.convert("RGB")
                    rec = {"file": f.name, **image_stats(im)}
                    if rec["blank"]:
                        rec["boxes"] = []
                    else:
                        r = model.predict(np.asarray(im)[:, :, ::-1], conf=0.03, imgsz=640, verbose=False)[0]
                        rec["boxes"] = [[model.names[int(c)], round(float(s), 3), *[round(v, 1) for v in b]]
                                        for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                                           r.boxes.xyxy.tolist())]
            except Exception as err:          # one broken file must not stop the run
                print("skip", f.name, err)
                continue
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if n % 500 == 0:
                fh.flush()
                per = (time.monotonic() - start) / n
                print(f"{n}/{len(todo)}  {per:.2f} s per photo  about {per * (len(todo) - n) / 60:.0f} min left",
                      flush=True)
    print("finished")


if __name__ == "__main__":
    main()
