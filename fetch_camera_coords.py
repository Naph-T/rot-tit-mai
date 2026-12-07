"""
fetch_camera_coords.py  --  fill lat / lon in data/cameras.csv
=======================================================================
The image file names give each camera's id and location name but not its
coordinates. The public BMA traffic-camera map (bmatraffic.com) lists every
camera in a JavaScript array on its home page:

    var locations = [ ['1028', 'name (Thai)', 'name (English)', 'view', 'direction',
                       13.78, 100.52, ...], ... ];

This script reads that array, matches cameras BY ID and writes lat, lon and
the English name into data/cameras.csv. Run it once after run_real.py:

    python fetch_camera_coords.py
"""

from __future__ import annotations

import re
import time

import pandas as pd
import requests

from data_engineering import CAMERAS_CSV

BMA_URL = "http://www.bmatraffic.com/index.aspx"
_ROW_RE = re.compile(
    r"\['(?P<id>\d+)','(?P<name>[^']*)','(?P<name_en>[^']*)','[^']*','[^']*',"
    r"(?P<lat>\d+\.?\d*),(?P<lon>\d+\.?\d*),")


def fetch_bma_camera_list(url: str = BMA_URL) -> pd.DataFrame:
    """Download the BMA camera map page and return id, name_en, lat, lon."""
    html = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
    rows = [m.groupdict() for m in _ROW_RE.finditer(html)]
    if not rows:
        raise RuntimeError("No camera rows found: the page layout may have changed.")
    df = pd.DataFrame(rows).rename(columns={"id": "camera_id"})
    df[["lat", "lon"]] = df[["lat", "lon"]].astype(float)
    # Keep only points that are plausibly in Greater Bangkok.
    df = df[df["lat"].between(13.4, 14.2) & df["lon"].between(100.2, 101.0)]
    return df.drop_duplicates("camera_id")


def _norm(text: str) -> str:
    """Compare names on letters and digits only (the file names lost '-' and '/')."""
    return re.sub(r"[\W_]+", "", str(text))


def geocode_nominatim(query: str) -> tuple[float, float] | None:
    """Look a place name up in OpenStreetMap (Nominatim), restricted to Bangkok.
    Their usage policy allows at most one request per second."""
    time.sleep(1.1)
    try:
        hits = requests.get(
            "https://nominatim.openstreetmap.org/search", timeout=30,
            params={"q": query, "format": "json", "limit": 1, "countrycodes": "th",
                    "viewbox": "100.30,13.95,100.95,13.50", "bounded": 1},
            headers={"User-Agent": "student-traffic-project/1.0"}).json()
    except (requests.RequestException, ValueError):
        return None
    return (float(hits[0]["lat"]), float(hits[0]["lon"])) if hits else None


def fill_coordinates() -> pd.DataFrame:
    """Fill lat / lon in three passes, recording the method in `coord_source`:

    bma_id        the camera's own entry on the BMA map (exact)
    bma_same_name another BMA camera at the same named location (a few metres off)
    geocoded      OpenStreetMap search for the location name (approximate)
    """
    cams = pd.read_csv(CAMERAS_CSV, dtype={"camera_id": str})
    bma_all = fetch_bma_camera_list()
    bma = bma_all.set_index("camera_id")
    cams["lat"] = cams["camera_id"].map(bma["lat"])
    cams["lon"] = cams["camera_id"].map(bma["lon"])
    cams["name_en"] = cams["camera_id"].map(bma["name_en"]).replace("-", pd.NA)
    cams["coord_source"] = cams["lat"].notna().map({True: "bma_id", False: pd.NA})

    bma_all["key"] = bma_all["name"].map(_norm)
    for i, row in cams[cams["lat"].isna()].iterrows():
        key = _norm(row["name"])
        # The file name cuts long names short, so compare on the common prefix.
        same = bma_all[bma_all["key"].map(lambda k: len(key) >= 8 and (k.startswith(key) or key.startswith(k)))]
        if len(same):
            cams.loc[i, ["lat", "lon"]] = same[["lat", "lon"]].mean().round(5).to_numpy()
            cams.loc[i, "coord_source"] = "bma_same_name"
            continue
        place = re.sub(r"^(TF\w* \w+ \d+ )", "", row["name"])       # drop codes like "TF KP 03"
        place = re.sub(r"^ทางแยก", "แยก", place)
        # Second try: keep only the landmark ("footbridge near X on Y road" -> "X").
        landmark = re.sub(r"^(สะพานลอย)?(ใกล้|หน้า|ตรงข้าม)?\s*|^(บริเวณ|แนว|ปาก)", "", place)
        landmark = re.split(r" ด้าน| ถน| ถ\.", landmark)[0].strip()
        hit = geocode_nominatim(f"{place} กรุงเทพมหานคร")
        if not hit and landmark and landmark != place:
            hit = geocode_nominatim(f"{landmark} กรุงเทพมหานคร")
        if hit:
            cams.loc[i, ["lat", "lon"]] = hit
            cams.loc[i, "coord_source"] = "geocoded"
    cams.to_csv(CAMERAS_CSV, index=False, encoding="utf-8-sig")
    return cams


if __name__ == "__main__":
    out = fill_coordinates()
    have = out["lat"].notna().sum()
    print(f"{have} of {len(out)} cameras now have coordinates  ->  {CAMERAS_CSV}")
    print(out["coord_source"].value_counts(dropna=False).to_string())
    missing = out[out["lat"].isna()]
    if len(missing):
        print("Still missing:\n", missing[["camera_id", "name"]].to_string(index=False))
