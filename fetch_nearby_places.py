"""
fetch_nearby_places.py -- what is around each camera?

Gets train stations, schools, malls, hospitals and markets in Bangkok from
OpenStreetMap (Overpass API), then for every camera works out
  - the nearest BTS / MRT / Airport Link / SRT station and how far it is
  - how many schools, malls, hospitals and markets are within 500 m

We use this in the dashboard to say things like "the BTS is 400 m away" or
"there are 3 schools right next to this junction".

    python fetch_nearby_places.py      (run after fetch_camera_coords.py)

Output: data/places.csv, data/camera_nearby.csv
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

from data_engineering import CAMERAS_CSV, DATA_DIR

PLACES_CSV = DATA_DIR / "places.csv"
NEARBY_CSV = DATA_DIR / "camera_nearby.csv"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_MIRROR = "https://overpass.kumi.systems/api/interpreter"
BBOX = "13.55,100.30,14.05,100.95"   # south, west, north, east (Greater Bangkok)
NEAR_M = 500                          # "near the junction" = within 500 m

QUERY = f"""[out:json][timeout:120];
(
  node["railway"="station"]({BBOX});
  node["public_transport"="station"]({BBOX});
  nwr["amenity"="school"]({BBOX});
  nwr["shop"="mall"]({BBOX});
  nwr["amenity"="hospital"]({BBOX});
  nwr["amenity"="marketplace"]({BBOX});
);
out center tags;"""


def rail_line(tags: dict) -> str | None:
    """Which train system a station belongs to (None = not a train station)."""
    text = " ".join(str(tags.get(k, "")) for k in ["network", "operator", "name:en", "railway", "station"])
    if "BTS" in text or "ระบบขนส่งมวลชนกรุงเทพ" in text:
        return "BTS"
    if "MRT" in text or "รถไฟฟ้ามหานคร" in text or "Metro" in text or "รฟม" in text:
        return "MRT"
    if "Airport Rail" in text or "แอร์พอร์ต" in text:
        return "Airport Link"
    if "SRT" in text or "การรถไฟแห่งประเทศไทย" in text or "Red Line" in text:
        return "SRT train"
    if tags.get("railway") == "station" or tags.get("train") == "yes" or tags.get("subway") == "yes":
        return "Rail"   # OSM didn't say which line
    return None


def run_query() -> list[dict]:
    """Ask Overpass. The public servers are often busy (502/504), so retry and
    fall back to a mirror."""
    last = None
    for url in [OVERPASS_URL, OVERPASS_MIRROR, OVERPASS_URL]:
        try:
            r = requests.post(url, data={"data": QUERY}, timeout=180,
                              headers={"User-Agent": "student-traffic-project/1.0"})
            r.raise_for_status()
            return r.json()["elements"]
        except (requests.RequestException, ValueError) as err:
            print(f"  {url} failed ({err}), trying again...")
            last = err
            time.sleep(10)
    raise RuntimeError(f"Overpass did not answer: {last}")


def fetch_places() -> pd.DataFrame:
    rows = []
    for el in run_query():
        tags = el.get("tags", {})
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lon = el.get("lon", el.get("center", {}).get("lon"))
        name = tags.get("name") or tags.get("name:en")
        if lat is None or not name:
            continue
        if tags.get("amenity") == "school":
            kind = "school"
        elif tags.get("shop") == "mall":
            kind = "mall"
        elif tags.get("amenity") == "hospital":
            kind = "hospital"
        elif tags.get("amenity") == "marketplace":
            kind = "market"
        else:
            kind = "station"
        line = rail_line(tags) if kind == "station" else None
        if kind == "station" and line is None:
            continue    # bus stations, piers etc.
        rows.append({"kind": kind, "name": name, "name_en": tags.get("name:en"),
                     "line": line, "lat": lat, "lon": lon})
    places = pd.DataFrame(rows)
    # the same station is often mapped twice (stop + station), keep one
    places["key"] = places["name"].str.replace(r"\s+", "", regex=True)
    places = places.drop_duplicates(["kind", "key", "line"]).drop(columns="key")
    return places.reset_index(drop=True)


def distance_m(lat1, lon1, lat2, lon2):
    """Haversine distance in metres (works on numpy arrays)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def summarise_per_camera(cams: pd.DataFrame, places: pd.DataFrame) -> pd.DataFrame:
    stations = places[places["kind"] == "station"]
    out = []
    for _, c in cams.iterrows():
        row = {"camera_id": c["camera_id"]}
        if pd.isna(c["lat"]):
            out.append(row)
            continue
        d_st = distance_m(c["lat"], c["lon"], stations["lat"].to_numpy(), stations["lon"].to_numpy())
        i = int(np.argmin(d_st))
        st = stations.iloc[i]
        row.update({"station": st["name_en"] if isinstance(st["name_en"], str) else st["name"],
                    "station_th": st["name"], "station_line": st["line"],
                    "station_m": int(round(d_st[i], -1))})
        for kind in ["school", "mall", "hospital", "market"]:
            p = places[places["kind"] == kind]
            d = distance_m(c["lat"], c["lon"], p["lat"].to_numpy(), p["lon"].to_numpy())
            near = p[d <= NEAR_M].assign(d=d[d <= NEAR_M]).sort_values("d")
            row[f"{kind}s_500m"] = len(near)
            row[f"{kind}_names"] = "; ".join(near["name"].head(3))
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    places = fetch_places()
    places.to_csv(PLACES_CSV, index=False, encoding="utf-8-sig")
    print(places.groupby(["kind", "line"], dropna=False).size().to_string())

    cams = pd.read_csv(CAMERAS_CSV, dtype={"camera_id": str})
    nearby = summarise_per_camera(cams, places)
    nearby.to_csv(NEARBY_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved {PLACES_CSV} ({len(places)} places) and {NEARBY_CSV}")
    print(nearby[["station_m", "schools_500m", "malls_500m", "hospitals_500m", "markets_500m"]]
          .describe().round(1).to_string())
