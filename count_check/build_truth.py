"""Combine the hand counts in hand_counts_raw.json into truth.json.

Rule per photo: use the 3rd count if there is one; otherwise the mean of the two counts.
If the two counts differ by more than max(2, 20% of their mean) and there is no 3rd count,
the photo was recounted by hand and that count is listed in RECOUNT below.
"""
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
FIELDS = ["total", "car", "motorcycle", "bus", "truck", "other", "parked"]

# recounted by hand (counts disagreed, no 3rd look)
RECOUNT = {
    "p142": {"usable": True, "total": 26, "car": 22, "motorcycle": 3, "bus": 0, "truck": 1, "other": 0, "parked": 0},
}

raw = json.load(open(HERE / "hand_counts_raw.json", encoding="utf-8"))
by_id = defaultdict(list)
for batch in raw:
    for p in batch["photos"]:
        by_id[p["id"]].append(p)

photos, needs_look = [], []
for pid in sorted(by_id):
    a, b, *rest = by_id[pid]
    a_tot, b_tot = a["total"] or 0, b["total"] or 0
    if pid in RECOUNT:
        final, source = RECOUNT[pid], "recount"
    elif rest:
        final, source = {k: rest[0].get(k) for k in ["usable"] + FIELDS}, "third"
    else:
        if abs(a_tot - b_tot) > max(2, 0.2 * (a_tot + b_tot) / 2) or a["usable"] != b["usable"]:
            needs_look.append(pid)
        final = {"usable": a["usable"] and b["usable"]}
        final.update({k: round(((a.get(k) or 0) + (b.get(k) or 0)) / 2, 1) for k in FIELDS})
        source = "mean"
    photos.append({"id": pid, "a_total": a_tot, "b_total": b_tot, "source": source, "final": final})

if needs_look:
    raise SystemExit(f"recount these photos first: {needs_look}")
json.dump({"photos": photos}, open(HERE / "truth.json", "w", encoding="utf-8"), indent=1)
print(f"wrote truth.json: {len(photos)} photos, "
      f"{sum(p['final']['usable'] for p in photos)} usable, "
      f"{sum(p['source'] == 'third' for p in photos)} from a 3rd count, "
      f"{sum(p['source'] == 'recount' for p in photos)} recounted")
