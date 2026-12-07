# Handoff: improving the vehicle counts (Rot Tit Mai? project)

Project: `C:\Users\jnaph\Desktop\Chula\Data sci\Project\surge_arbitrage_v4\surge_arbitrage`
Chula 2190513 data science project, due **10 Dec 2026**. Not graded by a grader: it is for ordinary people,
plain words, should read as made by students (no AI-style phrasing). Windows, CPU only, Python 3.13.
Set `$env:PYTHONIOENCODING='utf-8'` before running Python (Thai file names).

## What already works (don't redo)
- Pipeline: `run_real.py` (YOLO11s, conf 0.15, counts only car/motorcycle/bus/truck/bicycle → `data/vision_cache.jsonl`,
  `data/cctv_clean.csv`) → `fetch_camera_coords.py` → `dynamic_scraper.py` (Playwright weather) →
  `fetch_nearby_places.py` (OpenStreetMap) → `predictive_engine.py` → `streamlit run app.py`.
- Dashboard "Rot Tit Mai?": `app.py` (st.navigation) + pages in `views/` + shared helpers in `everyday.py`.
  Editing `everyday.py` needs a Streamlit restart. Preview config: `C:\Users\jnaph\Desktop\Chula\.claude\launch.json`
  ("dashboard", port 8502).

## The problem being fixed
The user showed a photo (camera 123, 31 Aug 17:10, heavy rain) with ~8 cars + motorcycles that was counted as **0**.
Root causes found (verified):
1. **Blank frames**: 509 photos (0.83%) are pure white (camera glitch), almost all 07:00–08:59. They are counted as
   0 vehicles but should be treated as *missing*.
2. **Wrong labels**: YOLO finds the vehicle but calls it "cell phone", "boat", "train", "suitcase" (top-down, 352×288,
   rain). In the user's photo all 6 cars were "cell phone".
3. **Riders**: the rider is found as "person" but the motorcycle isn't, so it isn't counted.
About 2.1% of daytime photos get < 1/4 of their camera's usual count.

## Work in progress (paused, resumable)
1. **`detect_all.py`** re-runs YOLO11s on all 61,319 photos keeping ALL labels (conf ≥ 0.03), plus brightness/contrast/
   sharpness/blank flag → `data/detections_all.jsonl`. **49,023 of 61,319 done.** Resume with `python detect_all.py`
   (skips finished files, ~30 min left; run it in the background and keep the PC awake).
2. **Hand-count test set** in `count_check/`: 161 photos (`p000.jpg`–`p160.jpg`, upscaled 2×), `index.csv`
   (id, kind = random/collapsed/rain/busy/user_example, camera_id, timestamp, original path, old YOLO count),
   `detections.json` (YOLO on these photos with settings s640 / s960 / s640_tta, all labels).
   `hand_counts_raw.json` = 50 counting results: every photo has 2 independent hand counts, 7 have a 3rd look.
   Counting rule: every identifiable motor vehicle incl. parked and partly hidden; a ridden motorcycle = 1 motorcycle;
   no pedestrians, no BTS train. Fields: id, usable, total, car, motorcycle, bus, truck, other, parked, notes.

## Next steps
1. Build `count_check/truth.json` from `hand_counts_raw.json`: per photo, if the two counts differ by more than
   max(2, 20% of their mean) and there is no 3rd count, open the photo and recount it yourself; otherwise use the
   3rd count if present, else the mean of the two. Format expected by the scorer:
   `{"photos": [{"id", "a_total", "b_total", "final": {usable, total, car, ..., parked}}]}`.
2. Score: `python count_check/evaluate_counters.py count_check count_check/truth.json`
   (compares the current counts, conf thresholds, imgsz 960, TTA, +odd labels, +riders, dedup, and learned
   correction models with camera-grouped CV). Note the dashboard uses a per-camera 0–1 index, so a constant
   undercount per camera cancels out; what matters most is fixing collapses (blank / rain / mislabels).
3. Pick the best method, show the user the before/after numbers, then (with their OK) apply it to
   `data/detections_all.jsonl` → new counts (blank frames = missing), rebuild `data/cctv_clean.csv` through
   `data_engineering.clean_cctv_data`, re-run the dashboard and check every page. Keep the old files as backups.
4. Update the dashboard text where the count quality is described (views/details.py, views/about.py) and
   mention the hand-checked accuracy in plain words.

## Status 7 Dec 2026
- Steps 1–3 done. `detect_all.py` finished (61,319 photos). `count_check/build_truth.py` → `truth.json`
  (158 usable; only p142 needed a recount → 26). Best usable method: Poisson GLM on plain 640 features
  (MAE 8.3 → 4.8–4.9, collapses 25% → 0% on the test set; TTA/960 add only 0.1 and would need a new full run).
- `apply_count_model.py` (new pipeline step after detect_all.py) wrote `data/count_cache.jsonl`,
  `data/cctv_raw.jsonl`, `data/cctv_clean.csv`; 509 blank frames → missing. Old files in `data/backup_before_count_model/`.
  Daytime photos < 1/4 of camera's usual: 5.8% → 0.01%. User's example (cam 123, 31 Aug 17:10): 0 → 11.9.
- Step 4 done: camera page shows the corrected count (`everyday.detections()` reads `count_cache.jsonl`;
  plain YOLO types shown as a caption; blank frames say so). Count-quality text updated in details.py,
  about.py and one line in rain.py. All 6 pages load, no errors.

Other open items: video, slides PDF, Google Drive link, Discord post (user's job); "Why we made this" text on the
About page is a placeholder for the user to rewrite.

### Online version (7 Dec 2026)
- Camera page draws YOLO's boxes (photo enlarged 3x + TTA; `everyday.find_boxes` / `boxed_photo`) and shows the count as "~N".
- Ready for Streamlit Community Cloud, see DEPLOY.md: `.gitignore` leaves out `cctv_images/` etc.,
  `requirements.txt` is the light list (`requirements-full.txt` = everything), and the app falls back to
  `photo_sample/` (1,300 photos, Mon 31 Aug hourly, boxes saved in `boxes.json`, made by `make_photo_sample.py`).
- Test the online look locally with `RTM_PHOTO_SAMPLE=1`.
