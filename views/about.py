"""Page: How we made this"""

import pandas as pd
import streamlit as st

import everyday as ev

res = ev.engine()
S = res.summary

st.title("How we made this")

st.markdown("#### Why")
st.write("Bangkok's traffic cameras take a photo every few minutes, but nobody can sit and look at "
         "60,000 photos. We wanted to turn them into something you can actually use before you leave "
         "home: which junctions jam, at what time, and whether rain really makes it worse.")

st.markdown("#### Where the data comes from")
st.markdown(f"""
| What | Where from | How we got it |
|---|---|---|
| {S['n_frames']:,} traffic photos, 100 cameras, 25–31 Aug 2026 | BMA traffic cameras (given by the course) | Already downloaded |
| Number of vehicles in each photo | Our own counting | YOLO11 object detector (about 0.1 s per photo), then a small correction model fitted on 158 photos we counted by hand |
| Hourly weather (rain, temperature) | Weather Underground, Don Mueang and Suvarnabhumi airports | Scraped with Playwright, because the page only shows the table after you pick a date |
| Where each camera is | BMA traffic map, plus OpenStreetMap search | Read from the map page |
| Train stations, schools, malls, markets, hospitals | OpenStreetMap | Overpass API |
""")

st.markdown("#### The steps")
st.markdown(
    "1. **Count** the vehicles in every photo with YOLO (`run_real.py`, `detect_all.py`), then correct "
    "the counts using our hand counts (`count_check/`, `apply_count_model.py`).\n"
    "2. **Clean** the counts: drop broken rows and duplicates, mark missing photos, put every camera on "
    "the same 10-minute timeline (`data_engineering.py`).\n"
    "3. **Add** camera locations, weather and nearby places (`fetch_camera_coords.py`, "
    "`dynamic_scraper.py`, `fetch_nearby_places.py`).\n"
    "4. **Analyse**: smooth the counts, build a typical day for every camera, compare rain with dry "
    "weather (`predictive_engine.py`).\n"
    "5. **Show** it here (`app.py` and the `views` folder).")

st.markdown("#### What it can't do")
st.markdown(
    "- It's **one week** of data from late August, so it shows the usual pattern, not today's traffic.\n"
    "- **Daytime only.** The vehicle counter can't see properly in the dark.\n"
    "- The counts are estimates. On photos we checked by hand they're off by about 5 vehicles "
    "(in a photo with about 17), a bit more in heavy rain.\n"
    "- It counts vehicles in a photo, not speed, so it can't tell you how long your trip will take.\n"
    "- A few camera locations are approximate, and 5 cameras couldn't be placed on the map.")

st.markdown("#### AI help")
st.write("We used an AI assistant (Claude) to help write and debug parts of the code. The vehicle "
         "counter is a pretrained object detector (YOLO) plus our own small correction model, not generative AI.")

st.markdown("#### Download the data")
c1, c2, c3 = st.columns(3)
prof = ev.profile()
c1.download_button("Typical day per camera (CSV)", prof.to_csv(index=False), "typical_day.csv", "text/csv")
c2.download_button("Cameras and what's nearby (CSV)",
                   ev.cameras().drop(columns=["label"]).to_csv(index=False), "cameras.csv", "text/csv")
c3.download_button("Scraped weather (CSV)", res.weather.to_csv(index=False), "weather.csv", "text/csv")
