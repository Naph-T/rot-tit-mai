"""Page: Camera view"""

from datetime import time, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import everyday as ev

res = ev.engine()
cams = ev.cameras()
data = res.data

st.title("Camera view")
st.write("See an actual photo from any of the 100 cameras, and what our vehicle counter "
         "made of it. Good for checking if a 'busy' really looks busy.")

c1, c2, c3 = st.columns([3, 1.3, 2])
cam = c1.selectbox("Camera", cams["camera_id"].tolist(), format_func=ev.cam_label,
                   index=int(np.flatnonzero(cams["camera_id"] == "11")[0]) if (cams["camera_id"] == "11").any() else 0)
days = sorted(data["date"].unique())
day = c2.selectbox("Day", days, index=len(days) - 1, format_func=lambda d: d.strftime("%a %d %b"))
at = c3.slider("Time", value=time(17, 0), min_value=time(6, 0), max_value=time(21, 0),
               step=timedelta(minutes=10), format="HH:mm")
slot = pd.Timestamp.combine(day, at)

pics = ev.photos(cam)
pics_today = pics[pics["slot"].dt.date == day]
row = data[(data["camera_id"] == cam) & (data["timestamp"] == slot)]
row = row.iloc[0] if len(row) else None

left, right = st.columns([3, 2])
boxed = None
with left:
    if pics.empty:
        st.info("The photos aren't on this computer (the cctv_images folder is missing), "
                "so only the numbers are shown.")
    elif pics_today.empty and ev.USING_SAMPLE:
        st.info("This online version only has photos from Mon 31 Aug, one per hour. "
                "Pick that day to see one.")
    elif pics_today.empty:
        st.info("No photos from this camera on that day.")
    else:
        hit = pics_today[pics_today["slot"] == slot]
        if hit.empty:   # no photo in that 10 minutes, use the closest one
            hit = pics_today.iloc[[int(np.argmin(np.abs(pics_today["slot"] - slot)))]]
            st.caption(f"No photo at {at:%H:%M}, showing the closest one."
                       + (" This online version has one photo per hour." if ev.USING_SAMPLE else ""))
        pic = hit.iloc[0]
        show_boxes = st.toggle("Show what the detector found", value=True)
        if show_boxes and not ev.detections().get(pic["file"], {}).get("blank"):
            with st.spinner("Looking for vehicles..."):
                boxed = ev.boxed_photo(str(pic["path"]))
        stamp = f"Camera {cam} · {pic['taken']:%a %d %b %Y, %H:%M:%S}"
        if boxed is not None:
            st.image(boxed[0], caption=stamp, width="stretch")
            st.markdown(
                f"<span style='color:{ev.BOX_COLORS['small']}'>■</span> car or motorcycle &nbsp; "
                f"<span style='color:{ev.BOX_COLORS['large']}'>■</span> bus or truck &nbsp; "
                f"<span style='color:{ev.BOX_COLORS['odd']}'>■</span> labelled as something else "
                "(often a car in the rain)", unsafe_allow_html=True)
        else:
            st.image(pic["path"], caption=stamp, width="stretch")

with right:
    title = cams.set_index("camera_id").loc[cam]
    st.markdown(f"**{title['title']}**")
    st.caption(f"{title['name']} · {title['direction']}")
    if not pics_today.empty and not pics.empty:
        found = ev.detections().get(pic["file"])
        if found is not None and found["blank"]:
            st.info("This photo is blank (a camera glitch), so we skip it instead of counting 0.")
        elif found is not None and found["count"] is not None:
            st.metric("Vehicles in this photo", f"~{found['count']:.0f}")
    dark = at.hour >= ev.DAY_END or at.hour < ev.DAY_START
    if dark:
        st.warning("It's dark in this photo. The counter misses most vehicles at night, so "
                   "trust your eyes more than the number.")
    elif row is not None and pd.notna(row["congestion"]):
        usual = row["expected"]
        st.write(f"How busy: **{ev.level(row['congestion']).lower()}** ({row['congestion']:.2f})")
        if pd.notna(usual):
            diff = row["congestion"] - usual
            word = "about normal" if abs(diff) < 0.15 else ("busier than normal" if diff > 0 else "quieter than normal")
            st.write(f"For this time of day that's **{word}** (usually {usual:.2f}).")
    wx = res.city_weather[res.city_weather["timestamp"] == slot]
    if len(wx) and isinstance(wx.iloc[0]["condition"], str):
        w = wx.iloc[0]
        st.write(f"Weather: {w['condition']}, {w['temp_c']:.0f} °C" + (" 🌧️" if w["rain"] else ""))

# the whole day for this camera
g = data[(data["camera_id"] == cam) & (data["date"] == day)]
if len(g):
    st.markdown(f"#### Camera {cam} through {day:%A %d %B}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["timestamp"], y=g["vehicle_count"], mode="markers", name="Each photo",
                             marker=dict(color=ev.GREY, size=7, opacity=0.6),
                             hovertemplate="%{x|%H:%M} · %{y:.0f} vehicles<extra></extra>"))
    fig.add_trace(go.Scatter(x=g["timestamp"], y=g["count_smoothed"], name="Smoothed",
                             line=dict(color="#2a78d6", width=2),
                             hovertemplate="%{x|%H:%M} · about %{y:.0f}<extra></extra>"))
    fig.add_vline(x=slot, line=dict(color="#d03b3b", dash="dot"))
    ev.shade_rain(fig, day, g["timestamp"].min(), g["timestamp"].max())
    dark0 = pd.Timestamp.combine(day, time(ev.DAY_END, 0))
    if g["timestamp"].max() > dark0:
        fig.add_vrect(x0=dark0, x1=g["timestamp"].max(), fillcolor=ev.DARK_BAND, line_width=0,
                      annotation_text="dark: counts too low", annotation_position="top left")
    fig.update_layout(height=320, margin=ev.MARGIN, hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0),
                      yaxis=dict(title="Vehicles in the photo", rangemode="tozero"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Grey dots are single photos, one every 10 minutes. They jump around a lot because a red "
               "light fills the road and a green light empties it, so the blue line smooths them out. "
               "Blue shading = rain reported nearby.")
