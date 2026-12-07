"""Page: Congestion map"""

from datetime import time, timedelta

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import everyday as ev

cams = ev.cameras()
prof = ev.profile()

st.title("Congestion map")
st.write("Choose a day and a time to see which junctions are usually jammed then, "
         "and which ones are fine.")

c1, c2 = st.columns([1, 3])
day_type = c1.radio("Day", ["Weekday", "Weekend"], horizontal=True)
at = c2.slider("Time", value=time(17, 0), min_value=time(ev.DAY_START, 0),
               max_value=time(ev.DAY_END - 1, 30), step=timedelta(minutes=30), format="HH:mm")
minute = at.hour * 60 + at.minute

now = prof[(prof["day_type"] == day_type) & (prof["minute"] == minute)]
m = cams.merge(now[["camera_id", "congestion", "level"]], on="camera_id", how="left")
m["level"] = m["level"].fillna("No data")
m["how_busy"] = m["congestion"].map(lambda v: "–" if v != v else f"{v:.2f}")

counts = m["level"].value_counts()
st.markdown(f"**{day_type}, {at:%H:%M}:** "
            + " · ".join(f"{counts.get(lv, 0)} {lv.lower()}" for lv in ev.LEVELS)
            + f" (out of {len(m)} cameras)")

left, right = st.columns([3, 2])
with left:
    on_map = m.dropna(subset=["lat", "lon"])
    fig = px.scatter_map(
        on_map, lat="lat", lon="lon", color="level",
        color_discrete_map=ev.LEVEL_COLOR, category_orders={"level": ev.LEVELS + ["No data"]},
        hover_name="title", hover_data={"lat": False, "lon": False, "level": True, "how_busy": True,
                                        "direction": True},
        labels={"level": "Usually", "how_busy": "How busy (0–1)", "direction": "Direction"},
        zoom=10.8, height=560, map_style="carto-positron",
        center={"lat": float(on_map["lat"].mean()), "lon": float(on_map["lon"].mean())})
    fig.update_traces(marker=dict(size=13, opacity=0.9))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(title="", orientation="h", y=1.03, x=0))
    st.plotly_chart(fig, width="stretch")
    missing = len(m) - len(on_map)
    if missing:
        st.caption(f"{missing} cameras aren't on the map because we couldn't find where they are. "
                   "Some others are placed by name search, so they may be a street or two off.")

with right:
    ranked = m.dropna(subset=["congestion"]).sort_values("congestion", ascending=False)
    # bar first, so it doesn't get pushed off screen by long names
    cfg = {"title": st.column_config.TextColumn("Junction"),
           "congestion": st.column_config.ProgressColumn("How busy", min_value=0, max_value=1,
                                                         format="%.2f", width="small")}
    st.markdown("**Usually worst at this time**")
    st.dataframe(ranked.head(10)[["congestion", "title"]], hide_index=True, width="stretch", column_config=cfg)
    st.markdown("**Usually fine at this time**")
    st.dataframe(ranked.tail(5).iloc[::-1][["congestion", "title"]], hide_index=True, width="stretch",
                 column_config=cfg)

# the whole city over the day, with the chosen time marked
st.markdown("#### The whole city over a typical day")
city = (prof.groupby(["day_type", "minute"])["congestion"].mean().reset_index())
fig = go.Figure()
for name, colour in [("Weekday", "#2a78d6"), ("Weekend", "#eb6834")]:
    c = city[city["day_type"] == name]
    fig.add_trace(go.Scatter(x=c["minute"] / 60, y=c["congestion"], name=name, mode="lines",
                             line=dict(color=colour, width=3 if name == day_type else 1.5),
                             customdata=c["minute"].map(ev.hhmm),
                             hovertemplate=name + " %{customdata} · %{y:.2f}<extra></extra>"))
fig.add_vline(x=minute / 60, line=dict(color=ev.GREY, dash="dot"))
fig.update_xaxes(tickvals=list(range(ev.DAY_START, ev.DAY_END + 1)),
                 ticktext=[f"{h:02d}:00" for h in range(ev.DAY_START, ev.DAY_END + 1)])
fig.update_layout(height=280, margin=ev.MARGIN, hovermode="x unified",
                  legend=dict(orientation="h", y=1.15, x=0),
                  yaxis=dict(title="Average of all cameras", range=[0, 1]))
st.plotly_chart(fig, width="stretch")
wk = city[city["day_type"] == "Weekday"].set_index("minute")["congestion"]
we = city[city["day_type"] == "Weekend"].set_index("minute")["congestion"]
st.caption(f"Weekdays are worst around {ev.hhmm(wk.idxmax())}. Weekends peak around {ev.hhmm(we.idxmax())} "
           f"and are calmer overall ({we.mean():.2f} vs {wk.mean():.2f} on weekdays).")
