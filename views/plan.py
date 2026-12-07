"""Page: Departure planner"""

from datetime import time, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import everyday as ev

cams = ev.cameras()
prof = ev.profile()
by_id = cams.set_index("camera_id")

st.title("Departure planner")
st.write("Pick the junctions you drive or ride through and the time you could leave. "
         "We'll tell you when they're usually calm and when they jam, based on a week of "
         "photos from the city's traffic cameras.")

c1, c2 = st.columns([3, 1])
default = [c for c in ["11", "118"] if c in by_id.index]
picked = c1.multiselect("Junctions on your way (up to 4)", cams["camera_id"].tolist(), default=default,
                        max_selections=4, format_func=ev.cam_label,
                        placeholder="Type a road or junction name, in Thai or English")
day_type = c2.radio("Day", ["Weekday", "Weekend"], horizontal=True)
start, end = st.slider("I could leave between", value=(time(7, 0), time(10, 0)),
                       min_value=time(ev.DAY_START, 0), max_value=time(ev.DAY_END - 1, 30),
                       step=timedelta(minutes=30), format="HH:mm")

if not picked:
    st.info("Pick at least one junction above.")
    st.stop()

p = prof[prof["camera_id"].isin(picked) & (prof["day_type"] == day_type)]
table = p.pivot(index="minute", columns="camera_id", values="congestion").reindex(columns=picked)
route = table.mean(axis=1)
lo, hi = start.hour * 60 + start.minute, end.hour * 60 + end.minute
window = route[(route.index >= lo) & (route.index <= hi)].dropna()

# --- the answer ----------------------------------------------------------
st.divider()
if window.empty:
    st.warning("No photos for that time window. Try a wider one.")
else:
    best, worst = window.idxmin(), window.idxmax()
    where = "this junction" if len(picked) == 1 else "these junctions"
    if window.max() - window.min() < 0.10:
        st.subheader("Any time in your window is about the same")
        st.write(f"Between {ev.hhmm(lo)} and {ev.hhmm(hi)} {where} stay "
                 f"**{ev.level(window.mean()).lower()}** most of the time. Go when it suits you.")
    else:
        st.subheader(f"Best time to go: {ev.hhmm(best)}")
        st.write(f"At {ev.hhmm(best)} {where} are usually **{ev.level(window[best]).lower()}**. "
                 f"Try not to go at **{ev.hhmm(worst)}**, when it's usually "
                 f"**{ev.level(window[worst]).lower()}**.")
        busy_now = [ev.short_name(c) for c in picked
                    if ev.level(table.loc[worst, c]) == "Busy"]
        if len(picked) > 1 and busy_now:
            st.caption("Busy at " + ev.hhmm(worst) + ": " + ", ".join(busy_now))

# --- chart: the route over the day -------------------------------------------
colors = [ev.LEVEL_COLOR[ev.level(v)] for v in route]
hours = route.index / 60
fig = go.Figure(go.Bar(x=hours, y=route, marker_color=colors, width=0.42,
                       customdata=[[ev.hhmm(m), ev.level(v)] for m, v in route.items()],
                       hovertemplate="%{customdata[0]} · usually %{customdata[1]}<extra></extra>"))
fig.add_vrect(x0=lo / 60 - 0.25, x1=hi / 60 + 0.25, fillcolor="rgba(137,135,129,0.14)", line_width=0,
              layer="below", annotation_text="when you could leave", annotation_position="top left")
fig.update_xaxes(tickvals=list(range(ev.DAY_START, ev.DAY_END + 1)),
                 ticktext=[f"{h:02d}:00" for h in range(ev.DAY_START, ev.DAY_END + 1)])
for y, name in [(ev.QUIET_BELOW, "quiet below here"), (ev.BUSY_FROM, "busy above here")]:
    fig.add_hline(y=y, line=dict(color=ev.GREY, width=1, dash="dot"),
                  annotation_text=name, annotation_position="right")
fig.update_layout(height=320, margin=dict(l=10, r=90, t=30, b=10), bargap=0.15,
                  yaxis=dict(title="How busy (0 = empty, 1 = jammed)", range=[0, 1.05], tickformat=".1f"),
                  title=dict(text=("This junction" if len(picked) == 1 else "All your junctions together")
                             + f" on a typical {day_type.lower()}", font=dict(size=14), x=0))
st.plotly_chart(fig, width="stretch")

if len(picked) > 1:
    names = [ev.short_name(c) for c in picked]
    vals = table.T.to_numpy()
    step = [[{"Quiet": 0, "Moderate": 1, "Busy": 2}.get(ev.level(v)) for v in r] for r in vals]
    q, mo, b = ev.LEVEL_COLOR["Quiet"], ev.LEVEL_COLOR["Moderate"], ev.LEVEL_COLOR["Busy"]
    heat = go.Figure(go.Heatmap(
        z=step, x=[ev.hhmm(m) for m in table.index], y=names, zmin=0, zmax=2, customdata=vals,
        colorscale=[[0, q], [1 / 3, q], [1 / 3, mo], [2 / 3, mo], [2 / 3, b], [1, b]],
        xgap=2, ygap=2, showscale=False, hovertemplate="%{y}<br>%{x} · %{customdata:.2f}<extra></extra>"))
    heat.update_layout(height=70 + 45 * len(picked), margin=ev.MARGIN, yaxis=dict(autorange="reversed"))
    st.markdown("**Junction by junction**")
    st.plotly_chart(heat, width="stretch")

# --- one card per junction ---------------------------------------------------
st.markdown("#### About each junction")
cols = st.columns(min(len(picked), 2))
for i, cam in enumerate(picked):
    row = by_id.loc[cam]
    with cols[i % len(cols)].container(border=True):
        st.markdown(f"**{row['title']}**")
        st.caption(f"{row['name']} · {row['direction']} · camera {cam}")
        st.write(ev.describe_day(table[cam]))
        for line in ev.nearby_lines(row):
            st.markdown(line)
        jam = table[cam][(table.index >= lo) & (table.index <= hi)]
        if (jam >= ev.BUSY_FROM).any() and pd.notna(row.get("station_m")) and row["station_m"] <= 800:
            st.success(f"This one jams in your window, and there's a train station "
                       f"{row['station_m']:,.0f} m away. The train might be the faster choice.")
        if pd.notna(row.get("schools_500m")) and row["schools_500m"] >= 2 and day_type == "Weekday":
            st.caption("Several schools nearby, so school drop-off and pick-up times can be worse "
                       "during term.")

days_word = "weekdays" if day_type == "Weekday" else "weekend days"
st.caption(f"Based on {ev.n_days(day_type)} {days_word} (25–31 Aug 2026), daytime only "
           f"({ev.DAY_START:02d}:00–{ev.DAY_END}:00), because the vehicle counter can't see well in the dark. "
           "\"Busy\" means busy for that road compared with its own quietest and busiest moments, "
           "so a small soi and a big junction can both show up as busy.")
