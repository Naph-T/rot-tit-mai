"""Page: Does rain make it worse?"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import everyday as ev

res = ev.engine()
data, S, T = res.data, res.summary, res.rain_test

st.title("Does rain make traffic worse?")
st.write("Everyone in Bangkok 'knows' rain makes traffic terrible. We scraped the weather for the "
         "same week as the camera photos to check.")

diff = 100 * S["rain_diff"]
lo, hi = 100 * S["rain_ci_low"], 100 * S["rain_ci_high"]
crosses_zero = lo <= 0 <= hi
st.subheader("No clear rain effect on traffic in the study week" if crosses_zero
             else f"Traffic was {'lighter' if diff < 0 else 'heavier'} during rain in the study week")
st.caption("25–31 August 2026 · 100 BMA traffic cameras · weather from Don Mueang and Suvarnabhumi airports")
st.write(
    f"Rain fell during about {T.get('rain_hours', 0):.0f} daytime hours across {T.get('rain_days', 0)} days. "
    f"In those hours the cameras averaged {abs(diff):.0f} points {'lower' if diff < 0 else 'higher'} on the "
    "0–100 congestion scale than at the same time on dry days.")
st.write(
    f"The 95% range for that difference runs from {lo:+.0f} to {hi:+.0f} points. "
    + ("Because it includes zero, the difference cannot be told apart from ordinary day-to-day variation. "
       "Measuring the effect properly would take a longer record with more rain."
       if crosses_zero else
       "The range does not include zero, but it rests on one week of data with only a few showers."))

# --- a rainy day vs a normal day -------------------------------------------
rainy_days = sorted({t.date() for t in res.city.loc[res.city["rain"], "timestamp"]})
if rainy_days:
    st.markdown("#### What a rainy day looked like")
    day = st.selectbox("Rainy day", rainy_days, format_func=lambda d: d.strftime("%A %d %B"))
    d = (data[(data["date"] == day) & ~data["is_dark"]].groupby("timestamp")
         .agg(now=("congestion", "mean"), usual=("expected", "mean")).reset_index())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["timestamp"], y=d["usual"], name="A normal dry day",
                             line=dict(color=ev.GREY, width=2, dash="dot"),
                             hovertemplate="usual %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["timestamp"], y=d["now"], name=f"{day:%a %d %b}",
                             line=dict(color="#2a78d6", width=2.5),
                             hovertemplate="%{x|%H:%M} · %{y:.2f}<extra></extra>"))
    if len(d):
        ev.shade_rain(fig, day, d["timestamp"].min(), d["timestamp"].max())
    fig.update_layout(height=320, margin=ev.MARGIN, hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0),
                      yaxis=dict(title="Average of all cameras", range=[0, 1]))
    st.plotly_chart(fig, width="stretch")
    st.caption("Blue shading = when it was raining. If rain made things worse, the blue line would climb "
               "above the dotted one inside the shading.")

# --- why we can't be sure ----------------------------------------------------
st.markdown("#### Why we can't be sure")
a, b = st.columns([3, 2])
with a:
    st.write(
        "We wouldn't read too much into this result. The cameras don't see well in the rain. Water on "
        "the lens blurs the picture, and even after our correction a jammed road can come out looking "
        "emptier than it really was.")
    st.write(
        "The weather data isn't from the junctions either. It comes from Don Mueang and Suvarnabhumi "
        "airports, about 20–25 km away, so a storm over Victory Monument might not show up in it at all "
        "(and rain at the airport might never reach the city).")
    st.write(
        f"There also wasn't much rain to work with. It only started raining {S['n_rain_onsets']} times "
        "during the day all week, and both weekend afternoons were wet, so we had no dry weekend "
        "afternoon to compare with.")
with b:
    # the heaviest rain we have in daylight, and the camera that 'lost' the most traffic
    wet = data[~data["is_dark"] & (data["rain_intensity"] == data.loc[~data["is_dark"], "rain_intensity"].max())
               & data["anomaly"].notna()]
    shown = False
    for _, r in wet.sort_values("anomaly").head(15).iterrows():
        pics = ev.photos(r["camera_id"])
        hit = pics[pics["slot"] == r["timestamp"]] if not pics.empty else pics
        if len(hit):
            st.image(hit.iloc[0]["path"], width="stretch",
                     caption=f"Camera {r['camera_id']} in heavy rain, {r['timestamp']:%a %d %b %H:%M}. "
                             f"Usually busy at this time; our counter found {r['vehicle_count']:.0f} "
                             "vehicles. One photo cannot show whether traffic was light or the rain "
                             "hid the vehicles.")
            shown = True
            break
    if not shown:
        st.caption("(Rain photo not available on this computer.)")
