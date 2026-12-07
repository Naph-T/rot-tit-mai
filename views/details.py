"""Page: Behind the numbers (the analysis, for anyone curious)"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import everyday as ev
import predictive_engine as pe

res = ev.engine()
data, S = res.data, res.summary
cams = ev.cameras()
BLUES = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]


def pts(x: float) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{100 * x:+.0f} pts"


st.title("Behind the numbers")
st.write("The other pages keep things simple. This one shows how the numbers were made and how much "
         "you can trust them. A bit more technical, but we tried to keep it readable.")

days = sorted(data["date"].unique())
day = st.selectbox("Day to look at", days, index=len(days) - 1, format_func=lambda d: d.strftime("%a %d %b"))

t_week, t_clean, t_rain, t_model = st.tabs(
    ["The week", "Cleaning the counts", "Rain in detail", "Can we predict it?"])

# ---------------------------------------------------------------------------
with t_week:
    st.subheader("Every day, hour by hour")
    heat = res.patterns["heatmap"]
    heat = heat[[h for h in heat.columns if h < pe.DAY_END_H]]
    fig = px.imshow(heat.to_numpy(), x=[f"{h}:00" for h in heat.columns],
                    y=[d.strftime("%a %d %b") for d in heat.index], aspect="auto",
                    color_continuous_scale=BLUES, zmin=0, zmax=1, labels=dict(color="How busy"))
    fig.update_traces(hovertemplate="%{y} · %{x} · %{z:.2f}<extra></extra>", xgap=2, ygap=2)
    fig.update_layout(height=330, margin=ev.MARGIN)
    st.plotly_chart(fig, width="stretch")
    st.caption("Average of all cameras. Darker = busier. Thursday 27 Aug has fewer photos than the other days.")

    a, b = st.columns(2)
    with a:
        st.subheader("Camera peak")
        pc = res.patterns["per_camera"]
        peaks = pc["peak_hour"].value_counts().reindex(range(pe.DAY_START_H, pe.DAY_END_H), fill_value=0)
        fig = px.bar(x=peaks.index, y=peaks.values, color_discrete_sequence=["#2a78d6"],
                     labels={"x": "Busiest hour", "y": "Number of cameras"})
        fig.update_traces(hovertemplate="%{x}:00 · %{y} cameras<extra></extra>")
        fig.update_layout(height=300, margin=ev.MARGIN, bargap=0.15, xaxis=dict(dtick=1))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.subheader("How 'how busy' is measured")
        st.markdown(
            "Each camera sees a different piece of road, so raw car counts can't be compared. "
            "A camera on an 8-lane road sees 40 cars when it's quiet; one on a small soi sees 5 when it's "
            "jammed. So for every camera we take:\n\n"
            "- its **quiet level** (the 5th percentile of its daytime counts) = **0**\n"
            "- its **busy level** (the 98th percentile) = **1**\n\n"
            "and put every count on that scale. It also cancels out cars that are always parked in view.")

# ---------------------------------------------------------------------------
with t_clean:
    st.subheader("From jumpy photo counts to a smooth line")
    st.write("One photo every 10 minutes is a noisy sample. A red light fills the road, a green light "
             "empties it. We use a Kalman filter, a standard way to follow a signal through noise, and "
             "we let it trust dark and glary photos less than clear ones.")
    cam = st.selectbox("Camera", cams["camera_id"].tolist(), format_func=ev.cam_label, key="cam_clean")
    g = data[(data["camera_id"] == cam) & (data["date"] == day)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["timestamp"], y=g["vehicle_count"], mode="markers", name="Photo count",
                             marker=dict(color=ev.GREY, size=8, opacity=0.6),
                             customdata=g["environmental_condition"],
                             hovertemplate="%{y:.0f} · %{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(x=g["timestamp"], y=g["count_filtered"], name="Filtered (uses only the past)",
                             line=dict(color="#2a78d6", width=2),
                             hovertemplate="%{x|%H:%M} · %{y:.1f}<extra></extra>"))
    fig.update_layout(height=360, hovermode="x unified", margin=ev.MARGIN,
                      yaxis=dict(title="Vehicles in the photo", rangemode="tozero"),
                      legend=dict(orientation="h", y=1.1, x=0))
    st.plotly_chart(fig, width="stretch")

    a, b = st.columns(2)
    with a:
        st.markdown("**How noisy each kind of photo is**")
        noise = res.condition_noise.sort_values().reset_index()
        noise.columns = ["condition", "noise"]
        fig = px.bar(noise, x="noise", y="condition", orientation="h", color_discrete_sequence=["#2a78d6"],
                     text=noise["noise"].map("±{:.0%}".format), labels={"noise": "", "condition": ""})
        fig.update_traces(textposition="outside", cliponaxis=False,
                          hovertemplate="%{y}: ±%{x:.0%}<extra></extra>")
        fig.update_layout(height=260, margin=ev.MARGIN, xaxis_tickformat=".0%")
        st.plotly_chart(fig, width="stretch")
        st.caption("Worked out from the data: how far a photo's count usually is from its neighbours.")
    with b:
        st.markdown("**What the vehicle counter gets wrong**")
        st.markdown(
            "We counted 158 photos by hand (two of us counted each one) and compared. We picked extra "
            "rainy and hard photos on purpose. On those, the detector alone (YOLO) was off by about "
            "**8 vehicles** per photo, almost always too low:\n"
            "- in the rain it calls cars a \"cell phone\" or a \"boat\"\n"
            "- it finds the rider but not the motorcycle under them\n"
            "- it misses small cars far away\n"
            "- some photos are just blank white (a camera glitch) and came out as 0\n\n"
            "So we fitted a small correction model on our hand counts. It looks at everything the detector "
            "saw, even the unsure guesses and odd labels, plus how sharp and bright the photo is. Tested "
            "on cameras it had never seen, it's off by about **5 vehicles** in a photo with about 17, and "
            "busy roads no longer come out as empty. Blank photos now count as missing, not 0.\n\n"
            "It still misses most vehicles **after dark** and it counts **parked cars** too, so everything "
            "on this site uses daytime only, and each camera is compared with itself.")

# ---------------------------------------------------------------------------
with t_rain:
    T = res.rain_test
    st.subheader("Rain vs the same time on dry days")
    st.write(f"Each rainy moment is compared with the **same camera, same time of day, on the other dry days**. "
             f"Result: {pts(S['rain_diff'])} with a 95% range of {100 * S['rain_ci_low']:+.0f} to "
             f"{100 * S['rain_ci_high']:+.0f} (bootstrapped by whole days, since showers hit all cameras at once). "
             f"Mann-Whitney p = {S['rain_p_value']:.2f}.")
    a, b = st.columns(2)
    with a:
        t = res.rain_table
        fig = px.bar(t, x="mean_anomaly", y="state", orientation="h", color_discrete_sequence=["#2a78d6"],
                     text=t["mean_anomaly"].map(pts), custom_data=["time_slots"],
                     labels={"mean_anomaly": "Difference from normal", "state": ""})
        fig.update_traces(hovertemplate="%{y} · %{x:+.1%} · %{customdata[0]} slots<extra></extra>",
                          textposition="auto", cliponaxis=False)
        fig.add_vline(x=0, line=dict(color=ev.GREY, width=1))
        fig.update_layout(height=280, margin=ev.MARGIN, xaxis_tickformat="+.0%",
                          yaxis=dict(categoryorder="array", categoryarray=t["state"].tolist()[::-1]))
        st.plotly_chart(fig, width="stretch")
        st.caption("Each slot is 10 minutes. The heavy-rain bar is only a few slots, and the camera blur "
                   "pushes it down.")
    with b:
        ec = res.event_curve
        if not ec.empty:
            fig = go.Figure(go.Scatter(x=ec["offset_min"], y=ec["anomaly"], mode="lines+markers",
                                       line=dict(color="#2a78d6", width=2),
                                       hovertemplate="%{x:+d} min · %{y:+.1%}<extra></extra>"))
            fig.add_vline(x=0, line=dict(color=ev.GREY, dash="dot"), annotation_text="rain starts")
            fig.add_hline(y=0, line=dict(color=ev.GREY, width=1))
            fig.update_layout(height=280, margin=ev.MARGIN, xaxis_title="Minutes after rain starts",
                              yaxis=dict(title="Change vs the hour before", tickformat="+.0%"))
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Average of {S['n_rain_onsets']} times rain started. Too few to call it a pattern.")
    with st.expander("The weather we scraped"):
        w = res.weather[res.weather["timestamp"].dt.date == day]
        st.dataframe(w[["timestamp", "station", "temp_c", "humidity_pct", "wind_kmh", "condition", "is_rain"]],
                     hide_index=True, width="stretch", height=300)

# ---------------------------------------------------------------------------
with t_model:
    M = res.model
    st.subheader("Does knowing the weather help predict traffic?")
    st.write(f"We trained a Random Forest on the first {len(M['train_days'])} days and tested it on the last "
             f"{len(M['test_days'])}, once with the weather and once without. If rain mattered, the version "
             "with weather should make smaller mistakes.")
    mm = M["models"]
    a, b = st.columns(2)
    with a:
        fig = px.bar(mm, x="mae", y="model", orientation="h", color_discrete_sequence=["#2a78d6"],
                     text=mm["mae"].map("{:.3f}".format), labels={"mae": "Average mistake (lower = better)",
                                                                  "model": ""})
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(height=250, margin=ev.MARGIN, xaxis_rangemode="tozero",
                          yaxis=dict(categoryorder="array", categoryarray=mm["model"].tolist()[::-1]))
        st.plotly_chart(fig, width="stretch")
    with b:
        imp = M["importance"]
        fig = px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=["#2a78d6"],
                     labels={"importance": "How much it helps", "feature": ""})
        fig.update_layout(height=250, margin=ev.MARGIN,
                          yaxis=dict(categoryorder="array", categoryarray=imp["feature"].tolist()[::-1]))
        st.plotly_chart(fig, width="stretch")
    st.info("All three are basically tied. The usual pattern for that camera at that time of day "
            "(`profile`) does nearly all the work, and adding the weather doesn't help. With only five "
            "training days and a few showers, that's a statement about this week, not proof that weather "
            "never matters.")
