"""
app.py -- "Rot Tit Mai?" (รถติดไหม, "is traffic bad?")
A Bangkok traffic dashboard built from a week of BMA traffic-camera photos.

    streamlit run app.py

The pages are in views/, the shared loading code is in everyday.py.
"""

# Pressed Run in VS Code (plain `python app.py`)? Streamlit needs its own
# server, so start it properly instead.
if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is None:
        import subprocess
        import sys
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))

import streamlit as st

import data_engineering as de
import everyday as ev

st.set_page_config(page_title="Rot Tit Mai? · Bangkok traffic", page_icon="🚦", layout="wide")

if not de.CCTV_CLEAN_CSV.exists():
    st.error("data/cctv_clean.csv is missing. Run `python run_real.py` first to count the vehicles "
             "in the camera photos.")
    st.stop()

with st.spinner("Loading a week of camera data. The first time takes about a minute..."):
    ev.engine()

pages = {
    "Plan your trip": [
        st.Page("views/plan.py", title="Departure planner", icon=":material/schedule:", default=True),
        st.Page("views/busy_map.py", title="Congestion map", icon=":material/map:"),
        st.Page("views/camera.py", title="Camera view", icon=":material/photo_camera:"),
        st.Page("views/rain.py", title="Does rain make it worse?", icon=":material/rainy:"),
    ],
    "About the project": [
        st.Page("views/details.py", title="Behind the numbers", icon=":material/query_stats:"),
        st.Page("views/about.py", title="How we made this", icon=":material/info:"),
    ],
}

st.sidebar.markdown("### 🚦 Rot Tit Mai?")
st.sidebar.caption("รถติดไหม · How busy Bangkok junctions usually are, from 100 city traffic cameras "
                   "(25–31 Aug 2026).")
st.navigation(pages).run()
