import streamlit as st
import pandas as pd
from sky_pipeline import build_scored_table, get_tonight_data

st.title("Sky Score")

location = st.text_input("Location", "Bengaluru")
bortle = st.slider("Bortle level", 1, 9, 5)

col1, col2 = st.columns(2)
objects_clicked = col1.button("Get tonight's objects")
sky_clicked = col2.button("Get tonight's sky")


def get_windows(df, mask, time_col="time"):
    """Return list of (start, end) tuples for contiguous True runs in mask."""
    windows = []
    start = None
    prev_t = None
    for t, m in zip(df[time_col], mask):
        if m:
            if start is None:
                start = t
            prev_t = t
        else:
            if start is not None:
                windows.append((start, prev_t))
                start = None
    if start is not None:
        windows.append((start, prev_t))
    return windows


def format_windows(windows):
    if not windows:
        return "None"
    return ", ".join(f"{s.strftime('%H:%M')}\u2013{e.strftime('%H:%M')}" for s, e in windows)


# ---- Objects ----
if objects_clicked:
    scored, curves = build_scored_table(location, bortle)
    st.session_state["scored"] = scored
    st.session_state["curves"] = curves

if "scored" in st.session_state:
    st.subheader("Tonight's objects")

    best = (
        st.session_state["scored"]
        .sort_values("Visual Score", ascending=False)
        .groupby("Object", as_index=False)
        .first()
        .sort_values("Visual Score", ascending=False)
    )
    st.dataframe(best, hide_index=True)

    obj_choice = st.selectbox(
        "Pick an object", st.session_state["scored"]["Object"].unique()
    )
    obj_data = st.session_state["scored"][
        st.session_state["scored"]["Object"] == obj_choice
    ].set_index("time")[["Visual Score", "Photo Score"]]
    st.line_chart(obj_data)

# ---- Sky / weather ----
if sky_clicked:
    night_df, sun_times, eph, ts, observer = get_tonight_data(location, bortle)
    st.session_state["night_df"] = night_df

if "night_df" in st.session_state:
    night_df = st.session_state["night_df"]

    st.subheader("Tonight's sky conditions")

    # ---- Facts: moon ----
    avg_illumination = night_df["moon_illumination_percent"].mean()
    moon_phase = night_df["moon_phase"].mode().iloc[0]

    st.metric("Moon phase", moon_phase)
    st.metric("Avg. moon illumination", f"{avg_illumination:.1f}%")

    # ---- Facts: rain / cloud windows ----
    rain_mask = (night_df["rain"].fillna(0) > 0) | (night_df["showers"].fillna(0) > 0)
    cloud75_mask = night_df["cloud_cover"] > 75
    cloud90_mask = night_df["cloud_cover"] > 90

    st.markdown(f"**Rain/showers expected:** {format_windows(get_windows(night_df, rain_mask))}")
    st.markdown(f"**Cloud cover > 75%:** {format_windows(get_windows(night_df, cloud75_mask))}")
    st.markdown(f"**Cloud cover > 90%:** {format_windows(get_windows(night_df, cloud90_mask))}")

    # ---- Plots ----
    WEATHER_PARAMS = {
        "Cloud Cover (%)": "cloud_cover",
        "Visibility (m)": "visibility",
        "Wind Gusts (km/h)": "wind_gusts_10m",
        "Rain (mm)": "rain",
        "Showers (mm)": "showers",
        "Moon Altitude (\u00b0)": "moon_altitude",
    }

    param_choice = st.selectbox("Pick a weather parameter", list(WEATHER_PARAMS.keys()))
    col = WEATHER_PARAMS[param_choice]

    night_data = night_df.set_index("time")[[col]]
    st.line_chart(night_data)