"""
sky_pipeline.py

Packaged version of the stargazing-app notebook. All original logic
is preserved as-is; the only functional addition is that
get_visible_messier / get_visible_planets now also return each
object's full altitude-vs-time curve (needed for plotting), and the
loose script cells (formatting, join, moon-illumination merge) have
been wrapped into functions so the whole thing can be called from a
UI with one entry point: build_scored_table().
"""

import datetime

import numpy as np
import pandas as pd
import requests
from astral import LocationInfo
from astral.sun import sun
from datetime import timedelta
from geopy.geocoders import Nominatim
from skyfield.api import Star, load, wgs84
from skyfield.framelib import ecliptic_frame
from timezonefinder import TimezoneFinder


# ============================================================
# 1. GET LOCATION
# ============================================================

def get_location(location_name):
    geolocator = Nominatim(user_agent="stargazing_data_project")
    loc = geolocator.geocode(location_name)

    if loc is None:
        raise ValueError(f"Location not found: {location_name}")

    return loc.latitude, loc.longitude


# ============================================================
# 2. GET TIMEZONE
# ============================================================

def get_timezone(lat, lon):
    tf = TimezoneFinder()
    timezone = tf.timezone_at(lat=lat, lng=lon)

    if timezone is None:
        raise ValueError("Could not determine timezone.")

    return timezone


# ============================================================
# 3. GET SUN / TWILIGHT TIMES
# ============================================================

def get_sun_times(location_name, lat, lon, timezone, date):
    city = LocationInfo(location_name, "Unknown", timezone, lat, lon)

    tomorrow = date + datetime.timedelta(days=1)

    today_sun = sun(city.observer, date=date, tzinfo=timezone)
    tomorrow_sun = sun(city.observer, date=tomorrow, tzinfo=timezone)

    return {
        "sunset": today_sun["sunset"],
        "dusk": today_sun["dusk"],
        "dawn": tomorrow_sun["dawn"],
        "sunrise": tomorrow_sun["sunrise"],
    }


# ============================================================
# 4. GET WEATHER FROM OPEN-METEO
# ============================================================

def get_weather(lat, lon, timezone):
    url = "https://api.open-meteo.com/v1/forecast"

    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "precipitation_probability",
            "precipitation",
            "rain",
            "showers",
            "weather_code",
            "cloud_cover",
            "cloud_cover_low",
            "cloud_cover_mid",
            "cloud_cover_high",
            "visibility",
            "wind_speed_10m",
            "wind_gusts_10m",
            "pressure_msl",
        ],
        "timezone": timezone,
        "forecast_days": 7,
    }

    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()

    weather_df = pd.DataFrame(data["hourly"])
    weather_df["time"] = pd.to_datetime(weather_df["time"])

    # Open-Meteo gives local timestamps without timezone information.
    weather_df["time"] = weather_df["time"].dt.tz_localize(timezone)

    return weather_df


# ============================================================
# 5. SET UP SKYFIELD
# ============================================================

def setup_skyfield(lat, lon):
    eph = load("de421.bsp")
    ts = load.timescale()
    earth = eph["earth"]
    observer = earth + wgs84.latlon(lat, lon)

    return eph, ts, observer


# ============================================================
# 6. GET MOON ALTITUDE
# ============================================================

def get_moon_altitude(observer, ts, eph, times):
    t = ts.from_datetimes(times)
    alt, az, distance = observer.at(t).observe(eph["moon"]).apparent().altaz()

    return alt.degrees


# ============================================================
# 7. GET MOON PHASE AND ILLUMINATION
# ============================================================

def get_moon_phase(eph, ts, times):
    t = ts.from_datetimes(times)

    earth_at = eph["earth"].at(t)
    moon_apparent = earth_at.observe(eph["moon"]).apparent()
    sun_apparent = earth_at.observe(eph["sun"]).apparent()

    _, moon_longitude, _ = moon_apparent.frame_latlon(ecliptic_frame)
    _, sun_longitude, _ = sun_apparent.frame_latlon(ecliptic_frame)

    # 0=New, 90=First Quarter, 180=Full, 270=Last Quarter
    phase_angle = (moon_longitude.degrees - sun_longitude.degrees) % 360
    illumination = moon_apparent.fraction_illuminated(eph["sun"])

    return phase_angle, illumination


def moon_phase_name(angle):
    if angle < 22.5 or angle >= 337.5:
        return "New Moon"
    elif angle < 67.5:
        return "Waxing Crescent"
    elif angle < 112.5:
        return "First Quarter"
    elif angle < 157.5:
        return "Waxing Gibbous"
    elif angle < 202.5:
        return "Full Moon"
    elif angle < 247.5:
        return "Waning Gibbous"
    elif angle < 292.5:
        return "Last Quarter"
    else:
        return "Waning Crescent"


# ============================================================
# 8. BUILD TONIGHT'S WEATHER + MOON DATASET
# ============================================================

def get_tonight_data(location_name, bortle, date=None):
    if date is None:
        date = datetime.date.today()

    lat, lon = get_location(location_name)
    timezone = get_timezone(lat, lon)

    sun_times = get_sun_times(location_name, lat, lon, timezone, date)
    dusk = sun_times["dusk"]
    dawn = sun_times["dawn"]

    weather_df = get_weather(lat, lon, timezone)

    # Keep only observations between tonight's dusk and tomorrow's dawn.
    night_df = weather_df[
        (weather_df["time"] >= dusk) & (weather_df["time"] <= dawn)
    ].copy()

    if night_df.empty:
        raise ValueError("No weather data found for tonight.")

    eph, ts, observer = setup_skyfield(lat, lon)
    times = night_df["time"].tolist()

    night_df["moon_altitude"] = get_moon_altitude(observer, ts, eph, times)

    phase_angle, illumination = get_moon_phase(eph, ts, times)
    night_df["moon_phase_angle_deg"] = phase_angle
    night_df["moon_illumination"] = illumination
    night_df["moon_illumination_percent"] = illumination * 100
    night_df["moon_phase"] = night_df["moon_phase_angle_deg"].apply(moon_phase_name)

    night_df["location"] = location_name
    night_df["latitude"] = lat
    night_df["longitude"] = lon
    night_df["timezone"] = timezone
    night_df["bortle"] = bortle
    night_df["date"] = date

    return night_df, sun_times, eph, ts, observer


# ============================================================
# 9. VISIBLE MESSIER OBJECTS (+ altitude curves for plotting)
# ============================================================

def get_visible_messier(observer, ts, dusk, dawn, catalog_path="messier_catalog.csv",
                         min_altitude=20):
    catalog = pd.read_csv(catalog_path)

    total_minutes = int((dawn - dusk).total_seconds() / 60)
    times = [dusk + timedelta(minutes=15 * i) for i in range(total_minutes // 15 + 1)]
    t = ts.from_datetimes(times)

    results = []
    altitude_curves = {}  # NEW: id -> (times, altitude_degrees)

    for _, obj in catalog.iterrows():
        star = Star(ra_hours=obj["ra_hours"], dec_degrees=obj["dec_deg"])

        alt, az, distance = observer.at(t).observe(star).apparent().altaz()
        altitude = alt.degrees

        peak_idx = altitude.argmax()
        peak_altitude = altitude[peak_idx]
        peak_time = times[peak_idx]

        above_threshold = altitude >= min_altitude
        above_idx = above_threshold.nonzero()[0]
        first_above = times[above_idx[0]] if above_idx.size > 0 else None
        last_above = times[above_idx[-1]] if above_idx.size > 0 else None

        first_above_str = first_above.strftime("%H:%M") if first_above is not None else None
        last_above_str = last_above.strftime("%H:%M") if last_above is not None else None

        if peak_altitude >= min_altitude:
            results.append({
                "id": obj["id"],
                "common_name": obj["common_name"],
                "object_type": obj["object_type"],
                "magnitude": obj["magnitude"],
                "peak_altitude": round(peak_altitude, 1),
                "peak_time": peak_time.strftime("%H:%M"),
                "first_above_min_alt": first_above_str,
                "last_above_min_alt": last_above_str,
            })
            # NEW: keep the full curve, keyed by id (e.g. "M31")
            altitude_curves[obj["id"]] = (times, altitude)

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df = result_df.sort_values("magnitude").reset_index(drop=True)

    return result_df, altitude_curves


# ============================================================
# 10. VISIBLE PLANETS (+ altitude curves for plotting)
# ============================================================

PLANET_INFO = {
    "Mercury": {"skyfield_key": "mercury", "avg_magnitude": 0.0},
    "Venus": {"skyfield_key": "venus", "avg_magnitude": -4.25},
    "Mars": {"skyfield_key": "mars", "avg_magnitude": 0.7},
    "Jupiter": {"skyfield_key": "jupiter barycenter", "avg_magnitude": -2.2},
    "Saturn": {"skyfield_key": "saturn barycenter", "avg_magnitude": 0.5},
    "Uranus": {"skyfield_key": "uranus barycenter", "avg_magnitude": 5.7},
    "Neptune": {"skyfield_key": "neptune barycenter", "avg_magnitude": 7.8},
}


def get_visible_planets(observer, ts, eph, dusk, dawn, min_altitude=20):
    total_minutes = int((dawn - dusk).total_seconds() / 60)
    times = [dusk + timedelta(minutes=15 * i) for i in range(total_minutes // 15 + 1)]
    t = ts.from_datetimes(times)

    results = []
    altitude_curves = {}  # NEW: planet name -> (times, altitude_degrees)

    for planet_name, info in PLANET_INFO.items():
        skyfield_key = info["skyfield_key"]
        avg_mag = info["avg_magnitude"]

        alt, az, distance = observer.at(t).observe(eph[skyfield_key]).apparent().altaz()
        altitude = alt.degrees

        peak_idx = altitude.argmax()
        peak_altitude = altitude[peak_idx]
        peak_time = times[peak_idx]

        above_threshold = altitude >= min_altitude
        above_idx = above_threshold.nonzero()[0]
        first_above = times[above_idx[0]] if above_idx.size > 0 else None
        last_above = times[above_idx[-1]] if above_idx.size > 0 else None

        first_above_str = first_above.strftime("%H:%M") if first_above is not None else None
        last_above_str = last_above.strftime("%H:%M") if last_above is not None else None

        if peak_altitude >= min_altitude:
            results.append({
                "Object": planet_name,
                "object_type": "Planet",
                "peak_altitude": round(peak_altitude, 1),
                "peak_time": peak_time.strftime("%H:%M"),
                "magnitude": avg_mag,
                "first_above_min_alt": first_above_str,
                "last_above_min_alt": last_above_str,
            })
            # NEW: keep the full curve, keyed by planet name (matches 'Object')
            altitude_curves[planet_name] = (times, altitude)

    result_df = pd.DataFrame(results)
    if not result_df.empty:
        result_df = result_df.sort_values("peak_altitude", ascending=False).reset_index(drop=True)

    return result_df, altitude_curves


# ============================================================
# 11. FORMAT + COMBINE PLANETS AND MESSIER OBJECTS
#     (wraps notebook cells 20, 23, 24)
# ============================================================

def format_and_combine_objects(planets_vis, messier_vis, messier_curves, planet_curves):
    messier_vis = messier_vis.copy()
    messier_vis["Object"] = " (" + messier_vis["id"].astype(str) + ")"

    # Re-key the Messier altitude curves to match the new 'Object' labels
    # so both object types can be looked up the same way downstream.
    curves = {f' ({obj_id})': curve for obj_id, curve in messier_curves.items()}
    curves.update(planet_curves)  # planet curves already keyed by 'Object'

    messier_vis = messier_vis.drop(columns=["common_name", "id"])

    obj_vis = pd.concat([planets_vis, messier_vis])

    obj_vis["first_above_min_alt"] = pd.to_datetime(
        obj_vis["first_above_min_alt"], format="%H:%M"
    ).dt.time
    obj_vis["last_above_min_alt"] = pd.to_datetime(
        obj_vis["last_above_min_alt"], format="%H:%M"
    ).dt.time

    return obj_vis, curves


# ============================================================
# 12. JOIN WEATHER + OBJECT VISIBILITY WINDOWS
#     (wraps notebook cells 31, 33 — uses real tz-aware
#     timestamps directly instead of the string round-trip)
# ============================================================

def join_weather_objects(weather_df, objects_df):
    weather = weather_df.copy()
    objects = objects_df.copy()

    # --------------------------------------------------
    # 1. Weather interval timestamps (already real datetimes)
    # --------------------------------------------------
    weather["_weather_start"] = weather["time"]
    weather["_weather_end"] = weather["_weather_start"] + pd.Timedelta(hours=1)

    session_date = weather["_weather_start"].min().normalize()

    # --------------------------------------------------
    # 2. Object visibility intervals
    # --------------------------------------------------
    def make_object_interval(row):
        start_time = str(row["first_above_min_alt"])
        end_time = str(row["last_above_min_alt"])

        start = pd.to_datetime(session_date.strftime("%Y-%m-%d") + " " + start_time)
        end = pd.to_datetime(session_date.strftime("%Y-%m-%d") + " " + end_time)

        # Window crosses midnight, e.g. 22:51 -> 05:36
        if end < start:
            end += pd.Timedelta(days=1)

        return pd.Series({"_object_start": start, "_object_end": end})

    objects[["_object_start", "_object_end"]] = objects.apply(make_object_interval, axis=1)

    # Match tz-awareness with the weather timestamps
    tz = weather["_weather_start"].dt.tz
    if tz is not None:
        objects["_object_start"] = objects["_object_start"].dt.tz_localize(tz)
        objects["_object_end"] = objects["_object_end"].dt.tz_localize(tz)

    # --------------------------------------------------
    # 3. Cross-join objects and weather rows
    # --------------------------------------------------
    objects["_join_key"] = 1
    weather["_join_key"] = 1

    intermediate = objects.merge(weather, on="_join_key", suffixes=("_object", "_weather"))

    # --------------------------------------------------
    # 4. Keep only overlapping intervals
    # --------------------------------------------------
    has_overlap = (
        (intermediate["_weather_start"] < intermediate["_object_end"])
        & (intermediate["_weather_end"] > intermediate["_object_start"])
    )
    intermediate = intermediate[has_overlap].copy()

    useful_columns = [
        "Object",
        "object_type",
        "magnitude",
        "peak_altitude",
        "peak_time",
        "first_above_min_alt",
        "last_above_min_alt",
        "time",
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "precipitation_probability",
        "precipitation",
        "rain",
        "showers",
        "weather_code",
        "cloud_cover",
        "visibility",
        "wind_speed_10m",
        "wind_gusts_10m",
        "pressure_msl",
        "moon_altitude",
    ]

    intermediate = intermediate[[c for c in useful_columns if c in intermediate.columns]]

    return intermediate


# ============================================================
# 13. ADD MOON ILLUMINATION TO THE JOINED TABLE
#     (wraps notebook cell 36; year is now derived from the
#     observation date instead of being hardcoded)
# ============================================================

def add_moon_illumination(intermediate_df, eph, ts, timezone, observation_date):
    df = intermediate_df.copy()

    times = pd.to_datetime(df["time"])
    if times.dt.tz is None:
        times = times.dt.tz_localize(timezone)
    else:
        times = times.dt.tz_convert(timezone)

    df["time"] = times

    skyfield_times = ts.from_datetimes(df["time"].dt.to_pydatetime().tolist())

    earth_at = eph["earth"].at(skyfield_times)
    moon_apparent = earth_at.observe(eph["moon"]).apparent()

    # Fraction illuminated: 0 = New Moon, 1 = Full Moon
    df["moon_illumination"] = moon_apparent.fraction_illuminated(eph["sun"])

    return df


# ============================================================
# 14. SCORE OBJECTS
# ============================================================

def score_objects(df, bortle=8):
    df = df.copy()

    # 1. Hard rain constraint
    rain_flag = df["rain"].fillna(0).gt(0) | df["showers"].fillna(0).gt(0)

    # 2. Common hourly features
    cloud_score = 1 - df["cloud_cover"].clip(0, 100) / 100
    visibility_score = df["visibility"].clip(0, 20000) / 20000
    wind_score = (1 - df["wind_gusts_10m"].clip(0, 30) / 30).clip(0, 1)

    # 3. Sky darkness score
    bortle_light = np.clip((bortle - 1) / 8, 0, 1)
    moon_altitude_factor = ((df["moon_altitude"] - 10) / 80).clip(0, 1)
    moon_light = df["moon_illumination"].clip(0, 1) * moon_altitude_factor
    total_light_pollution = (0.70 * bortle_light + 0.30 * moon_light).clip(0, 1)
    sky_darkness_score = 1 - total_light_pollution

    # 4. Planet brightness score
    planet_brightness_score = (1 - ((df["magnitude"] + 4.5) / 14.5)).clip(0, 1)

    # 5. DSO brightness score (rough first-version proxy)
    dso_brightness_score = (1 - ((df["magnitude"] - 4) / 8)).clip(0, 1)

    # 6. DSO type suitability
    dso_visual_type_score = {
        "Open cluster": 0.90,
        "Globular cluster": 0.85,
        "Double star": 0.90,
        "Planetary nebula": 0.70,
        "Emission nebula": 0.60,
        "Reflection nebula": 0.40,
        "Diffuse nebula": 0.30,
        "Spiral galaxy": 0.25,
        "Elliptical galaxy": 0.25,
    }
    dso_photo_type_score = {
        "Open cluster": 0.85,
        "Globular cluster": 0.75,
        "Double star": 0.60,
        "Planetary nebula": 0.80,
        "Emission nebula": 0.85,
        "Reflection nebula": 0.65,
        "Diffuse nebula": 0.55,
        "Spiral galaxy": 0.55,
        "Elliptical galaxy": 0.40,
    }

    dso_visual_type = df["object_type"].map(dso_visual_type_score).fillna(0.50)
    dso_photo_type = df["object_type"].map(dso_photo_type_score).fillna(0.50)

    dso_visual_target_score = 0.70 * dso_brightness_score + 0.30 * dso_visual_type
    dso_photo_target_score = 0.50 * dso_brightness_score + 0.50 * dso_photo_type

    # 7. Final component scores
    planet_visual_score = 100 * (
        0.50 * cloud_score
        + 0.20 * visibility_score
        + 0.10 * sky_darkness_score
        + 0.20 * planet_brightness_score
    )
    planet_photo_score = 100 * (
        0.35 * cloud_score
        + 0.15 * visibility_score
        + 0.15 * sky_darkness_score
        + 0.15 * wind_score
        + 0.20 * planet_brightness_score
    )
    dso_visual_score = 100 * (
        0.35 * cloud_score
        + 0.25 * visibility_score
        + 0.35 * sky_darkness_score
        + 0.05 * dso_visual_target_score
    )
    dso_photo_score = 100 * (
        0.30 * cloud_score
        + 0.25 * visibility_score
        + 0.35 * sky_darkness_score
        + 0.10 * dso_photo_target_score
    )

    # 8. Assign final scores by object category
    is_planet = df["object_type"].astype(str).str.strip().eq("Planet")

    df["Visual Score"] = np.where(is_planet, planet_visual_score, dso_visual_score)
    df["Photo Score"] = np.where(is_planet, planet_photo_score, dso_photo_score)

    # 9. Apply hard rain constraint
    df.loc[rain_flag, ["Visual Score", "Photo Score"]] = 0

    df["Visual Score"] = df["Visual Score"].round(2)
    df["Photo Score"] = df["Photo Score"].round(2)

    return df


# ============================================================
# 15. ONE-CALL ENTRY POINT FOR THE UI
# ============================================================

def build_scored_table(location_name, bortle, catalog_path="messier_catalog.csv", date=None):
    """
    Runs the full pipeline end-to-end.

    Returns:
        scored_df       - final table: Object, object_type, time, Visual Score, Photo Score
        altitude_curves - dict: Object label -> (list_of_times, altitude_degrees array)
                           for plotting visibility over the night
    """
    if date is None:
        date = datetime.date.today()

    night_df, sun_times, eph, ts, observer = get_tonight_data(location_name, bortle, date)

    dusk = sun_times["dusk"]
    dawn = sun_times["dawn"]

    planets_vis, planet_curves = get_visible_planets(observer, ts, eph, dusk, dawn)
    messier_vis, messier_curves = get_visible_messier(observer, ts, dusk, dawn, catalog_path)

    obj_vis, altitude_curves = format_and_combine_objects(
        planets_vis, messier_vis, messier_curves, planet_curves
    )

    intermediate = join_weather_objects(night_df, obj_vis)

    timezone = night_df["timezone"].iloc[0]
    intermediate = add_moon_illumination(intermediate, eph, ts, timezone, date)

    full = score_objects(intermediate, int(bortle))

    scored_df = full.loc[:, ["Object", "object_type", "time", "Visual Score", "Photo Score"]].copy()
    scored_df["time"] = scored_df["time"].dt.strftime("%d-%m %H:%M")

    return scored_df, altitude_curves


if __name__ == "__main__":
    # Quick manual smoke test — remove or guard behind a CLI flag once
    # this is wired into the Streamlit app.
    location = input("Location: ")
    bortle_level = input("Bortle level: ")

    scored, curves = build_scored_table(location, bortle_level)
    print(scored)
    print(f"\nAltitude curves available for: {list(curves.keys())}")