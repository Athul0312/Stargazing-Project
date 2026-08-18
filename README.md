# Stargazing-Project


# Stargazing Visibility Analysis & Scoring

A Python-based data analysis project that combines astronomical, weather, and geospatial data to evaluate stargazing conditions throughout the night.

## What it does

- Takes a user-provided location and Bortle sky-darkness level.
- Retrieves hourly weather data for the location.
- Calculates astronomical object positions and visibility throughout the night.
- Derives object visibility intervals based on altitude.
- Calculates moon altitude and illumination.
- Joins astronomical visibility intervals with hourly weather conditions.
- Generates separate weighted scores for visual observation and astrophotography.
- Provides an interactive Streamlit interface for exploring the results.

## Data & Analysis

The project combines:

- **Astronomical data** — planetary and Messier object positions calculated using Skyfield.
- **Weather data** — hourly cloud cover, precipitation, visibility, wind and other conditions from the Open-Meteo API.
- **Geospatial data** — latitude, longitude and timezone derived from the input location.

The pipeline processes these inputs to determine when objects are observable and evaluate the conditions during those periods.

## Tech Stack

- Python
- Pandas
- NumPy
- Skyfield
- Open-Meteo API
- Streamlit

