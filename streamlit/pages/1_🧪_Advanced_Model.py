from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import combined_dss_adv


st.set_page_config(page_title="Advanced model | Cropwise", page_icon="🧪", layout="wide")
st.title("🧪 Advanced model: tropical regions")
st.caption("For all tropical regions, rank crop options using regional climate, soil conditions, predicted yield, and prices.")

weather_mode = st.radio(
    "Weather data source",
    ["Self-load", "Enter manually"],
    index=0,
    horizontal=True,
    help="Weather values load from the Open-Meteo Climate API by default.",
)
manual_weather = weather_mode == "Enter manually"

with st.form("advanced_model_form"):
    st.subheader("Location coordinates")
    location_col1, location_col2, hectares_col = st.columns(3)
    with location_col1:
        latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=4.2, step=0.01)
    with location_col2:
        longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=102.0, step=0.01)
    with hectares_col:
        hectares = st.number_input("Farm size (hectares)", min_value=0.1, max_value=10000.0, value=1.0, step=0.1)

    st.subheader("Climate forecast")
    weather_col1, weather_col2, weather_col3 = st.columns(3)
    with weather_col1:
        avg_temp_max = st.number_input("Average maximum temperature (°C)", value=31.0, disabled=not manual_weather)
    with weather_col2:
        avg_temp_min = st.number_input("Average minimum temperature (°C)", value=23.0, disabled=not manual_weather)
    with weather_col3:
        total_rainfall = st.number_input("Total rainfall (mm/year)", min_value=0.0, value=2400.0, disabled=not manual_weather)

    st.subheader("Soil data")
    soil_col1, soil_col2, soil_col3, soil_col4, soil_col5, soil_col6, soil_col7 = st.columns(7)
    with soil_col1:
        soil_ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=5.8, step=0.1)
    with soil_col2:
        soc = st.number_input("SOC", min_value=0.0, value=2.0, help="Soil organic carbon, using the model's training units.")
    with soil_col3:
        cec = st.number_input("CEC", min_value=0.0, value=15.0, help="Cation exchange capacity, using the model's training units.")
    with soil_col4:
        nitrogen = st.number_input("Nitrogen", min_value=0.0, value=50.0, help="Use the same units as the model's training data.")
    with soil_col5:
        clay = st.number_input("Clay", min_value=0.0, value=30.0, help="Use the same units as the model's training data.")
    with soil_col6:
        fertility = st.selectbox(
            "Fertility",
            ["high", "moderate", "low"],
            help=(
                "High – Consistently productive soil, good organic matter and healthy crop growth, Nitrogen > 0.25%.\n\n"
                "Moderate – Average productivity, some organic matter, occasional fertilisation needed, Nitrogen between 0.10–0.25%.\n\n"
                "Low – Poor productivity, little organic matter and frequent signs of nutrient deficiency."
            ),
        )
    with soil_col7:
        salinity = st.selectbox(
            "Salinity",
            ["low (<4 dS/m)", "moderate", "high"],
            help="Choose the salinity level based on a soil test, if available.",
        )

    submitted = st.form_submit_button("Rank suitable crops", type="primary", use_container_width=True)

if submitted:
    weather = None if not manual_weather else {
        "avg_temp_max": avg_temp_max,
        "avg_temp_min": avg_temp_min,
        "total_rainfall": total_rainfall,
    }
    soil = {
        "pH": soil_ph,
        "soc": soc,
        "cec": cec,
        "nitrogen": nitrogen,
        "clay": clay,
        "fertility": fertility,
        "salinity": salinity,
    }
    try:
        st.session_state["advanced_results"] = combined_dss_adv(
            latitude, longitude, hectares, soil, weather
        )
        st.session_state["advanced_coordinates"] = (latitude, longitude)
        st.session_state["advanced_error"] = None
    except Exception as exc:
        st.session_state["advanced_error"] = str(exc)

if st.session_state.get("advanced_error"):
    st.error(st.session_state["advanced_error"])

results = st.session_state.get("advanced_results")
if results is not None:
    st.divider()
    lat, lon = st.session_state.get("advanced_coordinates", (latitude, longitude))
    st.subheader("Top 10 crops by composite score")
    st.caption(f"Coordinates entered: {lat:.4f}, {lon:.4f}")
    display_results = results.rename(columns={
        "crop_species": "Crop",
        "ScientificName": "Scientific name",
        "overall_score": "Eco score",
        "predicted_yield_t_ha": "Predicted yield (t/ha)",
        "price": "Price (RM/kg)",
        "estimated_revenue_rm": "Estimated revenue (RM)",
        "farm_yield_tonnes": "Farm yield (tonnes)",
    }).copy()
    display_results["Composite score (0–100)"] = results["composite_score"] * 100
    st.dataframe(
        display_results[[
            "Crop", "Scientific name", "Eco score",
            "Composite score (0–100)", "Predicted yield (t/ha)",
            "Farm yield (tonnes)", "Estimated revenue (RM)",
        ]],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Eco score": st.column_config.NumberColumn(format="%.1f"),
            "Composite score (0–100)": st.column_config.NumberColumn(format="%.1f"),
            "Predicted yield (t/ha)": st.column_config.NumberColumn(format="%.2f"),
            "Farm yield (tonnes)": st.column_config.NumberColumn(format="%.2f"),
            "Estimated revenue (RM)": st.column_config.NumberColumn(format="RM %.0f"),
        },
    )

st.caption(
    "Composite score = 50% normalized EcoCrop suitability score + "
    "50% normalized estimated revenue. Both components are min-max scaled "
    "across the evaluated crops before combining."
)
