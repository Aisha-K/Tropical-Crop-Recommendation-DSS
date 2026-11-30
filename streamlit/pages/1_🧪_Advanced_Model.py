from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import load_eco_suitability_data, predict_yield_adv


st.set_page_config(page_title="Advanced model | Cropwise", page_icon="🧪", layout="wide")
st.title("🧪 Advanced model")
st.caption("Explore crop yield predictions using custom climate and soil measurements.")

with st.form("advanced_model_form"):
    st.subheader("Location coordinates")
    location_col1, location_col2 = st.columns(2)
    with location_col1:
        latitude = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=4.2, step=0.01)
    with location_col2:
        longitude = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=102.0, step=0.01)

    st.subheader("Weather data")
    weather_col1, weather_col2, weather_col3 = st.columns(3)
    with weather_col1:
        avg_temp_max = st.number_input("Average maximum temperature (°C)", value=31.0)
    with weather_col2:
        avg_temp_min = st.number_input("Average minimum temperature (°C)", value=23.0)
    with weather_col3:
        total_rainfall = st.number_input("Total rainfall (mm/year)", min_value=0.0, value=2400.0)

    st.subheader("Soil data")
    soil_col1, soil_col2, soil_col3, soil_col4, soil_col5 = st.columns(5)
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

    submitted = st.form_submit_button("Predict crop yields", type="primary", use_container_width=True)

if submitted:
    weather = {
        "avg_temp_max": avg_temp_max,
        "avg_temp_min": avg_temp_min,
        "total_rainfall": total_rainfall,
    }
    soil = {"pH": soil_ph, "soc": soc, "cec": cec, "nitrogen": nitrogen, "clay": clay}
    try:
        st.session_state["advanced_results"] = predict_yield_adv(
            load_eco_suitability_data(), weather, soil
        )
        st.session_state["advanced_coordinates"] = (latitude, longitude)
        st.session_state["advanced_error"] = None
    except Exception as exc:
        st.session_state["advanced_error"] = str(exc)

if st.session_state.get("advanced_error"):
    st.error(f"Could not generate predictions: {st.session_state['advanced_error']}")

results = st.session_state.get("advanced_results")
if results is not None:
    st.divider()
    lat, lon = st.session_state.get("advanced_coordinates", (latitude, longitude))
    st.subheader("Top 10 predicted crops")
    st.caption(f"Coordinates entered: {lat:.4f}, {lon:.4f}")
    st.dataframe(
        results.rename(columns={
            "crop_species": "Crop",
            "ScientificName": "Scientific name",
            "predicted_yield_t_ha": "Predicted yield (t/ha)",
        })[["Crop", "Scientific name", "Predicted yield (t/ha)"]],
        use_container_width=True,
        hide_index=True,
        column_config={"Predicted yield (t/ha)": st.column_config.NumberColumn(format="%.2f")},
    )
