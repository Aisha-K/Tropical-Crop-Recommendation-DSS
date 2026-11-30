from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import combined_dss_MY, load_yield_training_data


st.set_page_config(
    page_title="Cropwise | Malaysian crop recommendations",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
    [data-testid="stMetric"] { background: #f5f7fa; border: 1px solid #e0e0e0;
      padding: 1rem; border-radius: 14px; }
    div[data-testid="stForm"] { border: 1px solid #e0e0e0; border-radius: 16px;
      padding: 1.25rem; background: #ffffff; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_locations() -> pd.DataFrame:
    return (
        load_yield_training_data()[["state", "district"]]
        .dropna()
        .drop_duplicates()
        .sort_values(["state", "district"])
        .reset_index(drop=True)
    )


st.title("🌱 Cropwise")
st.caption("Malaysian crop recommendations shaped by local climate, soil, yield, and market data.")

st.subheader("Your farm")
st.write("Choose your location and farm size to see the ten strongest crop options.")

locations = load_locations()
states = locations["state"].unique().tolist()
with st.form("malaysia_recommendation_form"):
    location_col, size_col = st.columns([1, 1])
    with location_col:
        state = st.selectbox("State", states, key="my_state")
        districts = locations.loc[locations["state"] == state, "district"].tolist()
        district = st.selectbox("District", districts, key="my_district")
    with size_col:
        hectares = st.number_input(
            "Farm size (hectares)", min_value=0.1, max_value=10000.0,
            value=1.0, step=0.1, help="Enter the total area available for planting.",
        )
        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "Find suitable crops", type="primary", use_container_width=True
        )

if submitted:
    with st.spinner("Combining district suitability, yield, and price data…"):
        try:
            st.session_state["my_results"] = combined_dss_MY(state, district, hectares)
            st.session_state["my_error"] = None
        except Exception as exc:
            st.session_state["my_error"] = str(exc)

if st.session_state.get("my_error"):
    st.error(f"Could not generate recommendations: {st.session_state['my_error']}")

results = st.session_state.get("my_results")
if results is not None and not results.empty:
    st.divider()
    st.subheader(f"Top 10 crops for {district}, {state}")
    metric_cols = st.columns(3)
    best = results.iloc[0]
    metric_cols[0].metric("Top crop", str(best["crop_species"]).replace("_", " ").title())
    metric_cols[1].metric("Estimated yield", f"{best['predicted_yield_t_ha']:.2f} t/ha")
    revenue = best.get("estimated_revenue_rm")
    metric_cols[2].metric("Estimated farm revenue", f"RM {revenue:,.0f}" if pd.notna(revenue) else "Price unavailable")

    display = results.rename(columns={
        "crop_species": "Crop",
        "scientific_name": "Scientific name",
        "overall_score": "EcoCrop score",
        "predicted_yield_t_ha": "Predicted yield (t/ha)",
        "farm_yield_tonnes": "Farm yield (tonnes)",
        "price": "Price (RM/kg)",
        "estimated_revenue_rm": "Estimated revenue (RM)",
    })
    columns = [
        column for column in [
            "Crop", "Scientific name", "EcoCrop score", "Predicted yield (t/ha)",
            "Farm yield (tonnes)", "Price (RM/kg)", "Estimated revenue (RM)",
        ] if column in display.columns
    ]
    st.dataframe(
        display[columns], use_container_width=True, hide_index=True,
        column_config={
            "EcoCrop score": st.column_config.NumberColumn(format="%.1f"),
            "Predicted yield (t/ha)": st.column_config.NumberColumn(format="%.2f"),
            "Farm yield (tonnes)": st.column_config.NumberColumn(format="%.2f"),
            "Price (RM/kg)": st.column_config.NumberColumn(format="RM %.2f"),
            "Estimated revenue (RM)": st.column_config.NumberColumn(format="RM %.0f"),
        },
    )
    st.caption("Revenue is an estimate based on the available crop price data and predicted yield.")
elif results is None:
    st.info("Enter your farm details above to get started.")
