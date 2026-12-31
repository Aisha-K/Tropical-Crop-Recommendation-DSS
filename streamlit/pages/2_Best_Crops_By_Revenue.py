from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import combined_price_dss_MY


st.set_page_config(
    page_title="💰 Price ranking: select crops | Cropwise",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 3rem; }
    [data-testid="stMetric"] { background: #f5f7fa; border: 1px solid #e0e0e0;
      padding: 1rem; border-radius: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_locations() -> pd.DataFrame:
    locations_path = PROJECT_ROOT / "data" / "raw" / "unique_state_districts.csv"
    return pd.read_csv(locations_path).dropna().drop_duplicates().sort_values(
        ["state", "district"]
    ).reset_index(drop=True)


st.title("Price ranking: all crops")
st.caption(
    "A model for Malaysia crop recommendation incorporting revenue estimation using wholesale price averages in addition to soil/climate (ecological) constraints.  \n"
    "A total of  **18 crops** are considered in this ranking.  \n"           
    "Fertilization according to local practices is assumed.")


st.subheader("Your farm")
st.write("Choose your location and farm size to rank crops with available annual prices.")

locations = load_locations()
states = locations["state"].unique().tolist()
location_col, district_col, size_col = st.columns([1, 1, 1])
with location_col:
    state = st.selectbox("State", states, key="price_ranking_state")
with district_col:
    districts = locations.loc[locations["state"] == state, "district"].tolist()
    district = st.selectbox(
        "District", districts, key=f"price_ranking_district_{state}"
    )
with size_col:
    hectares = st.number_input(
        "Farm size (hectares)", min_value=0.1, max_value=10000.0,
        value=1.0, step=0.1, help="Enter the total area available for planting.",
    )

st.markdown("#### Soil conditions")
ph_col, salinity_col, fertility_col = st.columns(3)
with ph_col:
    soil_ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=5.8, step=0.1)
with salinity_col:
    salinity = st.selectbox(
        "Salinity",
        ["low (<4 dS/m)", "moderate", "high"],
        key="price_ranking_salinity",
        help="Choose the salinity level based on a soil test, if available.",
    )
with fertility_col:
    fertility = st.selectbox(
        "Fertility",
        ["high", "moderate", "low"],
        key="price_ranking_fertility",
    )

submitted = st.button(
    "Rank crops", type="primary", use_container_width=True
)

if submitted:
    with st.spinner("Fetching district climate and calculating suitability, yield, and estimated revenue…"):
        try:
            soil_features = {
                "soil_ph": soil_ph,
                "salinity": salinity,
                "fertility": fertility,
            }
            st.session_state["price_ranking_results"] = combined_price_dss_MY(
                state,
                district,
                hectares,
                features_soil=soil_features,
            )
            st.session_state["price_ranking_error"] = None
        except Exception as exc:
            st.session_state["price_ranking_error"] = str(exc)

if st.session_state.get("price_ranking_error"):
    st.error(f"Could not rank crops: {st.session_state['price_ranking_error']}")

results = st.session_state.get("price_ranking_results")
if results is not None and not results.empty:
    st.divider()
    st.subheader(f"Top crops for {district}, {state}, with revenue")
    metric_cols = st.columns(3)
    best = results.iloc[0]
    metric_cols[0].metric(
        "Top crop", str(best["crop_species"]).replace("_", " ").title()
    )
    metric_cols[1].metric(
        "Estimated yield", f"{best['predicted_yield_t_ha']:.2f} t/ha"
    )
    revenue = best.get("estimated_revenue_rm")
    metric_cols[2].metric(
        "Estimated farm revenue",
        f"RM {revenue:,.0f}" if pd.notna(revenue) else "Price unavailable",
    )

    display = results.rename(columns={
        "crop_species": "Crop",
        "ScientificName": "Scientific name",
        "overall_score": "Eco score",
        "revenue_score": "Revenue score",
        "predicted_yield_t_ha": "Predicted yield (t/ha)",
        "estimated_yield_tonnes": "Total predicted yield (tonnes)",
        "price_myr_per_kg": "FAMA price (RM/kg)",
        "estimated_revenue_rm": "Estimated revenue (RM)",
    }).copy()
    display["Crop"] = display["Crop"].astype(str).str.replace("_", " ", regex=False)
    display["Composite score"] = results["composite_score"]
    columns = [
        "Crop", "Scientific name", "Eco score", "Revenue score",
        "Composite score", "Predicted yield (t/ha)",
        "FAMA price (RM/kg)", "Estimated revenue (RM)",
        "Total predicted yield (tonnes)",
    ]
    st.dataframe(
        display[columns],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Eco score": st.column_config.NumberColumn(format="%.1f"),
            "Revenue score": st.column_config.NumberColumn(format="%.1f"),
            "Composite score": st.column_config.NumberColumn(format="%.1f"),
            "Predicted yield (t/ha)": st.column_config.NumberColumn(format="%.1f"),
            "Total predicted yield (tonnes)": st.column_config.NumberColumn(format="%.1f"),
            "FAMA price (RM/kg)": st.column_config.NumberColumn(format="RM %.1f"),
            "Estimated revenue (RM)": st.column_config.NumberColumn(format="RM %.0f"),
        },
    )
    st.caption(
        "Composite score = 50% normalized EcoCrop suitability + 50% normalized estimated revenue. "
        "Revenue uses the Malaysian model's predicted yield, farm size, and 2026 FAMA WHOLESALE annual average price."
        "Crops include: banana, calamondin_lime, cassava, cempedak, durian, ginger, guava, jackfruit, lime, mango, papaya, pineapple, pomelo, rambutan, starfruit, sweet_potato, tomato, watermelon"

    )
