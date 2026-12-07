from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from predict import load_eco_suitability_data


st.set_page_config(page_title="EcoCrop catalogue | Cropwise", page_icon="🌾", layout="wide")
st.title("🌾 EcoCrop catalogue")
st.caption("Browse the crop requirements used by the suitability model.")

eco_df = load_eco_suitability_data()
columns = ["crop_species", "crop_type", "ScientificName", "TOPMN", "TOPMX", "PHOPMN", "PHOPMX", "SAL", "FER"]
display_df = eco_df[columns].copy()
display_df["crop_species"] = display_df["crop_species"].astype(str).str.replace(
    "_", " ", regex=False
)

search = st.text_input("Search crops", placeholder="Type a crop or scientific name")
if search:
    search_mask = (
        display_df["crop_species"].astype(str).str.contains(search, case=False, na=False)
        | display_df["ScientificName"].astype(str).str.contains(search, case=False, na=False)
    )
    display_df = display_df.loc[search_mask]

st.caption(f"{len(display_df):,} crops")
st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "TOPMN": st.column_config.NumberColumn("TOPMN · °C", format="%.1f"),
        "TOPMX": st.column_config.NumberColumn("TOPMX · °C", format="%.1f"),
        "PHOPMN": st.column_config.NumberColumn("PHOPMN", format="%.1f"),
        "PHOPMX": st.column_config.NumberColumn("PHOPMX", format="%.1f"),
    },
)

st.caption(
     "Composite score = 50% normalized EcoCrop suitability score + "
     "50% normalized estimated revenue. Revenue is calculated from 2026 wholesale price data and predicted yield, and may not reflect actual market conditions."
    "Yield data is a prediction based on the model's training data and may not reflect actual farm conditions."
)
