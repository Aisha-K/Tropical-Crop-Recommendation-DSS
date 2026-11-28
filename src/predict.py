from ecocrop_rules import rank_crops
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "model" / "Ensemble_final.pkl"
SUITABILITY_DF_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "ecocrop_matched_cleaned.csv"
PRICE_DF_PATH =Path(__file__).resolve().parents[1] / "data" / "processed" / "price_cleaned.csv"

@st.cache_resource
def load_yield_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_eco_suitability_data():
    return pd.read_csv(SUITABILITY_DF_PATH)

@st.cache_resource
def load_price_data():
    return pd.read_csv(PRICE_DF_PATH)

#flow

#user inputs 
TEST_INPUTS = {
    "mean_min_temp_c": 15.0,
    "mean_max_temp_c": 30.0,
    "annual_rainfall_mm": 800.0,
    "soil_ph": 6.5,
    "fertility": "medium",
    "salinity": "low",
}

#annual rainfall and temp can be predicted, or averages used
def get_weather_data(location):
    #TODO: Implement a function to fetch weather data for the given location. This function should return the mean minimum temperature, mean maximum temperature, and annual rainfall for the location.
    return None

#soil ph, fertility, and salinity should be given by farmer
def get_ranked_suitability(features: dict):
    df = load_eco_suitability_data()
    #TODO if feature = None
    rank_results = rank_crops(df, features)
    return rank_results


def predict_yield(features: pd.DataFrame) -> pd.DataFrame:
    #A function to predict crop yield based on the provided data.
    # uses the ensemble model
    #TODO requires the following features

    model = load_yield_model()

    predictions = model.predict(features).clip(min=0)

    results = features[["crop_species"]].copy()
    results["predicted_yield"] = predictions
    return results


def get_yield_prices(yield_df: pd.DataFrame):

    return None


def combined_dss():
    #TODO: Implement a combined decision support system that 
    # integrates both the crop suitability ranking and the yield 
    # prediction model.

    ranked_crops = get_ranked_suitability(location, soil_ph, fertility, salinity)    


    return None


def main():
    #test
    pass