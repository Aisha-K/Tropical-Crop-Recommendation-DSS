from ecocrop_rules import rank_crops
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

GEO_MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "model" / "castboost_final_geo_only.pkl"
SUITABILITY_DF_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "ecocrop_matched_cleaned.csv"
PRICE_DF_PATH =Path(__file__).resolve().parents[1] / "data" / "processed" / "price_cleaned.csv"
WEATHER_2027_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "weather_df_api_2027.csv"

@st.cache_resource
def load_yield_model():
    return joblib.load(GEO_MODEL_PATH)


@st.cache_resource
def load_eco_suitability_data():
    return pd.read_csv(SUITABILITY_DF_PATH)

@st.cache_resource
def load_price_data():
    return pd.read_csv(PRICE_DF_PATH)

@st.cache_resource
def load_2027_weather_data():
    return pd.read_csv(WEATHER_2027_PATH)

#annual rainfall and temp can be predicted, or averages used
def get_weather_data(district) -> dict:
    df = load_2027_weather_data()
    return df[df.iloc[df['district']==district]]

#soil ph, fertility, and salinity should be given by farmer
def get_ranked_suitability(features_soil: dict, features_weather: dict):
    """
    Requires the following inputs:
    weather/optional: mean_min_temp_c, mean_max_temp_c, annual_rainfall_mm
    Soil: soil_ph, fertility, salinity"
    """       

    df = load_eco_suitability_data()
    if features_weather == None:
        features_weather  = get_weather_data()
    if features_soil == None:
        #TODO error
        print("soil features not provided")
    rank_results = rank_crops(df, features_soil| features_weather )
    return rank_results


def predict_yield_MY(crops: pd.DataFrame, weather_features:dict) -> pd.DataFrame:
    #A function to predict crop yield based on the provided data.
    # uses the ensemble model
    """  
    Requires the following inputs:
    weather/optional: avg_temp_max, avg_temp_min, rainfall_sum
    """

    #need ecocrop data from TOPMX and TOPMN
    eco_df = load_eco_suitability_data()
    eco_df = eco_df[['TOPMX', 'TOPMN', 'crop_species']]

    crops['avg_temp_min']= weather_features['avg_temp_min']
    crops['avg_temp_max']= weather_features['avg_temp_max']
    crops['ranfall_sum']= weather_features['rainfall_sum']

    if weather_features==None:
        weather_features  = get_weather_data()

    #calculate differences
    crops['diff_from_mintmp'] = crops['avg_temp_min'] - crops['TOPMN']
    crops['diff_from_maxtmp'] = crops['TOPMX'] - crops['avg_temp_max']
    crops['temperature_range'] = crops['avg_temp_max'] - crops['avg_temp_min']
    crops['pH_diff'] = abs(crops['pH'] - crops['ph_optimal'])

    model = load_yield_model()

    predictions = model.predict(crops).clip(min=0)

    results = crops[["crop_species"]].copy()
    results["predicted_yield"] = predictions
    return results


def get_yield_prices_ranked(yield_df: pd.DataFrame, hectares: int):
    price_df = load_price_data()
    # for each predicted yield (tonnes/hectare), multiply by hectares
    yield_df['total_yield_tonnes'] = yield_df['yield'] * hectares
    # then get price, change (RM/kg) to RM/hectare
    yield_df = yield_df.merge( 
        price_df,
        on = "crop_species",
        how="left",
        validate="one_to_one"
    )

    yield_df['price_per_hectare'] = (yield_df['price']*1000) * yield_df['yield']

    #rank by price
    yield_df.sort_values(
        "price_per_hectare",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

    return yield_df


def combined_dss_MY(features_soil:dict, features_weather:dict, hectares):
    #TODO: Implement a combined decision support system that 
    # integrates both the crop suitability ranking and the yield 
    # prediction model.

    ranked_crops = get_ranked_suitability(features_soil, features_weather)

    top_10_yield = predict_yield_geo(ranked_crops, )
    top_10_prices = get_yield_prices_ranked(top_10_yield, hectares)

    return top_10_prices


def main():
 #user inputs  to test
    weather_inputs = {
        "mean_min_temp_c": 15.0,
        "mean_max_temp_c": 30.0,
        "annual_rainfall_mm": 800.0,
    }   
    soil_inputs = {
        "soil_ph": 6.5,
        "fertility": "medium",
        "salinity": "low",
    }

    hectares = 5
    district = ""

    results = combined_dss_MY( weather_inputs, soil_inputs, hectares)
    print(results)

if __name__ == "__main__":
    main()