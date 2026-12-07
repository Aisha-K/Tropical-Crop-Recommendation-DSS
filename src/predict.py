from ecocrop_rules import rank_crops
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import requests
from catboost import CatBoostRegressor

ADV_MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "model" / "LightGBM_final_adv.pkl"
GEO_MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "model" / "CatBoost_final_MY.pkl"
SUITABILITY_DF_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "ecocrop_matched_cleaned.csv"
PRICE_DF_PATH =Path(__file__).resolve().parents[1] / "data" / "processed" / "price_cleaned.csv"
#WEATHER_2027_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "weather_df_api_2027_cleaned.csv"
DISTRICT_LAT_LONG_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "district_lat_long_cleaned.csv"

@st.cache_resource
def load_MY_yield_model():
    return joblib.load(GEO_MODEL_PATH)


@st.cache_resource
def load_eco_suitability_data():
    return pd.read_csv(SUITABILITY_DF_PATH)

@st.cache_resource
def load_price_data():
    return pd.read_csv(PRICE_DF_PATH)

# @st.cache_resource
# def load_2027_weather_data():
#     return pd.read_csv(WEATHER_2027_PATH)

@st.cache_resource
def load_district_lat_long():
    return pd.read_csv(DISTRICT_LAT_LONG_PATH)

@st.cache_resource
def load_advanced_yield_model():
    return joblib.load(ADV_MODEL_PATH)

    
#annual rainfall and temp can be predicted, or averages used
def make_climate_api_call_MY(district) -> dict:
    distr_df = load_district_lat_long()
    lat = distr_df[distr_df["district"] == district]["latitude"].values[0]
    long = distr_df[distr_df["district"] == district]["longitude"].values[0]
    return make_climate_api_call(lat, long)
    

    
def make_climate_api_call(lat, long):
    """Fetch and summarize one year of daily climate-model data for a location."""
    url = "https://climate-api.open-meteo.com/v1/climate"
    start_date = pd.Timestamp.now(
        tz="Asia/Kuala_Lumpur"
    ).normalize().tz_localize(None)
    end_date = start_date + pd.DateOffset(years=1)
    params = {
        "latitude": lat,
        "longitude": long,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "models": [
            "MPI_ESM1_2_XR"
        ],
        "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
    }
    error_message = (
        "the app failed to fetch data from https://open-meteo.com/en/docs/climate-api?, "
        "please enter forecast data for the region manually"
    )
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        model_responses = payload if isinstance(payload, list) else [payload]
        model_summaries = []
        for model_data in model_responses:
            daily = model_data.get("daily", {})
            required = ("temperature_2m_max", "temperature_2m_min", "precipitation_sum")
            if not all(daily.get(name) for name in required):
                continue
            model_summaries.append({
                "avg_temp_max": float(np.nanmean(daily["temperature_2m_max"])),
                "avg_temp_min": float(np.nanmean(daily["temperature_2m_min"])),
                "rain_mean": float(np.nansum(daily["precipitation_sum"])),
            })
        if not model_summaries:
            raise ValueError("The API response did not contain the requested daily values.")
        return pd.DataFrame(model_summaries).mean().to_dict()
    except Exception as exc:
        raise RuntimeError("".join(error_message)) from exc


#soil ph, fertility, and salinity should be given by farmer
def get_ranked_suitability_MY(district: str, features_soil: dict | None = None, features_weather: dict | None = None):
    """
    Requires the following inputs:
    weather/optional: mean_min_temp_c, mean_max_temp_c, annual_rainfall_mm
    Soil: soil_ph, fertility, salinity"
    """       

    if features_weather is None:
        district_weather = make_climate_api_call_MY(district)
        features_weather = {
            "mean_min_temp_c": district_weather.get("avg_temp_min"),
            "mean_max_temp_c": district_weather.get("avg_temp_max"),
            "annual_rainfall_mm": district_weather.get("rain_mean"),
        }

    rank_results = rank_crops(
        load_eco_suitability_data(),
        (features_soil or {}) | (features_weather or {}),
    )
    rank_results["crop_species"] = rank_results["crop_name"]
    return rank_results


def predict_yield_MY(crops: pd.DataFrame, state: str, district: str, weather_features:dict) -> pd.DataFrame:
    #A function to predict crop yield based on the provided data.
    # uses the catboost model
    """  
    Requires the following inputs:
    weather/optional: avg_temp_max, avg_temp_min, rain_mean
    """

    model = load_MY_yield_model()
    eco_data = load_eco_suitability_data().drop_duplicates("crop_species").set_index("crop_species")
    model_features = pd.DataFrame({
        "crop_species": crops["crop_species"].astype(str),
        "crop_type": crops["crop_species"].map(eco_data["CAT"]).fillna("unknown"),
        "district": district,
        "state": state,
    })
    predictions = np.maximum(model.predict(model_features), 0)

    results = crops.copy()
    results["predicted_yield"] = predictions
    return results


def predict_yield_adv(crops, weather_features, soil_features):
    """
    Uses the advanced model requiring full soil and weather data
    Does not need geography data
    Weather data: avg_temp_max, avg_temp_min, rain_mean
    Soil data: pH, soc, cec, nitrogen, clay
    """
    eco_columns = ["crop_species", "ScientificName", "TOPMN", "TOPMX", "PHOPMN", "PHOPMX", "CAT"]
    eco_data = load_eco_suitability_data().drop_duplicates("crop_species")
    candidates = crops[["crop_species"]].drop_duplicates()
    crop_data = candidates.merge(eco_data[eco_columns], on="crop_species", how="left")
    crop_categories = eco_data.set_index("crop_species")["CAT"]
    crop_data["crop_type"] = crop_data["crop_species"].map(crop_categories).fillna("unknown")

    crop_data["avg_temp_max"] = weather_features["avg_temp_max"]
    crop_data["avg_temp_min"] = weather_features["avg_temp_min"]
    crop_data["rain_mean"] = weather_features["rain_mean"]
    crop_data["pH"] = soil_features["pH"] * 10
    for feature in ("soc", "cec", "nitrogen", "clay"):
        crop_data[feature] = soil_features[feature]
    crop_data["temperature_range"] = crop_data["avg_temp_max"] - crop_data["avg_temp_min"]
    crop_data["diff_from_maxtmp"] = crop_data["TOPMX"] - crop_data["avg_temp_max"]
    crop_data["diff_from_mintmp"] = crop_data["avg_temp_min"] - crop_data["TOPMN"]
    optimal_ph = (crop_data["PHOPMN"] + crop_data["PHOPMX"]) / 2
    crop_data["ph_diff"] = (soil_features["pH"] * 10 - optimal_ph).abs()
    crop_data["state"] = "unknown"

    features = [
        "crop_species", "state", "crop_type", "temperature_range", "avg_temp_max",
        "avg_temp_min", "diff_from_maxtmp", "diff_from_mintmp", "ph_diff", "pH",
        "soc", "cec", "nitrogen", "clay", "rain_mean",
    ]
    crop_data["predicted_yield"] = np.maximum(load_advanced_yield_model().predict(crop_data[features]), 0)
    # Keep the EcoCrop-selected candidate set intact; revenue ranking happens later.
    return crop_data.reset_index(drop=True)


def get_yield_prices_ranked(yield_df: pd.DataFrame, hectares: int):
    price_df = load_price_data()
    if "commodity_english" in price_df.columns:
        price_df = price_df.rename(columns={"commodity_english": "crop_species"})
    if "price_myr_per_kg" not in price_df.columns and "price" in price_df.columns:
        price_df = price_df.rename(columns={"price": "price_myr_per_kg"})

    yield_df = yield_df.rename(columns={"predicted_yield": "yield"})
    yield_df["predicted_yield_t_ha"] = yield_df["yield"]
    yield_df["total_yield_tonnes"] = yield_df["yield"] * hectares
    yield_df["farm_yield_tonnes"] = yield_df["total_yield_tonnes"]
    yield_df = yield_df.merge(price_df, on="crop_species", how="left")
    yield_df["price_myr_per_kg"] = pd.to_numeric(
        yield_df["price_myr_per_kg"], errors="coerce"
    )
    # Keep the display alias used by existing Streamlit result tables.
    yield_df["price"] = yield_df["price_myr_per_kg"]
    yield_df["price_per_hectare"] = (
        yield_df["price_myr_per_kg"] * 1000 * yield_df["yield"]
    )
    yield_df["estimated_revenue_rm"] = (
        yield_df["price_myr_per_kg"] * 1000 * yield_df["total_yield_tonnes"]
    )

    def min_max_normalize(values: pd.Series) -> pd.Series:
        values = pd.to_numeric(values, errors="coerce")
        minimum = values.min()
        maximum = values.max()
        if pd.isna(minimum) or pd.isna(maximum):
            return pd.Series(0.0, index=values.index)
        if maximum == minimum:
            return pd.Series(0.5, index=values.index)
        return (values - minimum) / (maximum - minimum)

    yield_df["ecocrop_score_normalized"] = min_max_normalize(
        yield_df["overall_score"]
    ).fillna(0.0)
    yield_df["revenue_normalized"] = min_max_normalize(
        yield_df["estimated_revenue_rm"]
    ).fillna(0.0)
    yield_df["composite_score"] = (
        0.5 * yield_df["ecocrop_score_normalized"]
        + 0.5 * yield_df["revenue_normalized"]
    )
    return yield_df.sort_values(
        "composite_score", ascending=False, na_position="last"
    ).head(10).reset_index(drop=True)


def combined_dss_MY(state, district, hectares, features_soil=None, features_weather=None):
    # A combined decision support system that
    # integrates both the crop suitability ranking and the yield 
    # prediction model.

    if features_weather is None:
        weather = make_climate_api_call_MY(district)
        features_weather = {
            "avg_temp_max": weather.get("avg_temp_max"),
            "avg_temp_min": weather.get("avg_temp_min"),
            "rain_mean": weather.get("rain_mean"),
            "mean_min_temp_c": weather.get("avg_temp_min"),
            "mean_max_temp_c": weather.get("avg_temp_max"),
            "annual_rainfall_mm": weather.get("rain_mean"),
        }
    ranked_crops = get_ranked_suitability_MY(
        district, features_soil, features_weather
    )
    yields = predict_yield_MY(ranked_crops, state, district, features_weather)
    return get_yield_prices_ranked(yields, hectares)


def combined_dss_adv(
    latitude,
    longitude,
    hectares,
    soil_features,
    weather_features=None,
):
    """Rank suitable crops, then order the best ten by predicted farm revenue."""
    if weather_features is None:
        # The advanced model uses fixed baseline climate inputs; the app does
        # not forecast weather or make an external climate API request.
        weather_features = {
            "avg_temp_max": 31.0,
            "avg_temp_min": 23.0,
            "rain_mean": 2400.0,
        }

    suitability_inputs = {
        "mean_max_temp_c": weather_features["avg_temp_max"],
        "mean_min_temp_c": weather_features["avg_temp_min"],
        "annual_rainfall_mm": weather_features["rain_mean"],
        "soil_ph": soil_features["pH"],
        "fertility": soil_features["fertility"],
        "salinity": soil_features["salinity"],
    }
    top_suitable = rank_crops(load_eco_suitability_data(), suitability_inputs)
    top_suitable["crop_species"] = top_suitable["crop_name"]

    yield_predictions = predict_yield_adv(top_suitable, weather_features, soil_features)
    yield_predictions = yield_predictions.merge(
        top_suitable[["crop_species", "overall_score"]],
        on="crop_species",
        how="left",
    )
    return get_yield_prices_ranked(yield_predictions, hectares)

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
    district = "Kluang"

    #test malaysia specific model first
    results = combined_dss_MY("Johor", district, hectares, soil_inputs, weather_inputs)
    print(results)

    #test advanced general model
    #TODO

if __name__ == "__main__":
    main()
