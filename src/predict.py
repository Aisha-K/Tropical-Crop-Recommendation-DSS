from ecocrop_rules import rank_crops
from feature import (add_past_yield_history, add_shrunk_cell_mean,
                     PAST_YIELD_FEATURES, SHRUNK_CELL_FEATURES)
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import requests
from catboost import CatBoostRegressor

ADV_MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "model" / "final_adv.pkl"
GEO_MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "model" / "final_MY.pkl"
SUITABILITY_DF_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "ecocrop_matched_cleaned.csv"
PRICE_DF_PATH =Path(__file__).resolve().parents[1] / "data" / "processed" / "price_cleaned.csv"
ANNUAL_PRICE_DF_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "commodity_prices_2026_annual_average_cleaned.csv"
# yield records; past-yield history features are built from these in get_history_features
YIELD_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "yield_with_climate_cleaned.csv"
# columns add_past_yield_history and add_shrunk_cell_mean need
HISTORY_SOURCE_COLUMNS = ["state", "district", "crop_species", "year", "yield"]
HISTORY_FEATURES = PAST_YIELD_FEATURES + SHRUNK_CELL_FEATURES
#WEATHER_2027_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "weather_df_api_2027_cleaned.csv"
# national P5 and P95 values made by build_reference_values.py
REFERENCE_VALUES_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "reference_values.csv"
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


@st.cache_resource
def load_annual_average_price_data() -> pd.DataFrame:
    """Load the FAMA annual average prices used by the price ranking page."""
    return pd.read_csv(ANNUAL_PRICE_DF_PATH)


@st.cache_resource
def load_national_mean_yields() -> pd.Series:
    """Calculate each crop's national yield as production / planted area."""
    yield_data = pd.read_csv(
        YIELD_DATA_PATH,
        usecols=["crop_species", "production", "planted_area"],
    )
    totals = yield_data.groupby("crop_species")[
        ["production", "planted_area"]
    ].sum(min_count=1)
    national_means = totals["production"].div(
        totals["planted_area"].where(totals["planted_area"].gt(0))
    )
    return national_means.replace([np.inf, -np.inf], np.nan)

@st.cache_resource
def load_reference_values() -> pd.DataFrame:
    """Load the national P5 and P95 values used to score yield and revenue."""
    return pd.read_csv(REFERENCE_VALUES_PATH)


@st.cache_resource
def load_yield_history_data() -> pd.DataFrame:
    """Load the yield records the history features are built from."""
    return pd.read_csv(YIELD_DATA_PATH, usecols=HISTORY_SOURCE_COLUMNS)


def get_history_features(crop_species: pd.Series, state: str, district: str) -> pd.DataFrame:
    """Build past-yield and shrunk-mean features for crops in one district.

    Predictions are for the year after the last year in the data. 2025 data
    is not available, so 2024 serves as "last year": past_year_yield is the
    2024 yield, 3_year_avg_yield covers 2022-2024, and the shrunk mean uses
    every year up to 2024. A crop never grown in the district gets no
    past-yield values (the model's imputer fills them) and its state's mean
    as the shrunk mean.
    """
    history = load_yield_history_data()
    prediction_year = int(history["year"].max()) + 1
    new_rows = pd.DataFrame({
        "state": state,
        "district": district,
        "crop_species": crop_species.astype(str).to_numpy(),
        "year": prediction_year,
        "yield": np.nan,
    })
    combined = pd.concat([history, new_rows], ignore_index=True)
    features = add_past_yield_history(combined, verbose=False)
    features = add_shrunk_cell_mean(features, verbose=False)
    return features.iloc[len(history):][HISTORY_FEATURES].reset_index(drop=True)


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
    

    
# The first request for a location can take well over 15 s, so results are kept for a day.
@st.cache_data(ttl="1d", show_spinner=False)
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
        response = requests.get(url, params=params, timeout=90)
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
        "crop_type": crops["crop_species"].map(eco_data["crop_type"]).fillna("unknown"),
        "district": district,
        "state": state,
    }).reset_index(drop=True)
    model_features = model_features.join(
        get_history_features(model_features["crop_species"], state, district)
    )
    predictions = np.maximum(model.predict(model_features), 0)

    results = crops.copy()
    results["predicted_yield"] = predictions
    return results


def predict_yield_adv(crops, weather_features, soil_features, latitude, longitude):
    """
    Uses the advanced model requiring full soil and weather data
    Weather data: avg_temp_max, avg_temp_min, rain_mean
    Soil data: pH, soc, cec, nitrogen, clay
    Location: latitude, longitude of the farm
    """
    eco_columns = ["crop_species", "ScientificName", "TOPMN", "TOPMX", "PHOPMN", "PHOPMX", "CAT"]
    eco_data = load_eco_suitability_data().drop_duplicates("crop_species")
    candidates = crops[["crop_species"]].drop_duplicates()
    crop_data = candidates.merge(eco_data[eco_columns], on="crop_species", how="left")
    crop_categories = eco_data.set_index("crop_species")["crop_type"]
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
    # same as training: abs(pH/10 - optimal), with training pH stored x10
    crop_data["ph_diff"] = (soil_features["pH"] - optimal_ph).abs()
    crop_data["state"] = "unknown"
    crop_data["latitude"] = latitude
    crop_data["longitude"] = longitude

    features = [
        "crop_species", "state", "crop_type", "temperature_range", "avg_temp_max",
        "avg_temp_min", "diff_from_maxtmp", "diff_from_mintmp", "ph_diff", "pH",
        "soc", "cec", "nitrogen", "clay", "rain_mean", "latitude", "longitude",
    ]
    crop_data["predicted_yield"] = np.maximum(load_advanced_yield_model().predict(crop_data[features]), 0)
    # Keep the EcoCrop-selected candidate set intact for combined scoring later.
    return crop_data.reset_index(drop=True)


def calculate_relative_yield_deviation(
    predicted_yield: pd.Series,
    national_mean_yield: pd.Series,
) -> pd.Series:
    """Return predicted yield's percentage deviation from the national mean."""
    national_mean = pd.to_numeric(national_mean_yield, errors="coerce")
    predicted = pd.to_numeric(predicted_yield, errors="coerce")
    return (predicted - national_mean).div(national_mean.where(national_mean.gt(0))) * 100


def score_relative_yield_deviation(deviation: float) -> float:
    """Map percentage yield deviation to the requested 0–100 score bands."""
    if pd.isna(deviation):
        return 50.0
    if deviation < -50:
        return 0
    elif deviation < -25:
        return 15
    elif deviation < 0:
        return 30
    elif deviation < 25:
        return 45
    elif deviation < 50:
        return 60
    elif deviation < 75:
        return 75
    elif deviation <= 100:
        return 90
    else:
        return 100


def score_against_reference(values: pd.Series, p5, p95) -> pd.Series:
    """Score values 0-100 on a fixed national range: p5 or less is 0, p95 or more is 100."""
    return ((values - p5) / (p95 - p5) * 100).clip(0, 100)


def rank_by_suitability_and_yield(
    yield_df: pd.DataFrame,
    hectares: float,
) -> pd.DataFrame:
    """Rank predicted crops by an equal blend of EcoCrop and yield score.

    The yield score places each crop's predicted yield within that crop's own
    national range, so scores are comparable across districts.
    ``hectares`` only sets the farm's total predicted yield, not the ranking.
    """
    ranked = yield_df.copy()
    ranked["predicted_yield_t_ha"] = pd.to_numeric(
        ranked["predicted_yield"], errors="coerce"
    )
    ranked["estimated_yield_tonnes"] = ranked["predicted_yield_t_ha"] * hectares
    national_means = load_national_mean_yields()
    ranked["national_mean_yield_t_ha"] = ranked["crop_species"].map(national_means)
    ranked["relative_yield_deviation_pct"] = calculate_relative_yield_deviation(
        ranked["predicted_yield_t_ha"], ranked["national_mean_yield_t_ha"]
    )
    reference = load_reference_values()
    yield_reference = reference[reference["metric"] == "yield"].set_index("crop_species")
    ranked["yield_score"] = score_against_reference(
        ranked["predicted_yield_t_ha"],
        ranked["crop_species"].map(yield_reference["p5"]),
        ranked["crop_species"].map(yield_reference["p95"]),
    ).fillna(50.0)

    ranked["composite_score"] = (
        pd.to_numeric(ranked["overall_score"], errors="coerce")
        .fillna(0.0)
        .clip(0, 100)
        * 0.5
        + ranked["yield_score"] * 0.5
    )
    ranked = ranked.sort_values(
        "composite_score", ascending=False, na_position="last"
    ).head(10).reset_index(drop=True)
    ranked["predicted_yield"] = pd.to_numeric(
        ranked["predicted_yield"], errors="coerce"
    ).round(1)
    ranked["predicted_yield_t_ha"] = ranked["predicted_yield_t_ha"].round(1)
    ranked["composite_score"] = ranked["composite_score"].round(1)
    return ranked


def rank_by_suitability_and_revenue(
    yield_df: pd.DataFrame,
    hectares: float,
) -> pd.DataFrame:
    """Add annual price, yield, and revenue fields, then rank EcoCrop + revenue.

    The revenue score uses revenue per hectare on one national range, so scores
    are comparable across districts and do not depend on ``hectares``.
    """
    annual_prices = load_annual_average_price_data()
    if "crop_species" not in annual_prices.columns:
        annual_prices = annual_prices.rename(columns={"commodity_english": "crop_species"})
    required_columns = {"crop_species", "annual_average_price"}
    missing = required_columns - set(annual_prices.columns)
    if missing:
        raise ValueError(f"Annual price data is missing columns: {sorted(missing)}")

    prices = annual_prices[[
        column for column in (
            "crop_species", "annual_average_price", "unit", "months_included", "source_names"
        ) if column in annual_prices.columns
    ]].drop_duplicates("crop_species").rename(
        columns={"annual_average_price": "price_myr_per_kg"}
    )
    ranked = yield_df.merge(prices, on="crop_species", how="inner")
    ranked["predicted_yield_t_ha"] = pd.to_numeric(
        ranked["predicted_yield"], errors="coerce"
    )
    ranked["estimated_yield_tonnes"] = ranked["predicted_yield_t_ha"] * hectares
    ranked["price_myr_per_kg"] = pd.to_numeric(
        ranked["price_myr_per_kg"], errors="coerce"
    )
    ranked = ranked.dropna(subset=["price_myr_per_kg"]).copy()
    ranked["estimated_revenue_rm"] = (
        ranked["price_myr_per_kg"] * ranked["estimated_yield_tonnes"] * 1000
    )

    ranked["eco_score"] = pd.to_numeric(
        ranked["overall_score"], errors="coerce"
    ).clip(0, 100)

    ranked["estimated_revenue_rm_per_ha"] = (
        ranked["price_myr_per_kg"] * ranked["predicted_yield_t_ha"] * 1000
    )
    reference = load_reference_values()
    revenue_reference = reference[reference["metric"] == "revenue"].iloc[0]
    ranked["revenue_score"] = score_against_reference(
        ranked["estimated_revenue_rm_per_ha"],
        revenue_reference["p5"],
        revenue_reference["p95"],
    )
    ranked["composite_score"] = (
        ranked["eco_score"] * 0.5
        + ranked["revenue_score"] * 0.5
    )
    ranked = ranked.sort_values(
        "composite_score", ascending=False, na_position="last"
    ).head(10).reset_index(drop=True)
    ranked["predicted_yield"] = pd.to_numeric(
        ranked["predicted_yield"], errors="coerce"
    ).round(1)
    ranked["predicted_yield_t_ha"] = ranked["predicted_yield_t_ha"].round(1)
    ranked["composite_score"] = ranked["composite_score"].round(1)
    return ranked


def min_max_normalize_100(values: pd.Series) -> pd.Series:
    """Normalize numeric values to 0–100, using 50 when all values are equal."""
    numeric = pd.to_numeric(values, errors="coerce")
    minimum, maximum = numeric.min(), numeric.max()
    if pd.isna(minimum) or pd.isna(maximum):
        return pd.Series(np.nan, index=values.index)
    if maximum == minimum:
        return pd.Series(50.0, index=values.index)
    return (numeric - minimum) / (maximum - minimum) * 100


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
    return rank_by_suitability_and_yield(yields, hectares)


def combined_price_dss_MY(
    state,
    district,
    hectares,
    features_soil=None,
    features_weather=None,
):
    """Rank all crops with annual FAMA prices by EcoCrop and estimated revenue."""
    suitability = get_ranked_suitability_MY(
        district,
        features_soil=features_soil,
        features_weather=features_weather,
    )
    yields = predict_yield_MY(suitability, state, district, features_weather or {})
    results = rank_by_suitability_and_revenue(yields, hectares)
    scientific_names = load_eco_suitability_data().drop_duplicates(
        "crop_species"
    ).set_index("crop_species")["ScientificName"]
    results["ScientificName"] = results["crop_species"].map(scientific_names)
    return results


def combined_dss_adv(
    latitude,
    longitude,
    hectares,
    soil_features,
    weather_features=None,
):
    """Rank suitable crops using EcoCrop suitability and relative yield."""
    if weather_features is None:
        #make API call to get weather data for the given latitude and longitude
        weather_features = make_climate_api_call(latitude, longitude)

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

    yield_predictions = predict_yield_adv(
        top_suitable, weather_features, soil_features, latitude, longitude
    )
    yield_predictions = yield_predictions.merge(
        top_suitable[["crop_species", "overall_score"]],
        on="crop_species",
        how="left",
    )
    return rank_by_suitability_and_yield(yield_predictions, hectares)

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
