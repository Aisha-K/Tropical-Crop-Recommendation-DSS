
import numpy as np
import pandas as pd
from pathlib import Path

from data_processing import remove_rows

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

# Initial weights: these are configurable starting assumptions,
# not validated agronomic weights.
# Climate and soil each get half the weight: climate split equally between
# temperature and rainfall, soil split equally between pH, fertility and salinity.
DEFAULT_WEIGHTS = {
    "temperature": 0.25,
    "rainfall": 0.25,
    "ph": 0.5 / 3,
    "fertility": 0.5 / 3,
    "salinity": 0.5 / 3,
}


def number(value):
    """Convert a value to a number, or return NaN if unavailable."""
    return pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]


def is_missing(value):
    return value is None or pd.isna(value)


def lower_temperature_score(value, absolute_min, optimal_min):
    """
    Score the average minimum temperature.

    At/below absolute minimum: 0
    At/above optimal minimum: 100
    Between the two: linear score
    """
    value = number(value)
    absolute_min = number(absolute_min)
    optimal_min = number(optimal_min)

    if any(is_missing(x) for x in
           [value, absolute_min, optimal_min]):
        return None

    if absolute_min >= optimal_min:
        return None

    if value <= absolute_min:
        return 0.0
    if value >= optimal_min:
        return 100.0

    return 100 * (value - absolute_min) / (
        optimal_min - absolute_min
    )


def upper_temperature_score(value, optimal_max, absolute_max):
    """
    Score the average maximum temperature.

    At/below optimal maximum: 100
    At/above absolute maximum: 0
    Between the two: linear score
    """
    value = number(value)
    optimal_max = number(optimal_max)
    absolute_max = number(absolute_max)

    if any(is_missing(x) for x in
           [value, optimal_max, absolute_max]):
        return None

    if optimal_max >= absolute_max:
        return None

    if value <= optimal_max:
        return 100.0
    if value >= absolute_max:
        return 0.0

    return 100 * (absolute_max - value) / (
        absolute_max - optimal_max
    )


def range_score(value, minimum, maximum,
                optimal_min=None, optimal_max=None):
    """
    Score a value against tolerated and optimal ranges.

    Optimal range: 100
    Between optimal and tolerated limits: 0-100
    Outside tolerated limits: 0
    Missing optimal limits: 60 within tolerated range
    """
    value = number(value)
    minimum = number(minimum)
    maximum = number(maximum)

    if any(is_missing(x) for x in [value, minimum, maximum]):
        return None

    if minimum > maximum:
        return None

    if value < minimum or value > maximum:
        return 0.0

    optimal_min = number(optimal_min)
    optimal_max = number(optimal_max)

    if is_missing(optimal_min) or is_missing(optimal_max):
        return 60.0

    if optimal_min > optimal_max:
        return None

    if optimal_min < minimum or optimal_max > maximum:
        return None

    if optimal_min <= value <= optimal_max:
        return 100.0

    if value < optimal_min:
        if optimal_min == minimum:
            return 100.0
        return 100 * (value - minimum) / (optimal_min - minimum)

    if optimal_max == maximum:
        return 100.0

    return 100 * (maximum - value) / (maximum - optimal_max)


# Order of the fertility and salinity levels, used to find in-between levels.
LEVEL_ORDER = {"low": 0, "moderate": 1, "medium": 1, "high": 2}


def category_score(value, optimal, tolerated):
    """
    Exact optimal-category match: 100
    Exact tolerated-category match: 60
    Level between the optimal and tolerated categories: 60
    No match: 0

    Only use this after verifying the EcoCrop category definitions.
    """
    if is_missing(value):
        return None

    value = str(value).strip().casefold()

    if not is_missing(optimal):
        if value == str(optimal).strip().casefold():
            return 100.0

    if not is_missing(tolerated):
        if value == str(tolerated).strip().casefold():
            return 60.0

    if is_missing(optimal) and is_missing(tolerated):
        return None

    # e.g. moderate fertility for a crop listed as high optimal, low tolerated.
    levels = [
        LEVEL_ORDER.get(str(x).strip().casefold())
        for x in (value, optimal, tolerated)
    ]
    if None not in levels:
        level, optimal_level, tolerated_level = levels
        if (min(optimal_level, tolerated_level) < level
                < max(optimal_level, tolerated_level)):
            return 60.0

    return 0.0


def salinity_level(value):
    """
    Reduce a salinity label to "low", "medium" or "high".

    EcoCrop stores labels such as "medium (4-10 dS/m)", while the app
    offers "moderate" and "high", so only the level itself is compared.
    """
    if is_missing(value) or not str(value).strip():
        return None
    level = str(value).strip().casefold().split()[0]
    return "medium" if level == "moderate" else level


def score_crop(crop, inputs, weights=None):
    """
    Score one crop.

    Expected inputs:
      mean_min_temp_c
      mean_max_temp_c
      annual_rainfall_mm
      soil_ph
      fertility
      salinity

    Missing criteria are excluded and remaining weights are
    normalized. Numeric violations of known tolerance limits
    are flagged separately.
    """
    weights = DEFAULT_WEIGHTS.copy() if weights is None else weights.copy()

    scores = {}
    limiting_factors = []

    # 1. Temperature: score the two sides separately.
    min_temp = inputs.get("mean_min_temp_c")
    max_temp = inputs.get("mean_max_temp_c")

    min_temp_score = lower_temperature_score(
        min_temp, crop.get("TMIN"), crop.get("TOPMN")
    )
    max_temp_score = upper_temperature_score(
        max_temp, crop.get("TOPMX"), crop.get("TMAX")
    )

    temp_parts = [
        s for s in [min_temp_score, max_temp_score]
        if s is not None
    ]

    if temp_parts:
        scores["temperature"] = sum(temp_parts) / len(temp_parts)

    if min_temp_score == 0:
        limiting_factors.append("minimum temperature")
    if max_temp_score == 0:
        limiting_factors.append("maximum temperature")

    # 2. Rainfall
    rainfall = inputs.get("annual_rainfall_mm")
    rainfall_score = range_score(
        rainfall,
        crop.get("RMIN"),
        crop.get("RMAX"),
        crop.get("ROPMN"),
        crop.get("ROPMX"),
    )

    if rainfall_score is not None:
        scores["rainfall"] = rainfall_score

        if rainfall_score == 0:
            limiting_factors.append("rainfall")

    # 3. Soil pH
    ph = inputs.get("soil_ph")
    ph_score = range_score(
        ph,
        crop.get("PHMIN"),
        crop.get("PHMAX"),
        crop.get("PHOPMN"),
        crop.get("PHOPMX"),
    )

    if ph_score is not None:
        scores["ph"] = ph_score

        if ph_score == 0:
            limiting_factors.append("pH")

    # 4. Fertility category (verify EcoCrop codes first)
    fertility = inputs.get("fertility")
    fertility_score = category_score(
        fertility, crop.get("FER"), crop.get("FERR")
    )

    if fertility_score is not None:
        scores["fertility"] = fertility_score

    # 5. Salinity category (verify EcoCrop codes first)
    salinity = inputs.get("salinity")
    salinity_score = category_score(
        salinity_level(salinity),
        salinity_level(crop.get("SAL")),
        salinity_level(crop.get("SALR")),
    )

    if salinity_score is not None:
        scores["salinity"] = salinity_score

    # Overall weighted score, excluding unavailable criteria.
    assessed = [key for key in scores if key in weights]

    if not assessed:
        overall_score = np.nan
        status = "Not assessed"
    else:
        total_weight = sum(weights[key] for key in assessed)

        if total_weight <= 0:
            raise ValueError("Assessed criteria must have positive total weight.")

        overall_score = sum(
            scores[key] * weights[key] for key in assessed
        ) / total_weight

        overall_score = round(overall_score, 2)

        if limiting_factors:
            status = "Outside numeric tolerance"
        else:
            status = "Assessed"

    return {
        "overall_score": overall_score,
        "status": status,
        "criteria_assessed": len(assessed),
        "temperature_score": scores.get("temperature", np.nan),
        "min_temperature_score": (
            min_temp_score if min_temp_score is not None else np.nan
        ),
        "max_temperature_score": (
            max_temp_score if max_temp_score is not None else np.nan
        ),
        "rainfall_score": scores.get("rainfall", np.nan),
        "ph_score": scores.get("ph", np.nan),
        "fertility_score": scores.get("fertility", np.nan),
        "salinity_score": scores.get("salinity", np.nan),
        "limiting_factors": ", ".join(limiting_factors),
    }


def rank_crops(ecocrop_df, inputs, weights=None):
    """Score all crops and rank them from highest to lowest."""
    results = []

    for _, crop in ecocrop_df.iterrows():
        result = score_crop(crop, inputs, weights)
        result["crop_name"] = crop.get("crop_species", np.nan)
        result["scientific_name"] = crop.get("SCINAME", np.nan)
        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "overall_score",
        ascending=False,
        na_position="last",
    ).reset_index(drop=True)

    #print(results_df[['overall_score', 'crop_name']])

    results_df.insert(0, "rank", range(1, len(results_df) + 1))

    return results_df


def main() -> None:
    """Example usage of the crop ranking system."""
    # Load the EcoCrop dataset
    ecocrop_df = pd.read_csv(CLEANED_DATA_DIR / "ecocrop_matched_cleaned.csv")
    # load the appendments from data/raw
    missing_crops_df = pd.read_excel(RAW_DATA_DIR / "ecocrop_missing_requirements.xlsx")
    missing_crops_df = missing_crops_df.rename(columns={'crop_type':'crop_species'})
    ecocrop_df = remove_rows(ecocrop_df)

    # Update existing columns only where joined has missing values
    missing_crops_df = missing_crops_df.set_index("crop_species")
    ecocrop_df = ecocrop_df.set_index("crop_species")
    ecocrop_df.update(missing_crops_df)
    print(ecocrop_df.head())
    ecocrop_df = ecocrop_df.reset_index()

    # Example farmer inputs
    inputs = {
        "mean_min_temp_c": 15.0,
        "mean_max_temp_c": 30.0,
        "annual_rainfall_mm": 800.0,
        "soil_ph": 6.5,
        "fertility": "medium",
        "salinity": "low",
    }

    # Rank crops based on the inputs
    ranked_crops = rank_crops(ecocrop_df, inputs)
    print(ranked_crops.columns)

    # Display the top-ranked crops
    print(ranked_crops.head(10))

if __name__ == "__main__":
    main()