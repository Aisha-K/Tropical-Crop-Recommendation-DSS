"""Generate saved diagnostic and methodology plots for the crop DSS.

Run from any directory with:

    python create_plots.py

Plots are written to ``outputs/plots`` under the project root. Yield model
diagnostics use out-of-time predictions from the four expanding validation
folds used by the training workflow.
"""

from __future__ import annotations

from pathlib import Path
import sys

import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import seaborn as sns
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Polygon as PolygonPatch
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from sklearn.base import clone


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "plots"
YIELD_DATA_PATH = PROCESSED_DIR / "yield_with_climate_cleaned.csv"
ECOCROP_DATA_PATH = PROCESSED_DIR / "ecocrop_matched_cleaned.csv"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ecocrop_rules import rank_crops
from feature import load_yield_data_features
from fetch_soil_data import DISTRICT_MAP_FILE, SOIL_DATA_FILES, load_districts
from predict import (ADV_MODEL_PATH, GEO_MODEL_PATH, load_annual_average_price_data,
                     predict_yield_MY)
from train import (predict_crop_mean_baseline, print_temporal_species_results,
                   add_fold_past_yield_features, FOLD_HISTORY_FEATURES,
                   PAST_YIELD_SOURCE_COLUMNS)

PLOT_COLOR = "#1976D2"      # main data colour
LIGHT_COLOR = "#BBDEFB"     # fills behind PLOT_COLOR
ACCENT_COLOR = "#C62828"    # reference lines, medians
NEUTRAL_COLOR = "#9E9E9E"   # baselines and secondary series
CATEGORY_COLORS = ["#1976D2", "#64B5F6", "#26A69A", "#FFB300", "#8D6E63", "#AB47BC", "#EF5350"]
# One shared look for every figure: light frame, no top/right spines,
# consistent font sizes and frameless legends.
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.edgecolor": "#555555",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlepad": 10,
    "axes.labelsize": 11,
    "axes.labelcolor": "#333333",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "xtick.color": "#444444",
    "ytick.color": "#444444",
    "grid.color": "#B0B0B0",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "figure.titlesize": 15,
    "figure.titleweight": "bold",
})
DISTRICT_LIMIT = 20
TEMPORAL_FOLDS = (
    (range(2017, 2021), 2021),
    (range(2017, 2022), 2022),
    (range(2017, 2023), 2023),
    (range(2017, 2024), 2024),
)
MODEL_FEATURES = ["crop_species", "crop_type", "district", "state"]

WEATHER_DATA_PATH = PROCESSED_DIR / "weather_df_api_2016_2024_cleaned.csv"
FEATURE_IMPORTANCE_PATH = PROJECT_ROOT / "data" / "model" / "temporal_feature_importance_4fold.csv"
AREA_DATA_PATH = RAW_DIR / "crops_district_area.csv"
PRODUCTION_DATA_PATH = RAW_DIR / "crops_district_production.csv"
SOIL_CSV_PATH = RAW_DIR / "soil_data.csv"
# SoilGrids stores integers; divide by these to get conventional units.
# The raw TIFFs and soil_data.csv (district means of the TIFFs) share the scale.
SOIL_FEATURES = {
    "pH": {"divisor": 10, "label": "Soil pH (H₂O)", "cmap": "RdYlBu"},
    "soc": {"divisor": 10, "label": "Soil organic carbon (g/kg)", "cmap": "YlGn"},
    "cec": {"divisor": 10, "label": "Cation exchange capacity (cmol(c)/kg)", "cmap": "PuBu"},
    "nitrogen": {"divisor": 100, "label": "Total nitrogen (g/kg)", "cmap": "BuGn"},
    "clay": {"divisor": 10, "label": "Clay content (%)", "cmap": "YlOrBr"},
}
SOIL_MAP_RESOLUTION = 0.025  # degrees (~2.8 km), finer than the 5 km rasters
CLIMATE_VARIABLES = {
    "avg_temp_max": "Mean daily max temperature (°C)",
    "avg_temp_min": "Mean daily min temperature (°C)",
    "rainfall_mean": "Mean daily rainfall (mm)",
    "et0_fao_evapotranspiration": "Mean daily ET₀ (mm)",
    "shortwave_radiation_sum": "Mean daily shortwave radiation (MJ/m²)",
    "rain_days": "Rain days per year",
    "heavy_rain_days": "Heavy rain days per year",
    "xtrm_rain_days": "Extreme rain days per year",
}


def load_analysis_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the cleaned yield records and crop requirements."""
    yield_data = pd.read_csv(YIELD_DATA_PATH)
    ecocrop_data = pd.read_csv(ECOCROP_DATA_PATH)
    required_yield = {
        "crop_species", "crop_type", "state", "district", "year", "yield",
        "production", "planted_area", "pH",
    }
    missing = required_yield - set(yield_data.columns)
    if missing:
        raise ValueError(f"Yield data is missing required columns: {sorted(missing)}")
    if "crop_species" not in ecocrop_data.columns:
        raise ValueError("EcoCrop data is missing the 'crop_species' column")
    return yield_data, ecocrop_data.drop_duplicates("crop_species").copy()


def district_environment(yield_data: pd.DataFrame) -> pd.DataFrame:
    """Create representative soil pH inputs for each district."""
    district_year = yield_data.groupby(
        ["state", "district", "year"], as_index=False
    )["pH"].mean()
    district_inputs = district_year.groupby(
        ["state", "district"], as_index=False
    )["pH"].mean()
    # The cleaned soil pH feature is stored on a tenfold scale for model use.
    district_inputs["soil_ph"] = district_inputs["pH"] / 10
    return district_inputs


def calculate_district_suitability(
    yield_data: pd.DataFrame,
    ecocrop_data: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Score each crop for each district using observed climate and soil pH."""
    environments = district_environment(yield_data)
    district_counts = yield_data.groupby(["state", "district"]).size().sort_values(
        ascending=False
    )
    districts = [
        f"{district}, {state}"
        for state, district in district_counts.head(DISTRICT_LIMIT).index
    ]
    rows: list[pd.DataFrame] = []

    for environment in environments.itertuples(index=False):
        inputs = {
            "soil_ph": environment.soil_ph,
            "fertility": "moderate",
            "salinity": "low (<4 dS/m)",
        }
        scores = rank_crops(ecocrop_data, inputs)
        scores["crop_species"] = scores["crop_name"]
        scores["state"] = environment.state
        scores["district"] = environment.district
        scores["district_label"] = f"{environment.district}, {environment.state}"
        rows.append(
            scores[["crop_species", "state", "district", "district_label", "overall_score"]]
        )

    if not rows:
        raise ValueError("No district-level suitability scores could be calculated")
    return pd.concat(rows, ignore_index=True), districts


def load_advanced_model_data() -> pd.DataFrame:
    """Load yield records with the engineered features used by the advanced model.

    Uses the same feature loader as ``train.py`` so columns such as
    ``ph_diff`` match those the advanced model was trained on.
    """
    features, target = load_yield_data_features(str(YIELD_DATA_PATH))
    return features.assign(**{"yield": target})


def temporal_out_of_fold_predictions(
    yield_data: pd.DataFrame,
    model_path: Path = GEO_MODEL_PATH,
    features: list[str] | None = None,
) -> pd.DataFrame:
    """Predict validation years using clones of a saved model trained earlier.

    ``model_path`` selects the saved model (Malaysian geographic model by
    default). ``features`` defaults to the columns the saved model was fitted
    on, falling back to ``MODEL_FEATURES``.

    Each validation row also receives an out-of-fold crop-mean baseline
    prediction (``baseline_pred``) computed from that fold's training years
    only, mirroring ``train.perform_4fold_temporal_eval``.

    If the model uses past-yield history features, they are built inside each
    fold from that fold's training years, as in ``train.py``.
    """
    fitted_model = joblib.load(model_path)
    if features is None:
        features = list(getattr(fitted_model, "feature_names_in_", MODEL_FEATURES))
    history_features = [column for column in features if column in FOLD_HISTORY_FEATURES]
    base_features = [column for column in features if column not in FOLD_HISTORY_FEATURES]
    if history_features:
        missing_sources = set(PAST_YIELD_SOURCE_COLUMNS) - set(yield_data.columns)
        if missing_sources:
            raise ValueError(
                f"Data for {Path(model_path).name} is missing columns needed for "
                f"history features: {sorted(missing_sources)}"
            )
    missing = set(base_features) - set(yield_data.columns)
    if missing:
        raise ValueError(
            f"Data for {Path(model_path).name} is missing features: {sorted(missing)}"
        )

    # Drop rows missing categorical features, year or yield; numeric gaps are
    # left for the model pipeline's imputer, as in training.
    categorical = [
        column for column in base_features
        if not pd.api.types.is_numeric_dtype(yield_data[column])
    ]
    data = yield_data.dropna(subset=categorical + ["year", "yield"]).copy()
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    data["yield"] = pd.to_numeric(data["yield"], errors="coerce")
    data = data.dropna(subset=["year", "yield"])

    fold_predictions: list[pd.DataFrame] = []
    for training_years, validation_year in TEMPORAL_FOLDS:
        train = data[data["year"].isin(training_years)]
        validation = data[data["year"] == validation_year]
        if train.empty or validation.empty:
            raise ValueError(
                f"Cannot make temporal predictions for validation year {validation_year}"
            )
        X_train, X_validation = train[base_features], validation[base_features]
        if history_features:
            X_train, X_validation = add_fold_past_yield_features(
                X_train, X_validation, train["yield"], data["year"], data
            )
        model = clone(fitted_model)
        model.fit(X_train[features], train["yield"])
        predicted = np.maximum(model.predict(X_validation[features]), 0)
        # Baseline uses crop-district, then crop-state, then crop means, using
        # only the location columns the model itself sees.
        baseline = predict_crop_mean_baseline(
            train[base_features], train["yield"], validation[base_features]
        )
        location = [c for c in ("state", "district") if c in validation.columns]
        fold = validation[["crop_species", *location, "year", "yield"]].copy()
        fold["predicted_yield"] = predicted
        fold["baseline_pred"] = baseline
        fold["validation_year"] = validation_year
        fold_predictions.append(fold)
        print(
            f"[{Path(model_path).stem}] Predicted {len(fold):,} rows for {validation_year} "
            f"after training on {min(training_years)}–{max(training_years)}"
        )
    return pd.concat(fold_predictions, ignore_index=True)


def save_figure(fig: plt.Figure, filename: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / filename
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def plot_yield_distributions(yield_data: pd.DataFrame) -> None:
    """Boxen-plot the five crops with smallest and largest observed yield ranges."""
    values = yield_data[["crop_species", "yield"]].copy()
    values["yield"] = pd.to_numeric(values["yield"], errors="coerce")
    values = values.dropna()
    ranges = values.groupby("crop_species")["yield"].agg(
        count="count", minimum="min", maximum="max"
    )
    ranges["range"] = ranges["maximum"] - ranges["minimum"]
    ranges = ranges[ranges["count"] >= 5]
    smallest = ranges.nsmallest(5, "range").index.tolist()
    largest = ranges.nlargest(5, "range").index.tolist()
    selected = list(dict.fromkeys(smallest + largest))
    plot_values = values[values["crop_species"].isin(selected)].assign(
        crop_label=lambda frame: frame["crop_species"].str.replace("_", " ")
    )
    labels = [crop.replace("_", " ") for crop in selected]

    fig, ax = plt.subplots(figsize=(13, 6))
    sns.boxenplot(data=plot_values, x="crop_label", y="yield", order=labels,
                  color=PLOT_COLOR, line_kws={"color": ACCENT_COLOR, "linewidth": 1.6},
                  flier_kws={"s": 4, "alpha": 0.35, "color": NEUTRAL_COLOR}, ax=ax)
    ax.set_title("Observed yield distributions for crops with the smallest and largest ranges")
    ax.set_xlabel("Crop species")
    ax.set_ylabel("Yield (tonnes per hectare)")
    ax.tick_params(axis="x", rotation=35)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "01_yield_distribution_by_crop.png")


def plot_suitability_by_district(
    suitability: pd.DataFrame,
    districts: list[str],
) -> None:
    """Compare the distribution of crop suitability scores across districts."""
    box_values = [
        suitability.loc[suitability["district_label"] == district, "overall_score"]
        .dropna().to_numpy()
        for district in districts
    ]
    labels = districts
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.boxplot(box_values, tick_labels=labels, patch_artist=True,
               boxprops={"facecolor": LIGHT_COLOR, "edgecolor": PLOT_COLOR},
               medianprops={"color": ACCENT_COLOR, "linewidth": 1.6},
               whiskerprops={"color": PLOT_COLOR},
               capprops={"color": PLOT_COLOR},
               flierprops={"marker": ".", "markersize": 2, "alpha": 0.3,
                           "markeredgecolor": NEUTRAL_COLOR})
    ax.set_title(
        "EcoCrop suitability scores by district\n"
        "(district pH; moderate fertility and low salinity held constant)"
    )
    ax.set_xlabel(f"District (top {len(districts)} by record coverage)")
    ax.set_ylabel("Suitability score (0–100)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=35)
    plt.setp(ax.get_xticklabels(), ha="right", rotation_mode="anchor")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "02_suitability_scores_by_district.png")


def plot_actual_vs_predicted(oof: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 7))
    actual = oof["yield"].to_numpy()
    predicted = oof["predicted_yield"].to_numpy()
    max_value = float(np.nanmax([actual.max(), predicted.max()]))
    ax.scatter(actual, predicted, s=13, alpha=0.3, color=PLOT_COLOR, edgecolors="none")
    ax.plot([0, max_value], [0, max_value], linestyle="--", color=ACCENT_COLOR,
            linewidth=1.6, label="Perfect prediction")
    ax.set_xlim(left=0)
    ax.set_xlim(right=80)
    ax.set_ylim(top=80)
    ax.set_ylim(bottom=0)
    ax.set_title("Actual versus predicted crop yield")
    ax.set_xlabel("Actual yield (tonnes per hectare)")
    ax.set_ylabel("Predicted yield (tonnes per hectare)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "03_actual_vs_predicted_yield.png")


def plot_ecocrop_vs_yield_score(
    suitability: pd.DataFrame,
    oof: pd.DataFrame,
    yield_data: pd.DataFrame,
) -> None:
    crop_suitability = suitability.groupby("crop_species")["overall_score"].mean()
    predicted_by_crop = oof.groupby("crop_species")["predicted_yield"].mean()
    national_totals = yield_data.groupby("crop_species")[
        ["production", "planted_area"]
    ].sum(min_count=1)
    national_mean = national_totals["production"].div(
        national_totals["planted_area"].where(national_totals["planted_area"].gt(0))
    )
    comparison = pd.concat(
        [crop_suitability.rename("ecocrop_score"), predicted_by_crop.rename("predicted_yield"),
         national_mean.rename("national_mean_yield")],
        axis=1,
    ).dropna()
    deviation = (
        (comparison["predicted_yield"] - comparison["national_mean_yield"])
        / comparison["national_mean_yield"].where(comparison["national_mean_yield"].gt(0))
        * 100
    )

    #get yield score using percentiles
    comparison["relative_yield_deviation_pct"] = deviation
    comparison["yield_score"] = (
        comparison["relative_yield_deviation_pct"]
        .rank(pct=True) * 100
    ).fillna(50.0)

    comparison = comparison.dropna(subset=["ecocrop_score", "yield_score"])

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(comparison["ecocrop_score"], comparison["yield_score"],
               s=32, alpha=0.75, color=PLOT_COLOR, edgecolors="white", linewidths=0.4)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_title(
        "EcoCrop suitability and relative yield scores by crop\n"
        "(each point represents one crop; labels omitted for readability)"
    )
    ax.set_xlabel("Mean EcoCrop suitability score (0–100)")
    ax.set_ylabel("Relative yield score (0–100)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "04_ecocrop_score_vs_yield_score.png")


def district_climate() -> pd.DataFrame:
    """Average each district's yearly temperature and rainfall over all years."""
    weather = pd.read_csv(WEATHER_DATA_PATH)
    months = [str(month) for month in range(1, 13)]
    weather["annual_rainfall_mm"] = weather[months].sum(axis=1, min_count=12)
    return weather.groupby("district", as_index=False).agg(
        mean_min_temp_c=("avg_temp_min", "mean"),
        mean_max_temp_c=("avg_temp_max", "mean"),
        annual_rainfall_mm=("annual_rainfall_mm", "mean"),
    )


def plot_district_ecocrop_vs_yield_score(
    yield_data: pd.DataFrame,
    ecocrop_data: pd.DataFrame,
    oof: pd.DataFrame,
    fertility: str = "moderate",
    salinity: str = "moderate",
) -> pd.DataFrame:
    """Plot suitability against relative yield, one point per crop and district.

    Suitability uses each district's average soil pH, temperature and annual
    rainfall, with fertility and salinity held constant. The yield score is the
    percentile rank of the predicted yield's deviation from the crop's national
    mean, which puts crops with very different yields on one scale.
    """
    environments = district_environment(yield_data).merge(
        district_climate(), on="district", how="left"
    )
    score_frames = []
    for environment in environments.itertuples(index=False):
        scores = rank_crops(ecocrop_data, {
            "soil_ph": environment.soil_ph,
            "mean_min_temp_c": environment.mean_min_temp_c,
            "mean_max_temp_c": environment.mean_max_temp_c,
            "annual_rainfall_mm": environment.annual_rainfall_mm,
            "fertility": fertility,
            "salinity": salinity,
        })
        score_frames.append(pd.DataFrame({
            "state": environment.state,
            "district": environment.district,
            "crop_species": scores["crop_name"],
            "ecocrop_score": scores["overall_score"],
        }))
    suitability = pd.concat(score_frames, ignore_index=True)

    comparison = oof.groupby(
        ["state", "district", "crop_species"], as_index=False
    )["predicted_yield"].mean().merge(
        suitability, on=["state", "district", "crop_species"], how="inner"
    )
    totals = yield_data.groupby("crop_species")[["production", "planted_area"]].sum(min_count=1)
    national_mean = totals["production"].div(
        totals["planted_area"].where(totals["planted_area"].gt(0))
    )
    reference = comparison["crop_species"].map(national_mean)
    comparison["relative_yield_deviation_pct"] = (
        (comparison["predicted_yield"] - reference) / reference.where(reference.gt(0)) * 100
    )
    comparison = comparison.dropna(
        subset=["ecocrop_score", "relative_yield_deviation_pct"]
    )
    comparison["yield_score"] = (
        comparison["relative_yield_deviation_pct"].rank(pct=True) * 100
    )
    correlation = comparison["ecocrop_score"].corr(
        comparison["yield_score"], method="spearman"
    )
    print(
        f"District suitability vs yield score: {len(comparison):,} crop-district points, "
        f"{comparison[['state', 'district']].drop_duplicates().shape[0]} districts, "
        f"Spearman correlation {correlation:.2f}"
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(comparison["ecocrop_score"], comparison["yield_score"],
               s=18, alpha=0.2, color=PLOT_COLOR, edgecolors="none")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_title(
        "EcoCrop suitability and relative yield scores by district\n"
        "(each point represents one crop in one district)"
    )
    ax.set_xlabel(
        "EcoCrop suitability score (0–100)\n"
        f"District average climate and pH; {fertility} fertility and {salinity} salinity"
    )
    ax.set_ylabel("Relative yield score (0–100)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "04b_ecocrop_score_vs_yield_score_by_district.png")
    return comparison


def plot_suitability_heatmap(
    suitability: pd.DataFrame,
    districts: list[str],
) -> None:
    matrix = suitability.loc[suitability["district_label"].isin(districts)].pivot_table(
        index="crop_species",
        columns="district_label",
        values="overall_score",
        aggfunc="mean",
    ).reindex(columns=districts).sort_index()
    fig_height = max(8, len(matrix) * 0.22)
    fig, ax = plt.subplots(figsize=(12, fig_height))
    image = ax.imshow(matrix.to_numpy(), aspect="auto", interpolation="nearest",
                      cmap="YlGnBu", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, rotation=40, ha="right")
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels([crop.replace("_", " ") for crop in matrix.index], fontsize=7)
    ax.set_title(
        "EcoCrop suitability by crop and district\n"
        "(district pH; moderate fertility and low salinity held constant)"
    )
    ax.set_xlabel(f"District (top {len(districts)} by record coverage)")
    ax.set_ylabel("Crop species")
    ax.spines[:].set_visible(True)
    fig.colorbar(image, ax=ax, label="Suitability score (0–100)", shrink=0.8)
    fig.tight_layout()
    save_figure(fig, "05_suitability_score_heatmap.png")


def plot_residuals(oof: pd.DataFrame) -> None:
    residuals = oof["yield"] - oof["predicted_yield"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(oof["predicted_yield"], residuals, s=13, alpha=0.3,
               color=PLOT_COLOR, edgecolors="none")
    ax.axhline(0, linestyle="--", color=ACCENT_COLOR, linewidth=1.5)
    ax.set_title("Residuals versus predicted yield")
    ax.set_xlabel("Predicted yield (tonnes per hectare)")
    ax.set_ylabel("Residual (actual − predicted yield)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "06_residuals_vs_predicted_yield.png")


def plot_top_species_r2_vs_baseline(oof_predictions: pd.DataFrame, model_name: str) -> None:
    """Compare per-species out-of-fold R² against the crop-mean baseline R²."""
    required = {"crop_species", "yield", "predicted_yield", "baseline_pred", "validation_year"}
    missing = required - set(oof_predictions.columns)
    if missing:
        raise ValueError(f"Out-of-fold predictions are missing columns: {sorted(missing)}")
    # Work on a copy so the shared out-of-fold frame is not mutated.
    species_input = oof_predictions.assign(
        actual=oof_predictions["yield"],
        y_pred=oof_predictions["predicted_yield"],
    )

    species_results = print_temporal_species_results(species_input, model_name, False)
    top_species = species_results.nlargest(10, "R2").copy()
    top_species["R2_difference"] = top_species["R2"] - top_species["Baseline_R2"]
    y = np.arange(len(top_species))
    height = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        y - height / 2,
        top_species["R2"],
        height,
        label=model_name,
        color=PLOT_COLOR
    )
    ax.barh(
        y + height / 2,
        top_species["Baseline_R2"],
        height,
        label="Crop-district mean baseline",
        color=NEUTRAL_COLOR
    )
    # label each species with the model's R² gain over the baseline
    x_max = float(np.nanmax(top_species[["R2", "Baseline_R2"]].to_numpy()))
    for position, (_, row) in zip(y, top_species.iterrows()):
        ax.text(
            max(row["R2"], row["Baseline_R2"], 0) + 0.02, position,
            f"{row['R2_difference']:+.2f}", va="center", fontsize=9,
            color=PLOT_COLOR if row["R2_difference"] >= 0 else ACCENT_COLOR,
        )
    ax.set_xlim(right=max(x_max, 0) + 0.15)
    ax.set_yticks(y)
    ax.set_yticklabels([
        f"{crop.replace('_', ' ')} (n={n})"
        for crop, n in zip(top_species["crop_species"], top_species["n_validation"])
    ])
    ax.set_xlabel("R² score")
    ax.set_title(f"Top 10 crop species by R² score — {model_name}")
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    save_figure(fig, f"07_top_species_r2_{model_name.replace(' ', '_')}.png")


def plot_species_largest_r2_difference(
    oof_predictions: pd.DataFrame, model_name: str, min_rows: int = 20
) -> None:
    """Plot the 10 species where model and crop-mean baseline R² differ most.

    Species are ranked by the absolute difference between the model's and the
    baseline's per-species out-of-fold R², so both species the model improves
    and species where the baseline does better can appear. Species with fewer
    than ``min_rows`` validation rows are left out, as R² on a handful of rows
    can swing to extreme values.
    """
    required = {"crop_species", "yield", "predicted_yield", "baseline_pred", "validation_year"}
    missing = required - set(oof_predictions.columns)
    if missing:
        raise ValueError(f"Out-of-fold predictions are missing columns: {sorted(missing)}")
    species_input = oof_predictions.assign(
        actual=oof_predictions["yield"],
        y_pred=oof_predictions["predicted_yield"],
    )

    species_results = print_temporal_species_results(species_input, model_name, False)
    species_results = species_results[species_results["n_validation"] >= min_rows].copy()
    species_results["R2_difference"] = species_results["R2"] - species_results["Baseline_R2"]
    top_species = (
        species_results.dropna(subset=["R2_difference"])
        .assign(abs_difference=lambda frame: frame["R2_difference"].abs())
        .nlargest(10, "abs_difference")
        .sort_values("R2_difference", ascending=False)
    )

    y = np.arange(len(top_species))
    height = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(y - height / 2, top_species["R2"], height, label=model_name, color=PLOT_COLOR)
    ax.barh(
        y + height / 2, top_species["Baseline_R2"], height,
        label="Crop-district mean baseline", color=NEUTRAL_COLOR,
    )
    x_max = float(np.nanmax(top_species[["R2", "Baseline_R2"]].to_numpy()))
    for position, (_, row) in zip(y, top_species.iterrows()):
        ax.text(
            max(row["R2"], row["Baseline_R2"], 0) + 0.02, position,
            f"{row['R2_difference']:+.2f}", va="center", fontsize=9,
            color=PLOT_COLOR if row["R2_difference"] >= 0 else ACCENT_COLOR,
        )
    ax.set_xlim(right=max(x_max, 0) + 0.15)
    ax.set_yticks(y)
    ax.set_yticklabels([
        f"{crop.replace('_', ' ')} (n={n})"
        for crop, n in zip(top_species["crop_species"], top_species["n_validation"])
    ])
    ax.set_xlabel("R² score")
    ax.set_title(f"Top 10 crop species by R² difference from baseline — {model_name}")
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower left")
    ax.invert_yaxis()
    fig.tight_layout()
    save_figure(fig, f"07b_largest_r2_difference_{model_name.replace(' ', '_')}.png")


def plot_observations_per_year(yield_data: pd.DataFrame) -> None:
    """Bar chart of the number of yield records (district-crop rows) per year."""
    years = pd.to_numeric(yield_data["year"], errors="coerce").dropna().astype(int)
    counts = years.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(counts.index.astype(str), counts.to_numpy(), color=PLOT_COLOR, width=0.65)
    ax.bar_label(bars, labels=[f"{value:,}" for value in counts], padding=3, fontsize=9)
    ax.set_title("Yield observations per year")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of observations (district × crop)")
    ax.set_ylim(0, counts.max() * 1.12)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "11_yield_observations_per_year.png")


def plot_area_and_production_by_year(
    area_path: Path = AREA_DATA_PATH,
    production_path: Path = PRODUCTION_DATA_PATH,
) -> None:
    """Total planted area and production per year, stacked by crop type.

    Uses the raw district-level area and production files, summed over all
    districts and crops in each crop type.
    """
    panels = [
        (area_path, "planted_area", "Planted area (thousand ha)"),
        (production_path, "production", "Production (thousand tonnes)"),
    ]
    totals = {}
    for path, column, _ in panels:
        data = pd.read_csv(path)
        data["year"] = pd.to_datetime(data["date"], errors="coerce").dt.year
        data[column] = pd.to_numeric(data[column], errors="coerce")
        totals[column] = (
            data.dropna(subset=["year"])
            .groupby(["year", "crop_type"])[column].sum()
            .unstack("crop_type", fill_value=0) / 1000
        )

    crop_types = sorted(set().union(*(frame.columns for frame in totals.values())))
    palette = dict(zip(crop_types, CATEGORY_COLORS))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, (_, column, label) in zip(axes, panels):
        frame = totals[column].reindex(columns=crop_types, fill_value=0)
        bottom = np.zeros(len(frame))
        x = frame.index.astype(int).astype(str)
        for crop_type in crop_types:
            ax.bar(x, frame[crop_type], bottom=bottom, width=0.65,
                   color=palette[crop_type], edgecolor="white", linewidth=0.5,
                   label=crop_type.replace("_", " "))
            bottom += frame[crop_type].to_numpy()
        ax.set_title(label.split(" (")[0] + " by year")
        ax.set_xlabel("Year")
        ax.set_ylabel(label)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], title="Crop type", loc="center left",
               bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Malaysian crop planted area and production (all districts)")
    fig.tight_layout()
    save_figure(fig, "12_area_and_production_by_year.png")


def plot_yield_data_area_and_production_by_year(yield_data: pd.DataFrame) -> None:
    """Planted area and production per year from the yield dataset.

    Uses ``yield_with_climate_cleaned.csv`` (the rows the models train on),
    unlike ``plot_area_and_production_by_year`` which uses the raw files.
    Both are stacked by crop type.
    """
    data = yield_data[["year", "crop_type", "planted_area", "production"]].copy()
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    for column in ("planted_area", "production"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["year"])
    data["year"] = data["year"].astype(int)

    totals = {
        column: data.groupby(["year", "crop_type"])[column].sum()
        .unstack("crop_type", fill_value=0) / 1000
        for column in ("planted_area", "production")
    }

    crop_types = sorted(set().union(*(frame.columns for frame in totals.values())))
    palette = dict(zip(crop_types, CATEGORY_COLORS))
    panels = [
        ("planted_area", "Planted area (thousand ha)"),
        ("production", "Production (thousand tonnes)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, (column, label) in zip(axes, panels):
        frame = totals[column].reindex(columns=crop_types, fill_value=0)
        x = frame.index.astype(str)
        bottom = np.zeros(len(frame))
        for crop_type in crop_types:
            ax.bar(x, frame[crop_type], bottom=bottom, width=0.65,
                   color=palette[crop_type], edgecolor="white", linewidth=0.5,
                   label=crop_type.replace("_", " "))
            bottom += frame[crop_type].to_numpy()
        ax.set_title(label.split(" (")[0] + " by year")
        ax.set_xlabel("Year")
        ax.set_ylabel(label)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:,.0f}"))
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], title="Crop type", loc="center left",
               bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Planted area and production in the modelling dataset "
                 "(yield_with_climate_cleaned.csv)")
    fig.tight_layout()
    save_figure(fig, "13_yield_data_area_production_by_year.png")


def plot_national_yield_by_crop_type(yield_data: pd.DataFrame) -> None:
    """National yield per year for each crop type, from the yield dataset.

    National yield is total production / total planted area across all
    districts and crops of that type, the same ratio
    ``predict.load_national_mean_yields`` uses per crop. All crop types share
    one chart, one line each.
    """
    data = yield_data[["year", "crop_type", "planted_area", "production"]].copy()
    data["year"] = pd.to_numeric(data["year"], errors="coerce")
    for column in ("planted_area", "production"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=["year", "crop_type"])
    data["year"] = data["year"].astype(int)

    totals = data.groupby(["crop_type", "year"])[["production", "planted_area"]].sum(min_count=1)
    national_yield = totals["production"].div(
        totals["planted_area"].where(totals["planted_area"].gt(0))
    ).unstack("crop_type")

    # same colour per crop type as the stacked area/production plots
    palette = dict(zip(sorted(national_yield.columns), CATEGORY_COLORS))
    # legend order: highest latest yield first
    crop_types = national_yield.ffill().iloc[-1].sort_values(ascending=False).index

    fig, ax = plt.subplots(figsize=(11, 6))
    x = national_yield.index.astype(str)
    for crop_type in crop_types:
        values = national_yield[crop_type]
        ax.plot(x, values.to_numpy(), color=palette[crop_type], marker="o",
                markersize=5, linewidth=2, label=crop_type.replace("_", " "))
        last_year, last_value = values.dropna().index[-1], values.dropna().iloc[-1]
        ax.annotate(f"{last_value:.1f}", (str(last_year), last_value),
                    textcoords="offset points", xytext=(8, 0), va="center",
                    fontsize=9, color=palette[crop_type])
    ax.set_title("National yield by crop type (total production / total planted area)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Yield (t/ha)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Crop type", loc="center left", bbox_to_anchor=(1.04, 0.5))
    fig.tight_layout()
    save_figure(fig, "14_national_yield_by_crop_type.png")


def _geometry_polygons(geometry: dict) -> list[list]:
    """Return a GeoJSON Polygon/MultiPolygon as a list of polygons (lists of rings)."""
    if geometry["type"] == "Polygon":
        return [geometry["coordinates"]]
    if geometry["type"] == "MultiPolygon":
        return list(geometry["coordinates"])
    return []


def _district_bounds(districts: list[dict]) -> tuple[float, float, float, float]:
    """Longitude/latitude bounds (west, south, east, north) of all districts."""
    points = np.vstack([
        np.asarray(ring)[:, :2]
        for district in districts
        for polygon in _geometry_polygons(district["geometry"])
        for ring in polygon
    ])
    west, south = points.min(axis=0)
    east, north = points.max(axis=0)
    return float(west), float(south), float(east), float(north)


def _draw_district_borders(ax: plt.Axes, districts: list[dict]) -> None:
    """Draw unlabelled district boundary lines (outer rings and holes)."""
    rings = [
        np.asarray(ring)[:, :2]
        for district in districts
        for polygon in _geometry_polygons(district["geometry"])
        for ring in polygon
    ]
    ax.add_collection(LineCollection(rings, colors="#333333", linewidths=0.3))


def _format_map_axes(ax: plt.Axes, bounds: tuple[float, float, float, float]) -> None:
    west, south, east, north = bounds
    pad = 0.2
    ax.set_xlim(west - pad, east + pad)
    ax.set_ylim(south - pad, north + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_facecolor("#EAF2F8")
    ax.spines[:].set_visible(True)  # maps keep a full frame around the sea


def _robust_limits(values: np.ndarray) -> tuple[float, float]:
    """2nd–98th percentile colour limits so a few extreme pixels don't wash out the map."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(finite, [2, 98])
    return float(low), float(high if high > low else low + 1e-9)


def plot_soil_raster_heatmaps(
    raster_files: dict[str, Path] = SOIL_DATA_FILES,
    district_map: Path = DISTRICT_MAP_FILE,
) -> None:
    """Map each SoilGrids soil raster over Malaysia with district borders.

    The global Homolosine rasters are reprojected onto a longitude/latitude
    grid covering the district map, and pixels outside Malaysia's districts
    are masked. One figure is saved per soil feature.
    """
    districts = load_districts(district_map)
    bounds = _district_bounds(districts)
    west, south, east, north = bounds
    width = int(np.ceil((east - west) / SOIL_MAP_RESOLUTION))
    height = int(np.ceil((north - south) / SOIL_MAP_RESOLUTION))
    transform = from_origin(west, north, SOIL_MAP_RESOLUTION, SOIL_MAP_RESOLUTION)
    outside_malaysia = geometry_mask(
        [district["geometry"] for district in districts],
        out_shape=(height, width), transform=transform, invert=False,
    )
    extent = (west, west + width * SOIL_MAP_RESOLUTION,
              north - height * SOIL_MAP_RESOLUTION, north)

    for feature, settings in SOIL_FEATURES.items():
        path = raster_files.get(feature)
        if path is None or not Path(path).is_file():
            print(f"Skipping {feature} raster map; file not found: {path}")
            continue
        grid = np.full((height, width), np.nan, dtype="float32")
        with rasterio.open(path) as source:
            reproject(
                source=rasterio.band(source, 1),
                destination=grid,
                src_nodata=source.nodata,
                dst_transform=transform,
                dst_crs="EPSG:4326",
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        grid = grid / settings["divisor"]
        grid[outside_malaysia] = np.nan
        vmin, vmax = _robust_limits(grid)

        fig, ax = plt.subplots(figsize=(14, 6))
        image = ax.imshow(grid, extent=extent, origin="upper", cmap=settings["cmap"],
                          vmin=vmin, vmax=vmax, interpolation="nearest")
        _draw_district_borders(ax, districts)
        _format_map_axes(ax, bounds)
        ax.set_title(f"{settings['label']} at 5–15 cm (SoilGrids raster)")
        fig.colorbar(image, ax=ax, label=settings["label"], shrink=0.8)
        fig.tight_layout()
        save_figure(fig, f"08_soil_raster_{feature}.png")


def plot_soil_district_heatmaps(
    soil_csv: Path = SOIL_CSV_PATH,
    district_map: Path = DISTRICT_MAP_FILE,
) -> None:
    """Colour each district by its mean soil value from ``soil_data.csv``.

    Districts without a value are drawn grey. One figure is saved per soil
    feature.
    """
    soil = pd.read_csv(soil_csv).drop_duplicates("district").set_index("district")
    districts = load_districts(district_map)
    bounds = _district_bounds(districts)
    unmatched = sorted(set(d["district"] for d in districts) - set(soil.index))
    if unmatched:
        print(f"{len(unmatched)} map districts have no row in {soil_csv.name}; drawn grey")

    for feature, settings in SOIL_FEATURES.items():
        if feature not in soil.columns:
            print(f"Skipping {feature} district map; column not in {soil_csv.name}")
            continue
        values = pd.to_numeric(soil[feature], errors="coerce") / settings["divisor"]
        patches, patch_values = [], []
        for district in districts:
            value = values.get(district["district"], np.nan)
            for polygon in _geometry_polygons(district["geometry"]):
                patches.append(PolygonPatch(np.asarray(polygon[0])[:, :2], closed=True))
                patch_values.append(value)
        patch_values = np.asarray(patch_values, dtype=float)
        vmin, vmax = _robust_limits(patch_values)

        fig, ax = plt.subplots(figsize=(14, 6))
        collection = PatchCollection(patches, cmap=settings["cmap"], linewidths=0)
        collection.set_array(np.ma.masked_invalid(patch_values))
        collection.set_clim(vmin, vmax)
        collection.cmap.set_bad("#BDBDBD")
        ax.add_collection(collection)
        _draw_district_borders(ax, districts)
        _format_map_axes(ax, bounds)
        ax.set_title(f"{settings['label']} at 5-15 cm (district means)")
        fig.colorbar(collection, ax=ax, label=settings["label"], shrink=0.8)
        fig.tight_layout()
        save_figure(fig, f"09_soil_district_{feature}.png")


def plot_climate_beeswarm(
    weather_path: Path = WEATHER_DATA_PATH,
    variables: dict[str, str] | list[str] = CLIMATE_VARIABLES,
) -> None:
    """Beeswarm of district-year climate values, one panel per variable, one swarm per year.

    ``variables`` may be a list of column names or a mapping of column name to
    axis label.
    """
    if not isinstance(variables, dict):
        variables = {name: CLIMATE_VARIABLES.get(name, name) for name in variables}
    weather = pd.read_csv(weather_path)
    missing = set(variables) - set(weather.columns)
    if missing:
        raise ValueError(f"{weather_path.name} is missing columns: {sorted(missing)}")
    weather["year"] = pd.to_numeric(weather["year"], errors="coerce").astype("Int64")

    n_columns = 2
    n_rows = int(np.ceil(len(variables) / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(22, 4.5 * n_rows), squeeze=False)
    for ax, (column, label) in zip(axes.flat, variables.items()):
        data = weather[["year", column]].dropna()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*points cannot be placed.*")
            sns.swarmplot(data=data, x="year", y=column, size=1.4, color=PLOT_COLOR, ax=ax)
        ax.set_title(label)
        ax.set_xlabel("Year")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes.flat[len(variables):]:
        ax.set_visible(False)
    fig.suptitle("District climate by year (each point is one district)")
    with warnings.catch_warnings():
        # Swarms are laid out each time the figure is drawn. Where many
        # districts share a value (e.g. 0 extreme rain days) not every point
        # fits the swarm width; seaborn overlaps the extras at the swarm's
        # edge and warns.
        warnings.filterwarnings("ignore", message=".*points cannot be placed.*")
        fig.tight_layout()
        save_figure(fig, "10_climate_beeswarm.png")


def plot_district_revenue(
    yield_data: pd.DataFrame, state: str = "Johor", district: str = "Mersing"
) -> None:
    """Estimated revenue per hectare for every crop with a FAMA price, in one district.

    Revenue = FAMA 2026 annual average price (RM/kg) x predicted yield (t/ha) x 1000,
    as in predict.rank_by_suitability_and_revenue with a farm size of 1 ha.
    Bars are shaded by how much yield history the prediction can draw on.
    """
    prices = (
        load_annual_average_price_data()[["crop_species", "annual_average_price"]]
        .drop_duplicates("crop_species")
        .rename(columns={"annual_average_price": "price_myr_per_kg"})
    )
    predicted = predict_yield_MY(prices[["crop_species"]], state, district, {})
    revenue = prices.merge(predicted, on="crop_species")
    revenue["revenue_rm_per_ha"] = (
        revenue["price_myr_per_kg"] * revenue["predicted_yield"] * 1000
    )

    grown_here = set(yield_data.loc[yield_data["district"] == district, "crop_species"])
    revenue["history"] = np.where(
        revenue["crop_species"].isin(grown_here), "district", "elsewhere"
    )
    revenue = revenue.sort_values("revenue_rm_per_ha").reset_index(drop=True)
    labels = revenue["crop_species"].str.replace("_", " ").str.capitalize()
    positions = np.arange(len(revenue))

    styles = {
        "district": {"color": PLOT_COLOR,
                     "label": f"Grown in {district} (2017–2024)"},
        "elsewhere": {"color": NEUTRAL_COLOR,
                      "label": f"Not grown in {district}; predicted from state or national data"},
    }
    fig, ax = plt.subplots(figsize=(8.5, 7))
    for key, style in styles.items():
        rows = revenue["history"].eq(key)
        if not rows.any():
            continue
        ax.barh(
            positions[rows], revenue.loc[rows, "revenue_rm_per_ha"], height=0.7,
            color=style["color"], label=style["label"],
        )
    ax.set_yticks(positions, labels)
    ax.set_title(f"Estimated annual revenue per hectare: {district}, {state}")
    ax.set_xlabel("Estimated revenue (RM per hectare)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    fig.text(0.01, 0.005, "Revenue = FAMA 2026 annual average price × predicted yield. "
             "Production costs are not included.", fontsize=8.5, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save_figure(fig, "16_district_revenue.png")
    print(revenue[["crop_species", "price_myr_per_kg", "predicted_yield",
                   "revenue_rm_per_ha", "history"]].sort_values(
                       "revenue_rm_per_ha", ascending=False).to_string(index=False))


def plot_feature_importance_both_models(
    model: str = "Extra Trees Regressor",
    path: Path = FEATURE_IMPORTANCE_PATH,
) -> None:
    """Plot one model's mean feature importance for the Malaysian and tropical models.

    Importances are the means over the four temporal folds written by train.py.
    The tropical model is stored as "Advanced model" in the CSV.
    """
    importance = pd.read_csv(path)
    importance = importance[importance["Model"] == model]
    panels = {"Malaysian model": "Malaysian model", "Advanced model": "Tropical model"}
    missing = set(panels) - set(importance["Evaluation set"])
    if missing:
        raise ValueError(f"No {model} importances for: {sorted(missing)}")

    sizes = [importance["Evaluation set"].eq(name).sum() for name in panels]
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 0.45 * max(sizes) + 1.8),
        gridspec_kw={"width_ratios": [1, 1]}, sharex=True,
    )
    x_max = importance["importance"].max() * 1.15
    for ax, (name, title) in zip(axes, panels.items()):
        panel = importance[importance["Evaluation set"] == name].sort_values("importance")
        labels = panel["feature"].str.replace("_", " ", regex=False).replace({"ph diff": "pH diff"})
        bars = ax.barh(labels, panel["importance"], color=PLOT_COLOR, height=0.65)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9.5, color="#333333")
        ax.set_title(title)
        ax.set_xlabel("Mean feature importance")
        ax.set_xlim(0, x_max)
        ax.grid(axis="x", alpha=0.25)
    axes[0].set_ylabel("Feature")
    fig.suptitle(f"{model} feature importance (mean over four temporal folds)")
    fig.tight_layout()
    save_figure(fig, "17b_feature_importance_extra_trees.png")

def plot_feature_importance(
    model: str = "Extra Trees Regressor",
    path: Path = FEATURE_IMPORTANCE_PATH,
) -> None:
    """Plot one model's mean feature importance for the Malaysian model.

    Importances are the means over the four temporal folds written by train.py.
    """
    importance = pd.read_csv(path)
    importance = importance[
        (importance["Model"] == model)
        & (importance["Evaluation set"] == "Malaysian model")
    ].sort_values("importance")
    if importance.empty:
        raise ValueError(f"No {model} importances for: Malaysian model")

    labels = importance["feature"].str.replace("_", " ", regex=False).replace({"ph diff": "pH diff"})
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(importance) + 1.8))
    bars = ax.barh(labels, importance["importance"], color=PLOT_COLOR, height=0.65)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9.5, color="#333333")
    ax.set_title(f"Malaysian model: {model} feature importance\n(mean over four temporal folds)")
    ax.set_xlabel("Mean feature importance")
    ax.set_ylabel("Feature")
    ax.set_xlim(0, importance["importance"].max() * 1.15)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "17_feature_importance_extra_trees.png")

def save_per_crop_metrics(
    predictions: dict[str, pd.DataFrame],
    filename: str = "per_crop_metrics_extra_trees.xlsx",
) -> dict[str, pd.DataFrame]:
    """Save R2, MAE, RMSE and NRMSE per crop to Excel, one sheet per model.

    ``predictions`` maps a sheet name to the output of
    ``temporal_out_of_fold_predictions``. Each crop's metrics pool its rows from
    the four validation years, using the same calculation as train.py. NRMSE is
    RMSE divided by the crop's mean actual yield.
    """
    tables = {}
    for name, oof in predictions.items():
        metrics = print_temporal_species_results(
            oof.rename(columns={"yield": "actual", "predicted_yield": "y_pred"}),
            name, verbose=False,
        )
        table = metrics[
            ["crop_species", "n_validation", "R2", "MAE", "NRMSE", "RMSE"]
        ].sort_values("R2", ascending=False, na_position="last")
        table["crop_species"] = table["crop_species"].str.replace("_", " ", regex=False)
        tables[name] = table.rename(columns={
            "crop_species": "Crop", "n_validation": "Validation records",
            "MAE": "MAE (t/ha)", "RMSE": "RMSE (t/ha)",
        }).reset_index(drop=True)
        print(f"\nPer-crop metrics: {name}")
        print(tables[name].to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    output_path = OUTPUT_DIR.parent / filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        for name, table in tables.items():
            table.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            sheet.auto_filter.ref = sheet.dimensions
            for column, width in zip("ABCDEF", (24, 20, 10, 13, 10, 13)):
                sheet.column_dimensions[column].width = width
            for row in sheet.iter_rows(min_row=2, min_col=3):
                for cell in row:
                    cell.number_format = "0.000"
    print(f"Saved {output_path}")
    return tables


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    yield_data, ecocrop_data = load_analysis_data()
    print(f"Loaded {len(yield_data):,} yield records and {len(ecocrop_data):,} crop profiles")

    suitability, districts = calculate_district_suitability(yield_data, ecocrop_data)
    oof_predictions = temporal_out_of_fold_predictions(yield_data)

    plot_yield_distributions(yield_data)
    plot_suitability_by_district(suitability, districts)
    plot_actual_vs_predicted(oof_predictions)
    plot_ecocrop_vs_yield_score(suitability, oof_predictions, yield_data)
    plot_district_ecocrop_vs_yield_score(yield_data, ecocrop_data, oof_predictions)
    plot_suitability_heatmap(suitability, districts)
    plot_residuals(oof_predictions)
    plot_top_species_r2_vs_baseline(oof_predictions, "Extra Trees Regressor")
    plot_species_largest_r2_difference(oof_predictions, "Extra Trees Regressor")
    plot_soil_raster_heatmaps()
    plot_soil_district_heatmaps()
    plot_climate_beeswarm()
    plot_observations_per_year(yield_data)
    plot_area_and_production_by_year()
    plot_yield_data_area_and_production_by_year(yield_data)
    plot_national_yield_by_crop_type(yield_data)
    plot_district_revenue(yield_data)
    plot_feature_importance()

    # adv_oof_predictions = temporal_out_of_fold_predictions(
    #     load_advanced_model_data(), model_path=ADV_MODEL_PATH
    # )
    save_per_crop_metrics({
        "Malaysian model": oof_predictions,
        #"Tropical model": adv_oof_predictions,
    })

    print(f"Created plots in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
