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

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
from predict import ADV_MODEL_PATH, GEO_MODEL_PATH
from train import predict_crop_mean_baseline, print_temporal_species_results

PLOT_COLOR = "#1976D2"
DISTRICT_LIMIT = 20
TEMPORAL_FOLDS = (
    (range(2017, 2021), 2021),
    (range(2017, 2022), 2022),
    (range(2017, 2023), 2023),
    (range(2017, 2024), 2024),
)
MODEL_FEATURES = ["crop_species", "crop_type", "district", "state"]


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
    """
    fitted_model = joblib.load(model_path)
    if features is None:
        features = list(getattr(fitted_model, "feature_names_in_", MODEL_FEATURES))
    missing = set(features) - set(yield_data.columns)
    if missing:
        raise ValueError(
            f"Data for {Path(model_path).name} is missing features: {sorted(missing)}"
        )

    # Drop rows missing categorical features, year or yield; numeric gaps are
    # left for the model pipeline's imputer, as in training.
    categorical = [
        column for column in features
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
        model = clone(fitted_model)
        model.fit(train[features], train["yield"])
        predicted = np.maximum(model.predict(validation[features]), 0)
        # Baseline uses crop-state means only when the model itself sees state.
        baseline = predict_crop_mean_baseline(
            train[features], train["yield"], validation[features]
        )
        fold = validation[["crop_species", "year", "yield"]].copy()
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
    """Box-plot the five crops with smallest and largest observed yield ranges."""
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
    boxes = [values.loc[values["crop_species"] == crop, "yield"].to_numpy() for crop in selected]
    labels = [crop.replace("_", " ") for crop in selected]

    fig, ax = plt.subplots(figsize=(13, 6))
    ax.boxplot(boxes, tick_labels=labels, patch_artist=True,
               boxprops={"facecolor": "#BBDEFB", "edgecolor": PLOT_COLOR},
               medianprops={"color": "#C62828", "linewidth": 1.6},
               whiskerprops={"color": PLOT_COLOR},
               capprops={"color": PLOT_COLOR},
               flierprops={"marker": ".", "markersize": 2, "alpha": 0.35})
    ax.set_title("Observed yield distributions for crops with the smallest and largest ranges")
    ax.set_xlabel("Crop species")
    ax.set_ylabel("Yield (tonnes per hectare)")
    ax.tick_params(axis="x", rotation=35)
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
               boxprops={"facecolor": "#C8E6C9", "edgecolor": "#388E3C"},
               medianprops={"color": "#C62828", "linewidth": 1.6},
               whiskerprops={"color": "#388E3C"},
               capprops={"color": "#388E3C"},
               flierprops={"marker": ".", "markersize": 2, "alpha": 0.3})
    ax.set_title(
        "EcoCrop suitability scores by district\n"
        "(district pH; moderate fertility and low salinity held constant)"
    )
    ax.set_xlabel(f"District (top {len(districts)} by record coverage)")
    ax.set_ylabel("Suitability score (0–100)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save_figure(fig, "02_suitability_scores_by_district.png")


def plot_actual_vs_predicted(oof: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 7))
    actual = oof["yield"].to_numpy()
    predicted = oof["predicted_yield"].to_numpy()
    max_value = float(np.nanmax([actual.max(), predicted.max()]))
    ax.scatter(actual, predicted, s=13, alpha=0.3, color=PLOT_COLOR, edgecolors="none")
    ax.plot([0, max_value], [0, max_value], linestyle="--", color="#C62828",
            linewidth=1.6, label="Perfect prediction")
    ax.set_xlim(left=0)
    ax.set_xlim(right=80)
    ax.set_ylim(top=80)
    ax.set_ylim(bottom=0)
    ax.set_title("Actual versus predicted crop yield")
    ax.set_xlabel("Actual yield (tonnes per hectare)")
    ax.set_ylabel("Predicted yield (tonnes per hectare)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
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
    ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "04_ecocrop_score_vs_yield_score.png")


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
    fig.colorbar(image, ax=ax, label="Suitability score (0–100)", shrink=0.8)
    fig.tight_layout()
    save_figure(fig, "05_suitability_score_heatmap.png")


def plot_residuals(oof: pd.DataFrame) -> None:
    residuals = oof["yield"] - oof["predicted_yield"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(oof["predicted_yield"], residuals, s=13, alpha=0.3,
               color=PLOT_COLOR, edgecolors="none")
    ax.axhline(0, linestyle="--", color="#C62828", linewidth=1.5)
    ax.set_title("Residuals versus predicted yield")
    ax.set_xlabel("Predicted yield (tonnes per hectare)")
    ax.set_ylabel("Residual (actual − predicted yield)")
    ax.grid(alpha=0.2)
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
        label="Mean Baseline",
        color="grey"
    )
    ax.set_yticks(y)
    ax.set_yticklabels([
        crop.replace("_", " ") for crop in top_species["crop_species"]
    ])
    ax.set_xlabel("R² Score")
    ax.set_title(f"Top 10 Species by R² Score for {model_name}")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.legend(loc="lower right")
    ax.invert_yaxis()
    fig.tight_layout()
    save_figure(fig, f"07_top_species_r2_{model_name.replace(' ', '_')}.png")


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
    plot_suitability_heatmap(suitability, districts)
    plot_residuals(oof_predictions)
    plot_top_species_r2_vs_baseline(oof_predictions, "Extra Trees Regressor")

    # adv_oof_predictions = temporal_out_of_fold_predictions(
    #     load_advanced_model_data(), model_path=ADV_MODEL_PATH
    # )

    print(f"Created eight plots in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
