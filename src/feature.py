
"""Read and prepare the cleaned yield/climate CSV for model training."""

from pathlib import Path
from typing import Optional, Tuple

import warnings

import numpy as np
import pandas as pd

from fetch_climate_data import print_weather_data_counts


DATA_FILENAME = "yield_with_climate_cleaned.csv"
TARGET_COLUMNS = ("yield",)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
YIELD_DATA_PATH = CLEANED_DATA_DIR / "yield_with_climate_cleaned.csv"
PRICE_DATA_PATH = CLEANED_DATA_DIR / "commodity_prices_2026_annual_average_cleaned.csv"
REFERENCE_VALUES_PATH = CLEANED_DATA_DIR / "reference_values.csv"



"""Save national P5 and P95 reference values for yield and revenue to a CSV."""
def build_reference_values() -> pd.DataFrame:
    """Yield (t/ha): one row per crop. Revenue (RM/ha): one row for all crops."""
    yields = pd.read_csv(YIELD_DATA_PATH, usecols=["crop_species", "yield"])
    prices = pd.read_csv(
        PRICE_DATA_PATH, usecols=["crop_species", "annual_average_price"]
    )

    reference = (
        yields.groupby("crop_species")["yield"]
        .quantile([0.05, 0.95]).unstack()
        .set_axis(["p5", "p95"], axis=1).reset_index()
    )
    reference.insert(0, "metric", "yield")

    # t/ha * 1000 kg/t * RM/kg = RM/ha; crops without a price are left out
    priced = yields.merge(prices, on="crop_species")
    revenue = priced["yield"] * 1000 * priced["annual_average_price"]
    reference.loc[len(reference)] = [
        "revenue", "all", revenue.quantile(0.05), revenue.quantile(0.95)
    ]

    reference.to_csv(REFERENCE_VALUES_PATH, index=False)
    return reference


def load_yield_data_features(path: Optional[str] = None, target_col = 'yield') -> Tuple[pd.DataFrame, Optional[pd.Series]]:
	"""Load the dataset from an explicit path or common project locations."""
	csv_path = CLEANED_DATA_DIR / DATA_FILENAME if path is None else Path(path)

	if csv_path.is_file():
			frame= pd.read_csv(csv_path)

	print(f"Loaded {len(frame)} rows from {csv_path}")

	# print(
    # frame.groupby("crop_species")["yield"]
    #   .agg(["count", "mean", "median", "std", "min", "max"])
    #   .sort_values("max", ascending=False)
    #   .head(20)
	# )

	frame.columns = [str(column).strip() for column in frame.columns]

    #new column
	frame["temperature_range"] = (
			pd.to_numeric(frame['avg_temp_max'], errors="coerce") - pd.to_numeric(frame['avg_temp_min'], errors="coerce")
		)

	frame["ph_optimal"] = ( frame['PHOPMX'] + frame['PHOPMN']) /2
	frame["ph_diff"] = abs((frame['pH']/10) - frame['ph_optimal']) #need to rescale pH
	frame['diff_from_maxtmp'] = frame['TOPMX'] - frame['avg_temp_max']
	frame['diff_from_mintmp'] = frame['avg_temp_min'] - frame['TOPMN']

	target = frame.pop(target_col) if target_col is not None else None
	target = pd.to_numeric(target, errors="coerce")
	
	return frame, target


PAST_YIELD_FEATURES = ["3_year_avg_yield", "past_year_yield"]


def add_past_yield_history(df: pd.DataFrame, window: int = 3, verbose: bool = True) -> pd.DataFrame:
    """Add past-yield columns for each district-crop-year row.

    Only years before the row's own year are used, so no column contains the
    yield it sits next to.

    * ``3_year_avg_yield``: mean yield of the crop in the same district over
      the previous ``window`` years (years t-3..t-1 that have data; NaN if none).
    * ``past_year_yield``: the crop's yield in the same district in year t-1
      (NaN if the crop was not recorded there that year).
    """
    required = {"district", "crop_species", "year", "yield"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Cannot add past-yield history; missing columns: {sorted(missing)}")

    df = df.copy()
    years = pd.to_numeric(df["year"], errors="coerce")

    # one yield per district, crop and year
    district_yield = (
        df.assign(year=years)
        .groupby(["district", "crop_species", "year"])["yield"].mean()
    )
    district_lags = []
    for lag in range(1, window + 1):
        past_year = years - lag
        district_key = pd.MultiIndex.from_arrays([df["district"], df["crop_species"], past_year])
        district_lags.append(district_yield.reindex(district_key).to_numpy())
    district_lags = np.column_stack(district_lags)

    with warnings.catch_warnings():
        # rows with no yield in the previous years get NaN, which is intended
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        avg_yield = np.nanmean(district_lags, axis=1)

    df["3_year_avg_yield"] = avg_yield
    df["past_year_yield"] = district_lags[:, 0]

    if verbose:
        filled = df[PAST_YIELD_FEATURES].notna().mean()
        print("Past-yield history coverage: " + ", ".join(f"{c}={v:.1%}" for c, v in filled.items()))
    return df


SHRUNK_CELL_FEATURES = ["shrunk_cell_mean_yield"]


def add_shrunk_cell_mean(df: pd.DataFrame, k: float = 3, verbose: bool = True) -> pd.DataFrame:
    """Add a shrunk crop-district mean yield, built from earlier years only.

    For a row in year t, using only rows from years before t that have a yield:

    * ``cell_mean``: mean yield of the crop in the row's district, over ``n`` years.
    * ``prior``: mean yield of the crop in the row's state (the crop's national
      mean if the state has none).
    * ``shrunk_cell_mean_yield = (n * cell_mean + k * prior) / (n + k)``, so a
      district with few years of data leans on its state, and one with no data
      gets the state value. NaN when the crop has no earlier data at all.

    Using only earlier years, like ``add_past_yield_history``, means a training
    row's value never contains its own yield. A leave-one-out mean would: within
    one crop-district it falls exactly as the row's yield rises, which a model
    that also sees crop and district can learn and exploit.
    """
    required = {"district", "state", "crop_species", "year", "yield"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"Cannot add shrunk cell mean; missing columns: {sorted(missing)}")

    df = df.copy()
    years = pd.to_numeric(df["year"], errors="coerce")
    known = df["yield"].notna()
    shrunk = pd.Series(np.nan, index=df.index, dtype=float)

    for year in sorted(years.dropna().unique()):
        past = df[known & (years < year)]
        if past.empty:
            continue
        rows = df[years == year]

        cell = past.groupby(["crop_species", "district"])["yield"].agg(["sum", "size"])
        cell = cell.reindex(pd.MultiIndex.from_frame(rows[["crop_species", "district"]]))
        cell_sum = cell["sum"].fillna(0).to_numpy()
        n = cell["size"].fillna(0).to_numpy()

        crop_state = past.groupby(["crop_species", "state"])["yield"].mean()
        prior = pd.Series(
            crop_state.reindex(pd.MultiIndex.from_frame(rows[["crop_species", "state"]])).to_numpy(),
            index=rows.index,
        ).fillna(rows["crop_species"].map(past.groupby("crop_species")["yield"].mean()))

        shrunk.loc[rows.index] = (cell_sum + k * prior.to_numpy()) / (n + k)

    df["shrunk_cell_mean_yield"] = shrunk

    if verbose:
        print(f"Shrunk cell mean coverage: {shrunk.notna().mean():.1%}")
    return df


if __name__ == "__main__":
	X, y = load_yield_data_features()
	print(f"Features: {X.shape[0]} rows, {X.shape[1]} columns")
	print(build_reference_values())
