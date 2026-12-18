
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


PAST_YIELD_FEATURES = ["3_year_avg_yield", "relative_3_year_avg_yield", "past_year_yield"]


def add_past_yield_history(df: pd.DataFrame, window: int = 3, verbose: bool = True) -> pd.DataFrame:
    """Add past-yield columns for each district-crop-year row.

    Only years before the row's own year are used, so no column contains the
    yield it sits next to.

    * ``3_year_avg_yield``: mean yield of the crop in the same district over
      the previous ``window`` years (years t-3..t-1 that have data; NaN if none).
    * ``relative_3_year_avg_yield``: ``3_year_avg_yield`` divided by the crop's
      national yield over the same years, where the national yield is total
      production / total planted area across all districts (as in
      ``predict.load_national_mean_yields``). 1.0 = national average,
      above 1 = the district usually out-yields the country for this crop.
    * ``past_year_yield``: the crop's yield in the same district in year t-1
      (NaN if the crop was not recorded there that year).
    """
    required = {"district", "crop_species", "year", "yield", "production", "planted_area"}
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
    # national totals per crop and year, used for an area-weighted national yield
    national_totals = (
        df.assign(year=years)
        .groupby(["crop_species", "year"])[["production", "planted_area"]].sum(min_count=1)
    )

    district_lags, production_lags, area_lags = [], [], []
    for lag in range(1, window + 1):
        past_year = years - lag
        district_key = pd.MultiIndex.from_arrays([df["district"], df["crop_species"], past_year])
        national_key = pd.MultiIndex.from_arrays([df["crop_species"], past_year])
        district_lags.append(district_yield.reindex(district_key).to_numpy())
        totals = national_totals.reindex(national_key)
        production_lags.append(totals["production"].to_numpy())
        area_lags.append(totals["planted_area"].to_numpy())

    district_lags = np.column_stack(district_lags)
    # use the national data only from years in which the district has data,
    # so both sides of the ratio cover the same years
    has_district = ~np.isnan(district_lags)
    national_production = np.where(has_district, np.column_stack(production_lags), np.nan)
    national_area = np.where(has_district, np.column_stack(area_lags), np.nan)

    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        # rows with no yield in the previous years get NaN, which is intended
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        avg_yield = np.nanmean(district_lags, axis=1)
        national_yield = np.nansum(national_production, axis=1) / np.nansum(national_area, axis=1)
    national_yield = np.where(np.isfinite(national_yield) & (national_yield > 0), national_yield, np.nan)

    df["3_year_avg_yield"] = avg_yield
    df["relative_3_year_avg_yield"] = avg_yield / national_yield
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
