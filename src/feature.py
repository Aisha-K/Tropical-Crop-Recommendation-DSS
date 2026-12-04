
"""Read and prepare the cleaned yield/climate CSV for model training."""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from fetch_climate_data import print_weather_data_counts


DATA_FILENAME = "yield_with_climate_cleaned.csv"
TARGET_COLUMNS = ("yield",)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def remove_extreme_yield_outliers(
	frame: pd.DataFrame,
	yield_col: str = "yield",
	crop_col: str = "crop_species",
	iqr_multiplier: float = 4.0,
	min_group_size: int = 4,
) -> pd.DataFrame:
	"""Remove extreme yield values using per-crop Tukey fences.

	Rows outside ``Q1 - iqr_multiplier * IQR`` or
	``Q3 + iqr_multiplier * IQR`` are removed within each crop species.
	Groups with too few numeric yields, or with no yield variation, are kept.
	"""
	
	if iqr_multiplier < 0:
		raise ValueError("iqr_multiplier must be non-negative")
	if min_group_size < 1:
		raise ValueError("min_group_size must be at least 1")

	yields = pd.to_numeric(frame[yield_col], errors="coerce")
	grouped = yields.groupby(frame[crop_col], dropna=False)
	q1 = grouped.transform(lambda values: values.quantile(0.25))
	q3 = grouped.transform(lambda values: values.quantile(0.75))
	iqr = q3 - q1
	group_sizes = grouped.transform("count")
	keep = (
		group_sizes.lt(min_group_size)
		| iqr.eq(0)
		| (yields.ge(q1 - iqr_multiplier * iqr) & yields.le(q3 + iqr_multiplier * iqr))
	)
	# Preserve rows with missing/non-numeric yield values for the loader's existing handling.
	keep |= yields.isna()
	display_columns = [crop_col, yield_col]
	display_columns.extend(
		column for column in ("state", "district")
		if column in frame.columns and column not in display_columns
	)
	removed = frame.loc[~keep, display_columns]
	
	# print(f"Removed {len(removed)} extreme yield outlier(s).")
	# if not removed.empty:
	# 	print(removed.to_string(index=True))

	return frame.loc[keep].copy()


def remove_yield_outliers_by_species(
	frame: pd.DataFrame,
	yield_col: str = "yield",
	crop_col: str = "crop_species",
	iqr_multiplier: float = 3.0,
	min_group_size: int = 4,
) -> pd.DataFrame:
	"""Remove yield outliers using separate IQR bounds for each crop species."""
	if iqr_multiplier < 0:
		raise ValueError("iqr_multiplier must be non-negative")
	if min_group_size < 1:
		raise ValueError("min_group_size must be at least 1")
	if crop_col not in frame.columns:
		raise KeyError(f"Crop species column {crop_col!r} is missing")
	if yield_col not in frame.columns:
		raise KeyError(f"Yield column {yield_col!r} is missing")

	yields = pd.to_numeric(frame[yield_col], errors="coerce")
	grouped = yields.groupby(frame[crop_col], dropna=False)
	q1 = grouped.transform(lambda values: values.quantile(0.25))
	q3 = grouped.transform(lambda values: values.quantile(0.75))
	iqr = q3 - q1
	group_sizes = grouped.transform("count")

	within_species_bounds = yields.ge(q1 - iqr_multiplier * iqr) & yields.le(
		q3 + iqr_multiplier * iqr
	)
	keep = group_sizes.lt(min_group_size) | within_species_bounds | yields.isna()
	
	# removed = frame.loc[~keep][["crop_species","yield"]]
	# if not removed.empty:
	# 	print(removed.to_string(index=True))

	return frame.loc[keep].copy()




def load_yield_data_features(path: Optional[str] = None, target_col = 'yield') -> Tuple[pd.DataFrame, Optional[pd.Series]]:
	"""Load the dataset from an explicit path or common project locations."""
	csv_path = CLEANED_DATA_DIR / DATA_FILENAME if path is None else Path(path)

	if csv_path.is_file():
			frame= pd.read_csv(csv_path)

	print(f"Loaded {len(frame)} rows from {csv_path}")
	if target_col == "yield" and "crop_species" in frame.columns:
		frame = remove_yield_outliers_by_species(
			frame, yield_col=target_col, crop_col="crop_species",
			iqr_multiplier=5, min_group_size=4,
		)

	print(f"After removing extreme yield outliers, {len(frame)} rows remain.")

	# print(
    # frame.groupby("crop_species")["yield"]
    #   .agg(["count", "mean", "median", "std", "min", "max"])
    #   .sort_values("max", ascending=False)
    #   .head(20)
	# )

	frame.columns = [str(column).strip() for column in frame.columns]

	columns_to_check = [
		"crop_species", "crop_type", "district","state",
        #'temperature_range',
        'avg_temp_max',
        'avg_temp_min',
        #"diff_from_maxtmp",
        #"diff_from_mintmp",
        "total_rainfall",
        'et0_fao_evapotranspiration',
        'shortwave_radiation_sum',
        #"ph_diff", 
        "pH",
        "soc",
        "cec",
        "nitrogen",
        "clay",
	]

	#print the districts that have been dropped due to missing values in the required columns
	districts_before_drop = frame["district"].unique()

	before_drop = len(frame)
	print(f"lenght before dropping rows with nan {before_drop}")
	frame = (
		frame
		.replace([np.inf, -np.inf], np.nan)
		.dropna(subset=columns_to_check)
	)
	after_drop = len(frame)
	print(f"lenght after dropping rows with nan is {after_drop}")

	#districts after
	districts_after_drop = frame["district"].unique()
	dropped_districts = set(districts_before_drop) - set(districts_after_drop)
	print(f"Dropped districts due to missing values in required columns: {dropped_districts}")

	if before_drop-after_drop > len(frame)*0.1:
		print(f"Warning: Dropped {before_drop-after_drop} rows ({(before_drop-after_drop)/len(frame)*100:.2f}%) due to missing values in required columns. CHECK FETCHED DATASETS.")

    #new column
	frame["temperature_range"] = (
			pd.to_numeric(frame['avg_temp_max'], errors="coerce") - pd.to_numeric(frame['avg_temp_min'], errors="coerce")
		)

	frame["ph_optimal"] = ( frame['PHOPMX'] + frame['PHOPMN']) /2
	frame["ph_diff"] = abs(frame['pH'] - frame['ph_optimal'])
	frame['diff_from_maxtmp'] = frame['TOPMX'] - frame['avg_temp_max']
	frame['diff_from_mintmp'] = frame['avg_temp_min'] - frame['TOPMN']

	target = frame.pop(target_col) if target_col is not None else None
	target = pd.to_numeric(target, errors="coerce")
	
	return frame, target


if __name__ == "__main__":
	X, y = load_yield_data_features()
	print(f"Features: {X.shape[0]} rows, {X.shape[1]} columns")
