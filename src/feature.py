
"""Read and prepare the cleaned yield/climate CSV for model training."""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd


DATA_FILENAME = "yield_with_climate_cleaned.csv"
TARGET_COLUMNS = ("yield",)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


def remove_extreme_yield_outliers(
	frame: pd.DataFrame,
	yield_col: str = "yield",
	crop_col: str = "crop_species",
	iqr_multiplier: float = 3.0,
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




def load_yield_data_features(path: Optional[str] = None, target_col = 'yield') -> Tuple[pd.DataFrame, Optional[pd.Series]]:
	"""Load the dataset from an explicit path or common project locations."""
	csv_path = CLEANED_DATA_DIR / DATA_FILENAME if path is None else Path(path)

	if csv_path.is_file():
			frame= pd.read_csv(csv_path)

	print(f"Loaded {len(frame)} rows from {csv_path}")
	if target_col == "yield" and "crop_species" in frame.columns:
		frame = remove_extreme_yield_outliers(frame, yield_col=target_col, iqr_multiplier=4.0, min_group_size=4)

	print(f"After removing extreme yield outliers, {len(frame)} rows remain.")

	# print(
    # frame.groupby("crop_species")["yield"]
    #   .agg(["count", "mean", "median", "std", "min", "max"])
    #   .sort_values("max", ascending=False)
    #   .head(20)
	# )

	frame.columns = [str(column).strip() for column in frame.columns]

	target = frame.pop(target_col) if target_col is not None else None

	print(f"lenght before dropping nan rows is {len(frame)}")
	frame = frame.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
	print(f"lenght after dropping nan rows is {len(frame)}")
    
    #new column
	frame["temperature_range"] = (
			pd.to_numeric(frame['avg_temp_max'], errors="coerce") - pd.to_numeric(frame['avg_temp_min'], errors="coerce")
		)

	frame["ph_optimal"] = ( frame['PHOPMX'] + frame['PHOPMN']) /2
	frame["ph_diff"] = abs(frame['pH'] - frame['ph_optimal'])
	frame['diff_from_maxtmp'] = frame['TOPMX'] - frame['avg_temp_max']
	frame['diff_from_mintmp'] = frame['avg_temp_min'] - frame['TOPMN']

	target = pd.to_numeric(target, errors="coerce")
		
	return frame, target


if __name__ == "__main__":
	X, y = load_yield_data_features()
	print(f"Features: {X.shape[0]} rows, {X.shape[1]} columns")
