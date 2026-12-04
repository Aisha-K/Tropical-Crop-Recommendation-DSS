
"""Read and prepare the cleaned yield/climate CSV for model training."""

from pathlib import Path
from typing import Optional, Tuple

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
	frame["ph_diff"] = abs(frame['pH'] - frame['ph_optimal'])
	frame['diff_from_maxtmp'] = frame['TOPMX'] - frame['avg_temp_max']
	frame['diff_from_mintmp'] = frame['avg_temp_min'] - frame['TOPMN']

	target = frame.pop(target_col) if target_col is not None else None
	target = pd.to_numeric(target, errors="coerce")
	
	return frame, target


if __name__ == "__main__":
	X, y = load_yield_data_features()
	print(f"Features: {X.shape[0]} rows, {X.shape[1]} columns")
