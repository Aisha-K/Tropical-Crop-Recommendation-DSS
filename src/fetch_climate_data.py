import json
import argparse
from pathlib import Path
import openmeteo_requests
import requests_cache
from retry_requests import retry
import pandas as pd
import time


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DISTRICT_MAP_FILE = RAW_DATA_DIR / "malaysia.district.geojson"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "rain_sum",
    "et0_fao_evapotranspiration",
    "shortwave_radiation_sum",
]

def get_lat_long_per_district(district_map: geoJSON) -> pd.DataFrame:
    """Extract the latitude and longitude for each district from a GeoJSON object."""
    district_data = []
    for feature in district_map["features"]:
        district_name = feature["properties"]["name"]
        state_name = feature["properties"]["state"]
        coordinates = feature["geometry"]["coordinates"]
        # Calculate the centroid of the polygon to get a representative lat/long
        if feature["geometry"]["type"] == "Polygon":
            lon, lat = zip(*coordinates[0])
            centroid_lat = sum(lat) / len(lat)
            centroid_lon = sum(lon) / len(lon)
            district_data.append({"state": state_name, "district": district_name, "latitude": centroid_lat, "longitude": centroid_lon})
        elif feature["geometry"]["type"] == "MultiPolygon":
            # For MultiPolygons, take the first polygon's centroid
            lon, lat = zip(*coordinates[0][0])
            centroid_lat = sum(lat) / len(lat)
            centroid_lon = sum(lon) / len(lon)
            district_data.append({"state": state_name, "district": district_name, "latitude": centroid_lat, "longitude": centroid_lon})
    
    return pd.DataFrame(district_data)


def append_weather_data(
    weather_data: pd.DataFrame,
    output_file: Path,
    district_df: pd.DataFrame,
) -> int:
    """Append new district weather rows, adding state and skipping duplicates."""
    if weather_data.empty:
        return 0

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    location_keys = ["district", "latitude", "longitude"]
    row_keys = [*location_keys, "state", "date"]

    location_states = district_df[location_keys + ["state"]].copy()
    for frame in (location_states, weather_data):
        frame["latitude"] = pd.to_numeric(frame["latitude"], errors="coerce").round(6)
        frame["longitude"] = pd.to_numeric(frame["longitude"], errors="coerce").round(6)
    location_states = location_states.drop_duplicates(location_keys)

    def add_state(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame["latitude"] = pd.to_numeric(frame["latitude"], errors="coerce").round(6)
        frame["longitude"] = pd.to_numeric(frame["longitude"], errors="coerce").round(6)
        state_lookup = location_states.rename(columns={"state": "_mapped_state"})
        frame = frame.merge(state_lookup, on=location_keys, how="left", validate="many_to_one")
        if "state" in frame.columns:
            frame["state"] = frame["state"].fillna(frame["_mapped_state"])
        else:
            frame["state"] = frame["_mapped_state"]
        return frame.drop(columns="_mapped_state")

    new_rows = add_state(weather_data)
    new_rows["date"] = new_rows["date"].astype(str)
    existing_file = output_file.exists() and output_file.stat().st_size > 0

    if existing_file:
        existing_columns = pd.read_csv(output_file, nrows=0).columns
        existing = add_state(pd.read_csv(output_file))
        existing["date"] = existing["date"].astype(str)
        new_rows = new_rows.drop_duplicates(subset=row_keys, keep="last")

        # Rewrite once when upgrading legacy columns (including state or the
        # expanded variable set); prefer newly fetched values for matching days.
        if "state" not in existing_columns or set(existing.columns) != set(new_rows.columns):
            combined = pd.concat([existing, new_rows], ignore_index=True, sort=False)
            combined = combined.drop_duplicates(subset=row_keys, keep="last")
            combined.to_csv(output_file, index=False)
            return len(new_rows)

        existing = existing.reindex(columns=new_rows.columns)
        existing_keys = existing[row_keys].drop_duplicates().assign(_already_saved=True)
        new_rows = new_rows.merge(existing_keys, on=row_keys, how="left")
        new_rows = new_rows.loc[new_rows["_already_saved"].isna()].drop(
            columns="_already_saved"
        )

    if not new_rows.empty:
        new_rows.to_csv(
            output_file,
            mode="a" if existing_file else "w",
            header=not existing_file,
            index=False,
        )
    return len(new_rows)


def print_weather_data_counts(
    weather_file: Path = RAW_DATA_DIR / "weather_df_api_2016_2024.csv",
) -> pd.DataFrame:
    """Print day counts for each district/year and identify missing coverage.

    Counts are based on distinct parsed dates, so duplicate rows for a
    district and date do not inflate the reported number of days.
    """
    weather_file = Path(weather_file)
    if not weather_file.exists():
        raise FileNotFoundError(f"Weather data file not found: {weather_file}")

    weather_data = pd.read_csv(weather_file)
    required_columns = {"district", "date"}
    missing_columns = required_columns - set(weather_data.columns)
    if missing_columns:
        raise ValueError(
            f"Expected columns {sorted(required_columns)} in {weather_file}; "
            f"missing {sorted(missing_columns)}"
        )

    location_columns = [
        column for column in ("state", "district") if column in weather_data.columns
    ]
    expected_years = list(range(2016, 2025))
    weather_data["_parsed_date"] = pd.to_datetime(
        weather_data["date"], errors="coerce"
    )
    invalid_date_count = int(weather_data["_parsed_date"].isna().sum())
    weather_data["_year"] = weather_data["_parsed_date"].dt.year
    valid_data = weather_data.loc[
        weather_data["_parsed_date"].notna()
        & weather_data["_year"].isin(expected_years)
    ].copy()

    locations = (
        weather_data[location_columns]
        .dropna(subset=["district"])
        .drop_duplicates()
        .sort_values(location_columns)
    )
    location_index = pd.MultiIndex.from_frame(locations[location_columns])
    if valid_data.empty:
        counts_by_year = pd.DataFrame(
            0, index=location_index, columns=expected_years
        )
    else:
        counts_by_year = (
            valid_data.groupby(location_columns + ["_year"])["_parsed_date"]
            .nunique()
            .unstack("_year", fill_value=0)
            .reindex(index=location_index, columns=expected_years, fill_value=0)
        )
    counts_by_year.columns = [str(year) for year in counts_by_year.columns]
    district_counts = locations.merge(
        counts_by_year.reset_index(), on=location_columns, how="left"
    )
    year_columns = [str(year) for year in expected_years]
    district_counts[year_columns] = district_counts[year_columns].fillna(0).astype(int)
    district_counts["all_years_present"] = district_counts[year_columns].gt(0).all(axis=1)
    district_counts["missing_years"] = district_counts[year_columns].apply(
        lambda row: ", ".join(
            year for year in year_columns if row[year] == 0
        ),
        axis=1,
    )

    print(f"Weather coverage in {weather_file}")
    print(f"Districts found: {len(district_counts)}")
    print(f"Rows with invalid dates: {invalid_date_count}")
    print("Distinct weather days per district and year:")
    print(district_counts.to_string(index=False))

    yearly_counts = []
    for year in expected_years:
        counts = district_counts[str(year)]
        yearly_counts.append({
            "year": year,
            "calendar_days": 366 if pd.Timestamp(year=year, month=12, day=31).is_leap_year else 365,
            "districts_with_data": int(counts.gt(0).sum()),
            "districts_missing": int(counts.eq(0).sum()),
            "total_district_days": int(counts.sum()),
            "min_days_per_district": int(counts.min()) if len(counts) else 0,
            "max_days_per_district": int(counts.max()) if len(counts) else 0,
        })
    print("\nYearly coverage summary:")
    print(pd.DataFrame(yearly_counts).to_string(index=False))
    print(
        f"\nDistricts with all years present: "
        f"{int(district_counts['all_years_present'].sum())}/{len(district_counts)}"
    )
    return district_counts


def get_climate_data(
    district_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    start_batch: int = 1,
    climate_models: list[str] | None = None,
) -> pd.DataFrame:
    """Make API calls and process climate data and return a 
    cleaned DataFrame with annual averages per district."""

     # Set up Open-Meteo client with caching and retries
    cache_session = requests_cache.CachedSession(".cache", expire_after=-1)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    url = (
        "https://climate-api.open-meteo.com/v1/climate"
        if climate_models
        else "https://archive-api.open-meteo.com/v1/archive"
    )

    all_weather_data = []
    failed_batches = []
    batch_size = 20
    if start_batch < 1:
        raise ValueError("start_batch must be at least 1")

    total_batches = (
        len(district_df) + batch_size - 1
    ) // batch_size

    if start_batch > total_batches and total_batches > 0:
        raise ValueError(
            f"start_batch ({start_batch}) exceeds the total number of batches ({total_batches})"
        )

    for batch_start in range((start_batch - 1) * batch_size, len(district_df), batch_size):
        print(f"Processing batch {batch_start // batch_size + 1}/{total_batches}...")
        batch = district_df.iloc[
            batch_start:batch_start + batch_size
        ]

        batch_number = batch_start // batch_size + 1

        params = {
            "start_date": start_date,
            "end_date": end_date,
            "daily": DAILY_VARIABLES,
        }
        if climate_models:
            params["models"] = climate_models
        else:
            params["timezone"] = "Asia/Kuala_Lumpur"
            params["latitude"] = batch["latitude"].astype(float).tolist()
            params["longitude"] = batch["longitude"].astype(float).tolist()

        batch_weather_data = []
        try:
            # Climate API returns one response per requested model. Request
            # each district separately so responses remain tied to that district.
            if climate_models:
                district_responses = []
                for _, row in batch.iterrows():
                    district_params = {
                        **params,
                        "latitude": float(row["latitude"]),
                        "longitude": float(row["longitude"]),
                    }
                    district_responses.append((
                        row,
                        list(zip(
                            climate_models,
                            openmeteo.weather_api(url, params=district_params),
                        )),
                    ))
            else:
                responses = openmeteo.weather_api(url, params=params)
                district_responses = [
                    (row, [(None, response)])
                    for ((_, row), response) in zip(batch.iterrows(), responses)
                ]

            for row, responses in district_responses:
                for model_name, response in responses:
                    daily = response.Daily()
                    dates = pd.date_range(
                        start=pd.to_datetime(daily.Time(), unit="s", utc=True),
                        end=pd.to_datetime(daily.TimeEnd(), unit="s", utc=True),
                        freq=pd.Timedelta(seconds=daily.Interval()),
                        inclusive="left",
                    )
                    if not climate_models:
                        dates = dates.tz_convert("Asia/Kuala_Lumpur")

                    daily_dataframe = pd.DataFrame({
                        "state": row["state"],
                        "district": row["district"],
                        "latitude": float(row["latitude"]),
                        "longitude": float(row["longitude"]),
                        "date": dates.date,
                        "temperature_2m_max": daily.Variables(0).ValuesAsNumpy(),
                        "temperature_2m_min": daily.Variables(1).ValuesAsNumpy(),
                        "rain_sum": daily.Variables(2).ValuesAsNumpy(),
                        "et0_fao_evapotranspiration": daily.Variables(3).ValuesAsNumpy(),
                        "shortwave_radiation_sum": daily.Variables(4).ValuesAsNumpy(),
                    })
                    if climate_models:
                        daily_dataframe["model"] = model_name
                    batch_weather_data.append(daily_dataframe)

            print(
                f"Completed batch {batch_number}/{total_batches}"
            )

        except Exception as e:
            print(f"Failed batch {batch_number}: {e}")

            failed_batches.append({
                "batch_number": batch_number,
                "start_index": batch_start,
                "end_index": batch_start + len(batch) - 1,
                "error": str(e)
            })

        # Append this batch's results so a resumed run preserves prior data.
        if batch_weather_data:
            batch_weather_df = pd.concat(batch_weather_data, ignore_index=True)
            if climate_models:
                # Preserve the downstream one-row-per-district/day schema by
                # averaging each requested climate model's daily values.
                batch_weather_df = batch_weather_df.groupby(
                    ["state", "district", "latitude", "longitude", "date"],
                    as_index=False,
                ).agg({
                    "temperature_2m_max": "mean",
                    "temperature_2m_min": "mean",
                    "rain_sum": "mean",
                    "et0_fao_evapotranspiration": "mean",
                    "shortwave_radiation_sum": "mean",
                })
            all_weather_data.append(batch_weather_df)
            output_file = Path("./data/district_weather_daily.csv")
            batch_weather_df.to_csv(
                output_file,
                mode="a",
                header=not output_file.exists() or output_file.stat().st_size == 0,
                index=False,
            )

        # Wait 61 seconds between batches to avoid rate limits
        if climate_models and (batch_start + batch_size < len(district_df)):
            time.sleep(61) 

    # Return successful results from this invocation. They were appended above.
    if all_weather_data:
        weather_df = pd.concat(
            all_weather_data, ignore_index=True
        )
        print("\nTotal weather records:", len(weather_df))
        print(
            "Districts downloaded:",
            weather_df["district"].nunique()
        )
    else:
        weather_df = pd.DataFrame()

    # Save failed batches
    failed_df = pd.DataFrame(failed_batches)

    if not failed_df.empty:
        print("\nFailed batches:")
        print(failed_df)
        failed_df.to_csv("./data/failed_batches.csv", index=False)

    return weather_df


def main(start_batch_one: int = 1, start_batch_two: int = 1) -> None:

    # get a representative lat and long for each distrinct from the geojson file and save to a csv for later use
    with DISTRICT_MAP_FILE.open(encoding="utf-8") as district_map_file:
        district_map = json.load(district_map_file)
    lat_long_df = get_lat_long_per_district(district_map)
    lat_long_df.to_csv(PROCESSED_DATA_DIR / "district_lat_long_cleaned.csv", index=False)

    if start_batch_one != -1:
        # make API requests toget climate data for each district
        weather_df_2016_2024 = get_climate_data(
            lat_long_df, "2016-01-01", "2024-12-31", start_batch=start_batch_one
        )
        # Append this run's batches so a resumed run preserves earlier batches.
        appended_rows = append_weather_data(
            weather_df_2016_2024,
            RAW_DATA_DIR / "weather_df_api_2016_2024.csv",
            lat_long_df,
        )
        print(f"Appended {appended_rows} new weather records for 2016-2024.")
        #delete the tmp district_weather_daily.csv file if it exists
        tmp_weather_file = Path("./data/district_weather_daily.csv")
        if tmp_weather_file.exists():
            tmp_weather_file.unlink()
    
    if start_batch_two != -1:
        # Fetch climate model data for each district for 2027.
        weather_df_2027 = get_climate_data(
            lat_long_df,
            "2027-01-01",
            "2027-12-30",
            start_batch=start_batch_two,
            climate_models=[
                #"CMCC_CM2_VHR4",
                #"FGOALS_f3_H",
                #"HiRAM_SIT_HR",
                "MRI_AGCM3_2_S",
                #"EC_Earth3P_HR",
                #"MPI_ESM1_2_XR",
                #"NICAM16_8S",
            ],
        )
        # Append this run's batches while avoiding duplicate district/date rows.
        appended_rows = append_weather_data(
            weather_df_2027,
            RAW_DATA_DIR / "weather_df_api_2027.csv",
            lat_long_df,
        )
        print(f"Appended {appended_rows} new climate records for 2027.")
        #delete the tmp district_weather_daily.csv file if it exists
        tmp_weather_file = Path("./data/district_weather_daily.csv")
        if tmp_weather_file.exists():
            tmp_weather_file.unlink()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch daily climate data by district.")
    parser.add_argument(
        "--start-batch-one",
        type=int,
        default=1,
        help="1-based batch number to start from (default: 1) for data from 2016-01-01 to 2024-12-31",
    )
    parser.add_argument(
        "--start-batch-two",
        type=int,
        default=1,
        help="1-based batch number to start from (default: 1) for data from 2027-01-01 to 2028-01-01",
    )
    args = parser.parse_args()
    main(start_batch_one=args.start_batch_one, start_batch_two=args.start_batch_two)
