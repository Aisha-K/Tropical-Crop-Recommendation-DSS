"""Load and summarize the raw Malaysian crop datasets.

Run from any working directory with:
    python src/data_processing.py
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
# FAMA annual averages written by fetch_price_data.py
ANNUAL_PRICE_NAME = "commodity_prices_2026_annual_average"
DATA_FILES = {
    "ecocrop": (RAW_DATA_DIR / "EcoCrop_DB.csv", None),
    "district_crop_area": (RAW_DATA_DIR / "crops_district_area.csv", "planted_area"),
    "district_crop_production": (RAW_DATA_DIR / "crops_district_production.csv", "production"),
    "weather_df_api_2016_2024": (RAW_DATA_DIR / "weather_df_api_2016_2024.csv", None),
    #"weather_df_api_2027": (RAW_DATA_DIR / "weather_df_api_2027.csv", None),
    "soil_district_data": (RAW_DATA_DIR / "soil_data.csv", None)
}

# EcoCrop columns kept in ecocrop_matched_cleaned.csv: the suitability rules
# (ecocrop_rules.score_crop), the app and catalogue (CAT, ScientificName) and
# the price-matching aliases (COMNAME).
ECOCROP_MATCHED_COLUMNS = [
    "crop_species", "crop_type", "ScientificName", "COMNAME", "CAT",
    "TOPMN", "TOPMX", "TMIN", "TMAX",
    "ROPMN", "ROPMX", "RMIN", "RMAX",
    "PHOPMN", "PHOPMX", "PHMIN", "PHMAX",
    "FER", "FERR", "SAL", "SALR",
]
# EcoCrop columns kept in yield_with_climate_cleaned.csv: the engineered
# features in feature.load_yield_data_features and the DNN inputs.
YIELD_ECOCROP_COLUMNS = ["TOPMN", "TOPMX", "TMIN", "TMAX", "ROPMN", "ROPMX", "PHOPMN", "PHOPMX"]

# Cut-offs splitting each soil variable into 0 = low, 1 = medium, 2 = high.
# They are rounded values near the terciles of the 155 Malaysian districts, not
# agronomic classes, and use the units of soil_data.csv (SoilGrids units:
# soc dg/kg, cec mmol(c)/kg, nitrogen cg/kg, clay g/kg).
SOIL_BIN_EDGES = {
    "soc": (550, 800),
    "cec": (145, 180),
    "nitrogen": (255, 310),
    "clay": (380, 400),
}

LOOKUP_TABLES = {
    "item_lookup": (RAW_DATA_DIR / "lookup_item.csv", None),
    "premise_lookup": (RAW_DATA_DIR / "lookup_premise.csv", None),
}

def summarize_dataset(name: str, df: pd.DataFrame, descr_summary=False) -> None:
    """Print dataset dimensions, descriptive statistics, and per-column counts."""
    print(f"\n{'=' * 80}\n{name}\n{'=' * 80}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")

    column_summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_missing": df.count(),
            "missing": df.isna().sum(),
            "num_0s": df.eq(0).sum(),
            "unique_values": df.nunique(dropna=True),
        }
    )
    
    print("\nColumn summary:")
    print(column_summary.to_string())

    if descr_summary:
        print("\nDescriptive statistics (all columns):")
        print(df.describe(include="all").to_string())

    duplicate_count = df.duplicated().sum()
    
    print(f"Duplicate rows: {duplicate_count:,}")

    #print all duplicate rows
    # if duplicate_count:
    #     print("\nDuplicate rows:")
    #     print(df[df.duplicated(keep=False)].to_string(index=False))

def list_crop_values(name: str, df: pd.DataFrame) -> None:
    print("\nValue counts for each column:")
    for column in df.columns:
        if column.startswith("crop"):
            print(f"\n{column} ({df[column].nunique(dropna=False):,} values):")
            print(df[column].value_counts(dropna=False).to_string())



def get_annual_climate_averages(climate_df: pd.DataFrame, index: int) -> pd.DataFrame:
    """Aggregate annual climate means and precipitation-threshold day counts."""
    climate_df = climate_df.copy()
    climate_df["year"] = pd.to_datetime(climate_df["date"]).dt.year
    daily_rainfall = pd.to_numeric(climate_df["rain_sum"], errors="coerce")
    climate_df["rain_days"] = daily_rainfall.ge(5).fillna(False).astype(int)
    climate_df["heavy_rain_days"] = daily_rainfall.ge(50).fillna(False).astype(int)
    climate_df["xtrm_rain_days"] = daily_rainfall.ge(100).fillna(False).astype(int)
    annual_averages = climate_df.groupby(["district", "year"], as_index=False).agg({
        "temperature_2m_max": "mean",
        "temperature_2m_min": "mean",
        "rain_sum": "mean",
        "et0_fao_evapotranspiration": "mean",
        "shortwave_radiation_sum": "mean",
        "rain_days": "sum",
        "heavy_rain_days": "sum",
        "xtrm_rain_days": "sum",
    })

    climate_df["date"] = pd.to_datetime(climate_df["date"])
    climate_df["month"] = climate_df["date"].dt.month

    # Sum rainfall for each district, year and month
    monthly_rainfall_sum = climate_df.groupby(
        ["district", "year", "month"],
        as_index=False
    )["rain_sum"].sum()

    # Pivot: one column per month, one row per district-year
    monthly_rainfall_sum = monthly_rainfall_sum.pivot_table(
        index=["district", "year"],
        columns="month",
        values="rain_sum",
        aggfunc="sum"
    ).reset_index()

    # Rename month columns
    monthly_rainfall_sum.columns.name = None

    # Join with annual_averages
    annual_averages = annual_averages.merge(
        monthly_rainfall_sum,
        on=["district", "year"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_monthly")
    )
    # Rename columns for clarity
    annual_averages.rename(columns={
        "temperature_2m_max": "avg_temp_max",
        "temperature_2m_min": "avg_temp_min",
        "rain_sum": "rainfall_mean",
    }, inplace=True)

    return annual_averages


def add_rainfall_differences(df: pd.DataFrame, annual_rainfall) -> pd.DataFrame:
    """Add the distance of annual rainfall (mm) from each crop's optimal range.

    Same sign convention as diff_from_mintmp and diff_from_maxtmp: both values
    are positive inside the optimal range. A negative diff_from_min_rain means
    too dry and a negative diff_from_max_rain means too wet.
    """
    df = df.copy()
    df["diff_from_min_rain"] = annual_rainfall - df["ROPMN"]
    df["diff_from_max_rain"] = df["ROPMX"] - annual_rainfall
    return df


def add_soil_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Add soc_bin, cec_bin, nitrogen_bin and clay_bin (0 low, 1 medium, 2 high)."""
    df = df.copy()
    for column, edges in SOIL_BIN_EDGES.items():
        # a value equal to a cut-off goes in the higher bin; missing stays missing
        df[f"{column}_bin"] = pd.cut(
            df[column], bins=[-np.inf, *edges, np.inf], right=False, labels=False
        )
    return df


def get_price_data() -> pd.DataFrame:
    #read the processed price data
    price_df = pd.read_csv(RAW_DATA_DIR / "commodity_prices_final.csv")

    #reduce shopee prices by 30% (account for retail vs wholesale)
    price_df.loc[price_df["price_source"] == "shopee", "price_myr_per_kg"] *= 0.6

    #only return necessary columns
    price_df = price_df[["crop_species", "price_myr_per_kg", "price_source"]]

    return price_df

def get_annual_price_data(yield_df: pd.DataFrame) -> pd.DataFrame:
    """Read the FAMA annual averages, keeping only crops in the final yield data.

    ``yield_df`` is the yield data after EcoCrop matching and cleaning, so every
    crop kept here has both EcoCrop requirements and yield records.
    fetch_price_data.py filters on all OpenDOSM crop names, which includes crops
    with no EcoCrop match.
    """
    price_df = pd.read_csv(CLEANED_DATA_DIR / f"{ANNUAL_PRICE_NAME}.csv")
    keep = price_df["crop_species"].isin(yield_df["crop_species"])
    print(f"Removed {(~keep).sum()} FAMA crops without EcoCrop/yield data: "
          f"{sorted(price_df.loc[~keep, 'crop_species'])}")
    return price_df[keep].reset_index(drop=True)

def match_ecocrop_to_crops(ecocrop_df: pd.DataFrame, crop_type_counts: pd.DataFrame) -> pd.DataFrame:
    """Left-join crop counts to EcoCrop rows matched through COMNAME."""
    
    if "COMNAME" not in ecocrop_df.columns:
        raise ValueError("The EcoCrop data must contain a COMNAME column.")

    def normalize_name(value: object) -> str:
        return str(value).strip().casefold().replace("_", " ")

    # certain names form the malaysian data were in malay and unable to find matches in ecocrop
    # those are being manually edited
        
    map_malay_crops = {'cekur': 'ginger' , 
                    "misai_kucing":"cat's whiskers",
                    'fragrant_lemon_grass': 'lemon_grass',
                    'dokong': 'Lansium aqueum (Jack) Jacks',
                    'yellow_sugar_cane': 'sugarcane',
                    'cempedak': 'jackfruit',
                    'starfruit': 'star fruit', # Averrhoa carambola
                    'lime': 'key lime', # limau nipis, Citrus aurantifolia
                    'calamondin_lime': 'calamondin', # limau kasturi, see proper_match
                    'mustard': 'mustard greens', # sawi, Brassica juncea (not black mustard)
                    }

    normalized_aliases = {
        normalize_name(source): normalize_name(target)
        for source, target in map_malay_crops.items()
    }

    crop_counts = crop_type_counts.copy()
    crop_counts["_match_name"] = crop_counts["crop_species"].map(
        lambda value: (
            normalized_aliases.get(normalize_name(value), normalize_name(value))
            if pd.notna(value)
            else None
        )    
        )

    eco_rows = ecocrop_df.reset_index(drop=True).copy()
    eco_rows["__eco_row_id"] = eco_rows.index
    eco_rows["_match_name"] = eco_rows["COMNAME"].fillna("").map(
        lambda common_names: list(
            {
                normalize_name(token)
                for token in str(common_names).split(",")
                if token.strip()
            }
        )
    )
    eco_matches = eco_rows.explode("_match_name").drop_duplicates(
        subset=["__eco_row_id", "_match_name"]
    )


    joined = crop_counts.merge(
        eco_matches,
        on="_match_name",
        how="left",
        sort=False,
        suffixes=("", "_ecocrop"),
    )

    #  a specific scientific name for crop names whose EcoCrop common
    # names can refer to multiple records.
    proper_match = {
        "banana": ["Musa sp."],  # pisang
        "lemon_grass": ["Cymbopogon citratus"],  # serai
        "fragrant_lemon_grass":["Cymbopogon excavatus"],
        "pomelo": ["Citrus grandis"],
        #"yam": ["Dioscorea alata", "Dioscorea esculenta"], #grown on small scale, probably meant keladi
        "coffee": ["Coffea liberica"], #multiple species grown in malaysia, choose one
        "roselle": ["Hibiscus sabdariffa var. sabdariffa"],  # probably
        "groundnuts": ["Arachis hypogaea"], 
        #"petai":["Parkia speciosa"],
        "salak":["Salacca zalacca"],
        "bitter_gourd":["Momordica charantia"],
        "pumpkin":["Cucurbita moschata"],
        "radish":["Raphanus sativus"],
        "chinese_cabbage":["Brassica chinensis"],
        "celery":["Apium graveolens var. dulce"],
        "calamondin_lime":["Citrofortunella x microcarpa"], # limau kasturi

    }
   
   # remove rows from joined that have more than one match and are not in the proper_match dictionary
    for key, values in proper_match.items():
        joined = joined[
            ~(
                (joined["crop_species"] == key)
                & (~joined["ScientificName"].isin(values))
            )
        ]

    #manually join yam to "Colocasia esculenta" from eco crop, as it is referred to as keladi/yam in malaysia
    keladi_row = ecocrop_df[ecocrop_df["ScientificName"] == "Colocasia esculenta"]
    #special processing for keladi yam
    joined = pd.concat([joined, keladi_row.assign(crop_species="yam", crop_type="cash_crops", count = 67)], ignore_index=True)
    joined = joined.loc[joined["EcoPortCode"] != 5387] #remove other yam
    joined = joined.loc[joined["EcoPortCode"] != 400] #remove other yam

    # #add data for crops that are missing from the ecocrop data (~16)
    # #read in file and merge to the joined dataframe
    # missing_crops_path = RAW_DATA_DIR / "ecocrop_missing_requirements.xlsx"
    # missing_crops_df = pd.read_excel(missing_crops_path)
    # # Set crop_type as index for updating
    # missing_crops_df = missing_crops_df.set_index("crop_species")

    # # Update existing columns only where joined has missing values
    # joined = joined.set_index("crop_species")
    # joined.update(missing_crops_df)

    joined = joined.reset_index()

    return joined.drop(columns=["_match_name", "__eco_row_id"])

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


def remove_rows(df):
    #remove yield more than 600 tonnes/hectare, probably an input error
    if 'yield' in df.columns:
        #get length of rows to be removed
        rows_removed = len(df[df['yield']>=600])
        print(f"Removed {rows_removed} rows with yield >= 600 tonnes/hectare")
        df = df[df['yield']<600]


    df = df[df['crop_species']!="kelulut_bee"] #bees are not a plant
    df = df[df['crop_species']!="mushroom"] #unsure which species
    df = df[df['crop_species']!="basil"] #unsure which species
    df = df[df['crop_species']!="henna"] # predicted yield xtremely unreasonable
    
    #low R2, test removing these crops from the dataset
    #df = df[df['crop_species']!="nutmeg"]
    #df = df[df['crop_species']!="great_moringa"]
    #df = df[df['crop_species']!="areca_nut"]
    
    columns_to_check = [
		"crop_species", "crop_type", "district","state",
        'avg_temp_max',
        'avg_temp_min',
        "rainfall_mean",
        'et0_fao_evapotranspiration',
        'shortwave_radiation_sum',
        "pH",
        "soc",
        "cec",
        "nitrogen",
        "clay",
	]

    if 'district' in df.columns:
	#print the districts that have been dropped due to missing values in the required columns
        districts_before_drop = df["district"].unique()
        before_drop = len(df)
        print(f"lenght before dropping rows with nan {before_drop}")
        df = (
            df  
            .replace([np.inf, -np.inf], np.nan)
            .dropna(subset=columns_to_check)
        )
        after_drop = len(df)
        print(f"lenght after dropping rows with nan is {after_drop}")

        #districts after
        districts_after_drop = df["district"].unique()
        dropped_districts = set(districts_before_drop) - set(districts_after_drop)
        print(f"Dropped districts due to missing values in required columns: {dropped_districts}")

        if before_drop-after_drop > len(df)*0.1:
            print(f"Warning: Dropped {before_drop-after_drop} rows ({(before_drop-after_drop)/len(df)*100:.2f}%) due to missing values in required columns. CHECK FETCHED DATASETS.")

        df = remove_yield_outliers_by_species(
                df, yield_col="yield", crop_col="crop_species",
                iqr_multiplier=5, min_group_size=4,
            )
        print(f"After removing extreme yield outliers, {len(df)} rows remain.")

    #remove rows where area is less than 0.1 ha, unsure of quality
    if 'planted_area' in df.columns:
        small_area = df['planted_area'] < 0.1
        print(f"Removed {small_area.sum()} rows with planted area < 0.1 ha.")
        df = df[~small_area]

    return df

#--------------------------------- MAIN

def main() -> None:
    
    ###----- Read each raw CSV with pandas and print its summary
    dataframes = []
    for name, (file_path, measurement_column) in DATA_FILES.items():
        print("Reading dataset:", name)
        if not file_path.is_file():
            raise FileNotFoundError(f"Expected data file was not found: {file_path}")

        if name == 'ecocrop':
            data = pd.read_csv( file_path, encoding="cp1252", engine="python")
        else:
            data = pd.read_csv(file_path)
        
        summarize_dataset(name, data)
        #list_crop_values(name, data) #list each unique crop name

        # DATA CLEANING
        # Remove exact duplicate rows
        duplicate_rows = data.duplicated().sum()
        data = data.drop_duplicates()
        print(f"Removed {duplicate_rows:,} duplicate rows.")

        #drop rows with 0 in specific columns (ex: production, planted area , price)
        if  measurement_column:
            zero_rows = data[measurement_column].eq(0).sum()
            data = data.loc[data[measurement_column].ne(0)].copy()
            print(f"Removed {zero_rows:,} zero rows.")

        #summarize stats for cleaned files
        #summarize_dataset(name, data)

        dataframes.append((name, data)) # store dataset name and dataframe

    print( len(dataframes))

    ##----- District yield data 
    # Aggregate measurements to one row per shared crop, year, and district key.
    merge_keys = ["date", "state", "district", "crop_species", "crop_type"]
    print(len(dataframes[1][1]), len(dataframes[2][1]))
    area_by_key = dataframes[1][1].groupby(
        merge_keys, as_index=False, sort=False, dropna=False
    )["planted_area"].sum()

    production_by_key = dataframes[2][1].groupby(
        merge_keys, as_index=False, sort=False, dropna=False
    )["production"].sum()
    print(len(dataframes[1][1]), len(dataframes[2][1]))

    #join yield datasets
    new_yield_df = area_by_key.merge(production_by_key,
                                       on = merge_keys,
                                       how = 'inner',
                                       validate="one_to_one" )

    print(f"Rows after merging area and production datasets: {len(new_yield_df):,}"
          )
    
    new_yield_df['yield'] = new_yield_df['production'] / new_yield_df['planted_area']
    summarize_dataset("Merged dataset", new_yield_df)

    #output list of included crop types
    crop_type_counts = (
        new_yield_df[["crop_species","crop_type"]]
        .value_counts(dropna=False)
        .reset_index(name="count")
    )
    dataframes.append(("Crop types", crop_type_counts))

    ##----- Price data
    matched_price_df = get_price_data()
    summarize_dataset("Price data", matched_price_df)
    dataframes.append(("price", matched_price_df))


    ##----- Ecocrop data
    # match EcoCrop rows to crop types from the district data
    ecocrop_df_new = match_ecocrop_to_crops(dataframes[0][1], crop_type_counts)
    #drop rows with low counts
    ecocrop_df_new = ecocrop_df_new[ecocrop_df_new['count'] > 9]
    ecocrop_df_new = remove_rows(ecocrop_df_new)
    ecocrop_df_unmatched = ecocrop_df_new[ecocrop_df_new["ScientificName"].isna()].copy()
    ecocrop_df_new = ecocrop_df_new.loc[
        ecocrop_df_new["ScientificName"].notna(), ECOCROP_MATCHED_COLUMNS
    ].copy()
    dataframes.append(("ecocrop_matched", ecocrop_df_new))
    dataframes.append(("unmatched_in_ecocrop", ecocrop_df_unmatched))

    ##----- Climate data

    # Aggregate annual weather data; the yield merge below selects its matching year.
    name, climate_df = dataframes[3]
    dataframes[3] = (
        name,
        get_annual_climate_averages(climate_df, 3),
    )

    ##----- Yield df merging

    # join climate data to yield dataset
    new_yield_df['year'] = pd.to_datetime(new_yield_df['date']).dt.year

    print(f"Rows after adding year column to yield dataset: {len(new_yield_df):,}")
    new_yield_df = new_yield_df.merge(
        dataframes[3][1],
        on=["district", "year"],
        how="left",
        sort=False,
        validate="many_to_one",
    )
    print(f"Rows after merging yield and climate datasets: {len(new_yield_df):,}")


    #join with soil data
    new_yield_df = new_yield_df.merge(
        dataframes[4][1],
        on = "district",
        how = 'left',
        sort = False,
        validate = "many_to_one"
    )
    print(f"Rows after merging yield and soil datasets: {len(new_yield_df):,}")

    #add latitude and longitude columns based on district
    district_lookup_df = pd.read_csv(CLEANED_DATA_DIR / "district_lat_long_cleaned.csv")
    new_yield_df = new_yield_df.merge(
        district_lookup_df[["district", "latitude", "longitude"]],
        on = "district",
        how = 'left',
        sort = False,
        validate = "many_to_one"
    )

    dataframes.append(("total_yield_", new_yield_df))

    print(f"Rows before merging : {len(new_yield_df):,}")
    #join ecocrop suitability data
    new_yield_df =  new_yield_df.merge(
        ecocrop_df_new[["crop_species"] + YIELD_ECOCROP_COLUMNS],
        on = "crop_species",
        how = 'inner',
        sort  = False,
        validate = 'many_to_one'
    )
    print(f"Rows after merging yield and ecocrop datasets: {len(new_yield_df):,}")

    #remove certain rows
    new_yield_df = remove_rows(new_yield_df)

    # annual rainfall is the sum of the 12 monthly totals
    annual_rainfall = new_yield_df[list(range(1, 13))].sum(axis=1, min_count=12)
    new_yield_df = add_rainfall_differences(new_yield_df, annual_rainfall)
    new_yield_df = add_soil_bins(new_yield_df)
    
    summarize_dataset("Yield with climate and soil data", new_yield_df)
    dataframes.append(("yield_with_climate", new_yield_df))

    # FAMA prices used for revenue, limited to crops the DSS can score and predict
    dataframes.append((ANNUAL_PRICE_NAME, get_annual_price_data(new_yield_df)))

    ###----- OUTPUT final files
    for name, data in dataframes:
        output_path = CLEANED_DATA_DIR / f"{name}_cleaned.csv"
        data.to_csv(output_path, index=False)
        print(f"Saved {name} to: {output_path}")

    print(f"Cleaned data saved to: {CLEANED_DATA_DIR}")


if __name__ == "__main__":
    main()
