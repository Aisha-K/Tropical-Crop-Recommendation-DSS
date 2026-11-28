"""Load and summarize the raw Malaysian crop datasets.

Run from any working directory with:
    python src/data_processing.py
"""

import json
from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DATA_FILES = {
    "ecocrop": (RAW_DATA_DIR / "EcoCrop_DB.csv", None),
    "district_crop_area": (RAW_DATA_DIR / "crops_district_area.csv", "planted_area"),
    "district_crop_production": (RAW_DATA_DIR / "crops_district_production.csv", "production"),
    "weather_df_api_2017": (RAW_DATA_DIR / "weather_df_api_2017.csv", None),
    "weather_df_api_2021_2026": (RAW_DATA_DIR / "weather_df_api_2021_2026.csv", None),
    "soil_district_data": (RAW_DATA_DIR / "soil_data.csv", None)
}

LOOKUP_TABLES = {
    "item_lookup": (RAW_DATA_DIR / "lookup_item.csv", None),
    "premise_lookup": (RAW_DATA_DIR / "lookup_premise.csv", None),
}

def summarize_dataset(name: str, df: pd.DataFrame) -> None:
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
    """Aggregate daily climate data to annual averages per district."""
    climate_df["year"] = pd.to_datetime(climate_df["date"]).dt.year

    if(index == 3): #2017 data for yield
        annual_averages = climate_df.groupby(["district"], as_index=False).agg({
            "temperature_2m_max": "mean",
            "temperature_2m_min": "mean",
            "temperature_2m_mean": 'mean',
            #"et0_fao_evapotranspiration": "mean",
            #"sunshine_duration": "mean",
            #"precipitation_hours": "mean",
            #"shortwave_radiation_sum": "mean",
            "rain_sum": "sum"
        })
        annual_averages['year'] = pd.to_datetime(["2017"]*len(annual_averages)).year
    else:
        annual_averages = climate_df.groupby(["district", "year"], as_index=False).agg({
            "temperature_2m_max": "mean",
            "temperature_2m_min": "mean",
            "rain_sum": "sum"
        })

    # Rename columns for clarity
    annual_averages.rename(columns={
        "temperature_2m_max": "avg_temp_max",
        "temperature_2m_min": "avg_temp_min",
        "rain_sum": "total_rainfall"
    }, inplace=True)

    return annual_averages


def get_price_data() -> pd.DataFrame:
    #read the processed price data and appendment file
    harga_df = pd.read_csv(CLEANED_DATA_DIR / "commodity_prices_2026_annual_average.csv")
    appendment_df = pd.read_excel(RAW_DATA_DIR / "malaysian_crop_wholesale_prices_researched.xlsx")
    
    #reduce shopee prices by 30% (account for retail vs wholesale)
    appendment_df["price"] = appendment_df[appendment_df["source"] == "shopee"]["price"] * 0.7

    #only retain necessary columns
    harga_df = harga_df[['commodity_english', 'annual_average_price']]
    harga_df['source'] = "FAMA table"
    harga_df['price'] = harga_df['annual_average_price']

    #get rid of duplicates in harga table
    #TODO

    appendment_df = appendment_df[['commodity_english', 'price', 'source']]

    #attatch dfs together
    matched_price_df = pd.concat([harga_df, appendment_df], ignore_index=True)

    return matched_price_df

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
                    'fragrant_lemon_grass': 'lemon grass',
                    'dokong': 'Lansium aqueum (Jack) Jacks',
                    'yellow_sugar_cane': 'sugarcane',
                    'cempedak': 'jackfruit',
                    }

    normalized_aliases = {
        normalize_name(source): normalize_name(target)
        for source, target in map_malay_crops.items()
    }

    crop_counts = crop_type_counts.copy()
    crop_counts["_match_name"] = crop_counts["crop_type"].map(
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
        "pomelo": ["Citrus grandis"],
        #"yam": ["Dioscorea alata", "Dioscorea esculenta"], #grown on small scale, probably meant keladi
        #"coffee": #multiple species grown in malaysia
        "roselle": ["Hibiscus sabdariffa var. sabdariffa"],  # probably
        "groundnuts": ["Arachis hypogaea"], 
    }
   
   # remove rows from joined that have more than one match and are not in the proper_match dictionary
    for key, values in proper_match.items():
        joined = joined[
            ~(
                (joined["crop_type"] == key)
                & (~joined["ScientificName"].isin(values))
            )
        ]

    #manually join yam to "Colocasia esculenta" from eco crop, as it is referred to as keladi/yam in malaysia
    keladi_row = ecocrop_df[ecocrop_df["ScientificName"] == "Colocasia esculenta"]
    joined = pd.concat([joined, keladi_row.assign(crop_type="yam", count = 67)], ignore_index=True)

    #get rid of some duplicates
    joined = joined.loc[joined["EcoPortCode"] != 13541] #remove one lemongrass as they have simlar requirements
    joined = joined.loc[joined["EcoPortCode"] != 750] #remove less common coffee
    joined = joined.loc[joined["EcoPortCode"] != 5387] #remove other yam
    joined = joined.loc[joined["EcoPortCode"] != 400] #remove other yam

    #add data for crops that are missing from the ecocrop data (~16)
    #read in file and merge to the joined dataframe
    missing_crops_path = RAW_DATA_DIR / "ecocrop_missing_requirements.xlsx"
    missing_crops_df = pd.read_excel(missing_crops_path)
    # Set crop_type as index for updating
    missing_crops_df = missing_crops_df.set_index("crop_type")

    # Update existing columns only where joined has missing values
    joined = joined.set_index("crop_type")
    joined.update(missing_crops_df)

    joined = joined.reset_index()

    return joined.drop(columns=["_match_name", "__eco_row_id"])

def remove_rows(df):
    #remove yield more than 600 tonnes/hectare, probably an input error
    if 'yield' in df.columns:
        df = df[df['yield']<600]
    # remove bees, mushrooms (too vague), and swamp willow weed from the yield dataset
    df = df[df['crop_species']!="kelulut_bee"]
    df = df[df['crop_species']!="mushroom"]
    df = df[df['crop_species']!="swamp_willow_weed"]

    return df

#--------------------------------- MAIN

def main() -> None:
    
    ###----- Read each raw CSV with pandas and print its summary
    dataframes = []
    for name, (file_path, measurement_column) in DATA_FILES.items():

        if not file_path.is_file():
            raise FileNotFoundError(f"Expected data file was not found: {file_path}")

        if name == 'ecocrop':
            data = pd.read_csv( file_path, encoding="cp1252", engine="python")
        else:
            data = pd.read_csv(file_path)
        
        #summarize_dataset(name, data)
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
    # Aggregate measurements to one row per shared crop and district key.
    merge_keys = ["date", "state", "district", "crop_species", "crop_type"]
    area_by_key = dataframes[1][1].groupby(
        merge_keys, as_index=False, sort=False, dropna=False
    )["planted_area"].sum()
    production_by_key = dataframes[2][1].groupby(
        merge_keys, as_index=False, sort=False, dropna=False
    )["production"].sum()

    #join yield datasets
    new_yield_df = area_by_key.merge(production_by_key,
                                       on = merge_keys,
                                       how = 'inner',
                                       validate="one_to_one" )

    new_yield_df['yield'] = new_yield_df['production'] / new_yield_df['planted_area']
    summarize_dataset("Merged dataset", new_yield_df)

    #output list of included crop types
    crop_type_counts = (
        new_yield_df["crop_species"]
        .value_counts(dropna=False)
        .rename_axis("crop_type")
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
    ecocrop_df_new = ecocrop_df_new[ecocrop_df_new['count'] > 4]
    ecocrop_df_new = ecocrop_df_new.rename(columns={'crop_type':'crop_species'})
    ecocrop_df_new = remove_rows(ecocrop_df_new)
    dataframes.append(("ecocrop_matched", ecocrop_df_new))

    ##----- Climate data

    # process 2017 data for yield part, and recent years for ecocrop suitability
    for index in (3, 4):
        name, climate_df = dataframes[index]
        dataframes[index] = (
            name,
            get_annual_climate_averages(climate_df, index),
        )

    ##----- Yield df merging
    #remove certain rows
    new_yield_df = remove_rows(new_yield_df)

    # join 2017 data to yield dataset
    new_yield_df['year'] = pd.to_datetime(new_yield_df['date']).dt.year
    
    yield_with_climate_df = new_yield_df.merge(
        dataframes[3][1],
        on=["district", "year"],
        how="left",
        sort=False,
        validate="many_to_one",
    )

    #join ecocrop suitability data
    yield_with_climate_df =  yield_with_climate_df.merge(ecocrop_df_new,
        on = "crop_species",
        how = 'inner',
        sort  = False,
        validate = 'many_to_one'
    )

    #join with soil data
    yield_with_climate_df = yield_with_climate_df.merge(
        dataframes[5][1],
        on = "district",
        how = 'left',
        sort = False,
        validate = "many_to_one"
    )

    dataframes.append(("yield_with_climate", yield_with_climate_df))

    ###----- OUTPUT final files
    for name, data in dataframes:
        output_path = CLEANED_DATA_DIR / f"{name}_cleaned.csv"
        data.to_csv(output_path, index=False)
        print(f"Saved {name} to: {output_path}")

    print(f"Cleaned data saved to: {CLEANED_DATA_DIR}")


if __name__ == "__main__":
    main()
