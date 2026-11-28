"""Load, translate, and average FAMA's 2026 commodity prices.

Run from any working directory with::

    python src/fetch_price_data_orig.py
"""

from pathlib import Path
import re

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PRICE_PATH = PROJECT_ROOT / "data" / "raw" / "DATA HARGA KOMODITI PILIHAN.xls"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CROP_TYPES_PATH = PROCESSED_DATA_DIR / "Crop types_cleaned.csv"
OUTPUT_PATH = PROCESSED_DATA_DIR / "commodity_prices_2026_annual_average.csv"

PRODUCE_TRANSLATIONS = {
    "bayam": "spinach",
    "cili hijau": "green chili",
    "cili merah kulai / kulai hibrid": "Kulai red chili",
    "cili merah minyak": "red chili",
    "daun sup (tanah tinggi)": "highland celery leaves",
    "kacang bendi": "okra",
    "kacang buncis": "green beans",
    "kacang panjang hijau": "green yardlong beans",
    "kailan": "Chinese kale",
    "kangkung": "water spinach",
    "kubis bulat (tanah tinggi)": "highland round cabbage",
    "labu manis": "pumpkin",
    "limau kasturi": "calamansi",
    "limau nipis": "lime",
    "lobak merah": "carrot",
    "salad bulat": "round lettuce",
    "sawi hijau (tanah rendah)": "lowland mustard greens",
    "terung bulat": "round eggplant",
    "terung panjang / peparu (tanah rendah)": "lowland long eggplant",
    "timun hijau": "green cucumber",
    "tomato": "tomato",
    "peria": "bitter gourd",
    "petola": "angled luffa",
    "sawi putih": "napa cabbage",
    "sawi bunga": "flowering Chinese cabbage",
    "kacang peas": "peas",
    "jagung manis": "sweet corn",
    "kentang": "potato",
    "ubi keledek": "sweet potato",
    "ubi kayu": "cassava",
    "bawang merah": "shallot",
    "bawang besar": "onion",
    "bawang putih": "garlic",
    "cili kering": "dried chili",
    "halia": "ginger",
    "kunyit": "turmeric",
    "serai": "lemongrass",
    "daun bawang": "spring onion",
    "daun ketumbar": "coriander leaves",
    "belimbing": "starfruit",
    "buah naga": "dragon fruit",
    "betik": "papaya",
    "ciku": "sapodilla",
    "durian": "durian",
    "limau bali": "pomelo",
    "limau manis": "orange",
    "jambu air": "water apple",
    "jambu batu": "guava",
    "langsat": "langsat",
    "longan": "longan",
    "mangga": "mango",
    "manggis": "mangosteen",
    "mata kucing": "longan",
    "nangka": "jackfruit",
    "nanas": "pineapple",
    "pisang": "banana",
    "pir": "pear",
    "rambutan": "rambutan",
    "salak": "snake fruit",
    "strawberi": "strawberry",
    "tembikai": "watermelon",
    "avokado": "avocado",
    "limau lemon": "lemon",
    "markisa": "passion fruit",
}

# Aliases map the Malay produce labels in the FAMA workbook to the English
# crop_type keys in data/processed/Crop types_cleaned.csv.
CROP_TYPE_ALIASES = {
    "areca_nut": ("pinang", "areca nut", "betel nut"),
    "asam_gelugor": ("asam gelugor", "asam keping"),
    "banana": ("pisang",),
    "betel_vine": ("daun sirih", "betel leaf", "betel vine"),
    "calamondin_lime": ("limau kasturi", "calamansi", "calamondin"),
    "cassava": ("ubi kayu", "cassava"),
    "cekur": ("cekur", "fingerroot"),
    "cempedak": ("cempedak",),
    "ciku": ("ciku", "sapodilla"),
    "coconut": ("kelapa", "coconut"),
    "coffee": ("coffee", "kopi"),
    "curry_tree": ("daun kari", "curry leaf", "curry leaves"),
    "dokong": ("dokong",),
    "dragon_fruit": ("buah naga", "dragon fruit", "pitaya"),
    "duku": ("duku",),
    "durian": ("durian",),
    "fragrant_lemon_grass": ("serai wangi", "fragrant lemongrass"),
    "ginger": ("halia", "ginger"),
    "greater_galangal": ("lengkuas", "greater galangal", "galangal"),
    "guava": ("jambu batu", "guava"),
    "jackfruit": ("nangka", "jackfruit"),
    "jering": ("jering",),
    "kaffir_lime": ("limau purut", "kaffir lime", "makrut lime"),
    "langsat": ("langsat", "lanzones"),
    "lemon_grass": ("serai", "lemongrass", "lemon grass"),
    "lime": ("limau nipis", "lime"),
    "mango": ("mangga", "mango"),
    "mangosteen": ("manggis", "mangosteen"),
    "misai_kucing": ("misai kucing", "cat's whiskers", "cats whiskers"),
    "pandan": ("pandan",),
    "papaya": ("betik", "papaya", "pawpaw"),
    "pegaga": ("pegaga", "gotu kola"),
    "petai": ("petai", "stink bean"),
    "pineapple": ("nanas", "pineapple"),
    "pink_cone_ginger": ("bunga kantan", "torch ginger"),
    "pomelo": ("limau bali", "pomelo", "pummelo", "pamelo"),
    "pulasan": ("pulasan",),
    "rambutan": ("rambutan",),
    "roselle": ("roselle", "asam susur"),
    "sago": ("sagu", "sago"),
    "salak": ("salak", "snake fruit"),
    "starfruit": ("belimbing", "starfruit", "carambola"),
    "sweet_corn": ("jagung manis", "sweet corn", "sweetcorn"),
    "sweet_orange": ("limau oren", "sweet orange", "orange"),
    "sweet_potato": ("keledek", "sweet potato"),
    "turmeric": ("kunyit", "turmeric"),
    "water_celery": ("pegaga air", "water celery"),
    "watermelon": ("tembikai", "watermelon"),
    "yam": ("keladi", "yam", "taro"),
    "yellow_sugar_cane": ("tebu", "sugar cane", "sugarcane"),
}


def normalize_crop_name(value: object) -> str:
    """Normalize English, Malay, and underscore-separated crop names."""
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def map_commodity_to_crop_type(commodity: object, crop_types: set[str]) -> str | None:
    """Translate a FAMA commodity label and match it to a cleaned crop_type."""
    normalized = normalize_crop_name(commodity)
    aliases = []
    for crop_type in crop_types:
        aliases.append((normalize_crop_name(crop_type), crop_type))
    for crop_type, names in CROP_TYPE_ALIASES.items():
        if crop_type in crop_types:
            aliases.extend((normalize_crop_name(name), crop_type) for name in names)
    for alias, crop_type in sorted(aliases, key=lambda pair: len(pair[0]), reverse=True):
        if alias and re.search(rf"\b{re.escape(alias)}\b", normalized):
            return crop_type
    return None


def load_2026_sheets(workbook_path: Path) -> dict[str, pd.DataFrame]:
    """Read only worksheets whose names identify them as 2026 data."""
    sheets = pd.read_excel(workbook_path, sheet_name=None, header=None, engine="xlrd")
    selected_sheets = {
        name: sheet
        for name, sheet in sheets.items()
        if "2026" in str(name).casefold()
    }
    if not selected_sheets:
        raise ValueError(f"No 2026 worksheets found in {workbook_path}")
    return selected_sheets


def find_header_row(raw_sheet: pd.DataFrame) -> int:
    """Find the table header row, which contains the commodity label."""
    for row_index, row in raw_sheet.iterrows():
        values = row.fillna("").astype(str).str.strip().str.casefold()
        if values.eq("komoditi").any():
            return int(row_index)
    raise ValueError("Could not find a 'KOMODITI' header in worksheet")


def parse_month(value: object) -> pd.Timestamp | None:
    """Convert a spreadsheet month heading such as 'Jan-26' into a date."""
    if isinstance(value, pd.Timestamp):
        parsed = value
    else:
        text = str(value).strip()
        if not text or text.casefold() == "nan":
            return None
        parsed = pd.to_datetime(text, format="%b-%y", errors="coerce")
        if pd.isna(parsed):
            parsed = pd.to_datetime(text, errors="coerce")
    if pd.isna(parsed) or parsed.year != 2026:
        return None
    return pd.Timestamp(parsed.year, parsed.month, 1)


def format_price_sheet(sheet_name: str, raw_sheet: pd.DataFrame) -> pd.DataFrame:
    """Turn one 2026 sheet's monthly wide table into tidy commodity prices."""
    header_row = find_header_row(raw_sheet)
    headers = [
        str(value).strip() if pd.notna(value) else f"unnamed_{index}"
        for index, value in enumerate(raw_sheet.iloc[header_row].tolist())
    ]
    table = raw_sheet.iloc[header_row + 1 :].copy()
    table.columns = headers
    table = table.dropna(how="all")

    normalized_columns = {
        re.sub(r"\s+", " ", str(column)).strip().casefold(): column
        for column in table.columns
    }
    commodity_column = normalized_columns.get("komoditi")
    grade_column = normalized_columns.get("gred")
    unit_column = normalized_columns.get("unit")
    if commodity_column is None:
        raise ValueError(f"Missing 'KOMODITI' column in worksheet {sheet_name!r}")

    month_columns = {
        column: parse_month(column)
        for column in table.columns
        if parse_month(column) is not None
    }
    if not month_columns:
        raise ValueError(f"No 2026 month columns found in worksheet {sheet_name!r}")

    id_columns = [commodity_column]
    if grade_column is not None:
        id_columns.append(grade_column)
    if unit_column is not None:
        id_columns.append(unit_column)

    table = table[table[commodity_column].notna()].copy()
    table[commodity_column] = table[commodity_column].astype(str).str.strip()
    table = table[table[commodity_column].ne("")]
    tidy = table.melt(
        id_vars=id_columns,
        value_vars=list(month_columns),
        var_name="month_heading",
        value_name="price",
    )
    tidy["month"] = tidy["month_heading"].map(month_columns)
    tidy["price"] = pd.to_numeric(tidy["price"], errors="coerce")
    tidy = tidy.dropna(subset=["price"])

    rename_columns = {
        commodity_column: "commodity",
        grade_column: "grade",
        unit_column: "unit",
    }
    tidy = tidy.rename(columns={key: value for key, value in rename_columns.items() if key})
    tidy["category"] = str(sheet_name).rsplit(" ", 1)[0].strip()
    tidy = tidy.drop(columns="month_heading")
    return tidy[["category", "commodity", "grade", "unit", "month", "price"]]


def build_2026_price_dataframe(workbook_path: Path) -> pd.DataFrame:
    """Read and combine all 2026 commodity worksheets into one tidy dataframe."""
    frames = [
        format_price_sheet(sheet_name, raw_sheet)
        for sheet_name, raw_sheet in load_2026_sheets(workbook_path).items()
    ]
    return pd.concat(frames, ignore_index=True)


def load_crop_types(crop_types_path: Path) -> set[str]:
    """Load canonical crop_type values from the cleaned crop count file."""
    crop_type_df = pd.read_csv(crop_types_path)
    if "crop_type" not in crop_type_df.columns:
        raise ValueError(f"Expected a 'crop_type' column in {crop_types_path}")
    return set(crop_type_df["crop_type"].dropna().astype(str).str.strip())


def translate_produce_names(
    price_data: pd.DataFrame, crop_types: set[str]
) -> pd.DataFrame:
    """Translate workbook produce labels and match them to cleaned crop types."""
    translated = price_data.copy()
    translated["commodity_english"] = translated["commodity"].map(
        lambda value: PRODUCE_TRANSLATIONS.get(normalize_crop_name(value))
    )
    translated["commodity_english"] = translated["commodity_english"].fillna(
        translated["commodity"]
    )
    translated["crop_type"] = translated["commodity"].map(
        lambda value: map_commodity_to_crop_type(value, crop_types)
    )
    translated.loc[translated["crop_type"].notna(), "commodity_english"] = translated.loc[
        translated["crop_type"].notna(), "crop_type"
    ].str.replace("_", " ", regex=False)
    return translated


def filter_price_data_to_crop_types(
    price_data: pd.DataFrame, crop_types: set[str]
) -> pd.DataFrame:
    """Keep matching crop types with prices reported per kilogram only."""
    kg_prices = price_data[
        price_data["crop_type"].isin(crop_types)
        & price_data["unit"].astype(str).str.strip().str.casefold().eq("kg")
    ].copy()
    kg_prices["unit"] = "KG"
    return kg_prices


def calculate_annual_average(price_data: pd.DataFrame) -> pd.DataFrame:
    """Average duplicate crop prices per month, then average across months."""
    monthly_averages = (
        price_data.groupby(["crop_type", "unit", "month"], as_index=False)
        .agg(
            monthly_average_price=("price", "mean"),
        )
    )
    annual_averages = (
        monthly_averages.groupby(["crop_type", "unit"], as_index=False)
        .agg(
            annual_average_price=("monthly_average_price", "mean"),
            months_included=("month", "nunique"),
        )
    )
    source_details = (
        price_data.groupby(["crop_type", "unit"], as_index=False)
        .agg(
            source_names=("commodity", lambda names: "; ".join(sorted(names.unique()))),
            categories=("category", lambda categories: "; ".join(sorted(categories.unique()))),
        )
    )
    return (
        annual_averages.merge(source_details, on=["crop_type", "unit"], how="left")
        .assign(commodity_english=lambda frame: frame["crop_type"].str.replace("_", " ", regex=False))
        .sort_values("crop_type")
        .reset_index(drop=True)
    )


def save_price_dataframe(price_data: pd.DataFrame, output_path: Path) -> None:
    """Save formatted prices as CSV, creating the output directory if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    price_data.to_csv(output_path, index=False)


def main() -> None:
    crop_types = load_crop_types(CROP_TYPES_PATH)
    monthly_prices = build_2026_price_dataframe(RAW_PRICE_PATH)
    translated_prices = translate_produce_names(monthly_prices, crop_types)
    matching_prices = filter_price_data_to_crop_types(translated_prices, crop_types)
    annual_averages = calculate_annual_average(matching_prices)
    save_price_dataframe(annual_averages, OUTPUT_PATH)
    print(f"Saved {len(annual_averages):,} annual average prices to {OUTPUT_PATH}")
    print(annual_averages.head().to_string(index=False))


if __name__ == "__main__":
    main()
