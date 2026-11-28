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


def translate_produce_names(price_data: pd.DataFrame) -> pd.DataFrame:
    """Add English produce names while retaining each original Malay name."""
    translated = price_data.copy()
    translated["commodity_english"] = (
        translated["commodity"].str.strip().str.casefold().map(PRODUCE_TRANSLATIONS)
    )
    translated["commodity_english"] = translated["commodity_english"].fillna(
        translated["commodity"]
    )
    return translated


def calculate_annual_average(price_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate the average of all available monthly prices per produce."""
    return (
        price_data.groupby(
            ["category", "commodity_english", "unit"], as_index=False, dropna=False
        )
        .agg(
            annual_average_price=("price", "mean"),
            months_included=("month", "nunique"),
            source_names=("commodity", lambda names: "; ".join(sorted(names.unique()))),
        )
        .sort_values(["category", "commodity_english"])
        .reset_index(drop=True)
    )


def save_price_dataframe(price_data: pd.DataFrame, output_path: Path) -> None:
    """Save formatted prices as CSV, creating the output directory if needed."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    price_data.to_csv(output_path, index=False)


def main() -> None:
    monthly_prices = build_2026_price_dataframe(RAW_PRICE_PATH)
    translated_prices = translate_produce_names(monthly_prices)
    annual_averages = calculate_annual_average(translated_prices)
    save_price_dataframe(annual_averages, OUTPUT_PATH)
    print(f"Saved {len(annual_averages):,} annual average prices to {OUTPUT_PATH}")
    print(annual_averages.head().to_string(index=False))


if __name__ == "__main__":
    main()
