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
SCRAPED_PRICE_PATH = PROJECT_ROOT / "data" / "raw" / "commodity_prices_2026_scraped.xlsx"
ECOCROP_MATCHED_PATH = PROCESSED_DATA_DIR / "ecocrop_matched_cleaned.csv"
FINAL_PRICE_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "commodity_prices_final.csv"
RESEARCHED_WHOLESALE_PRICE_PATH = (
    PROJECT_ROOT / "data" / "raw" / "malaysian_crop_wholesale_prices_researched.xlsx"
)
EXCLUDED_SCRAPED_PRODUCT_TERMS = (
    "soup", "concentrate", "pulp", "can", "bars", "bottle", "roasted", "puree",
    "organic", "vermicelli", "organic", "bottle","fried","powder", "paste","exrtact", "juice","canned"
)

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
    if "crop_species" not in crop_type_df.columns:
        raise ValueError(f"Expected a 'crop_type' column in {crop_types_path}")
    return set(crop_type_df["crop_species"].dropna().astype(str).str.strip())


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
    translated["crop_species"] = translated["commodity"].map(
        lambda value: map_commodity_to_crop_type(value, crop_types)
    )
    translated.loc[translated["crop_species"].notna(), "commodity_english"] = translated.loc[
        translated["crop_species"].notna(), "crop_species"
    ].str.replace("_", " ", regex=False)
    return translated


def filter_price_data_to_crop_types(
    price_data: pd.DataFrame, crop_types: set[str]
) -> pd.DataFrame:
    """Keep matching crop types with prices reported per kilogram only."""
    kg_prices = price_data[
        price_data["crop_species"].isin(crop_types)
        & price_data["unit"].astype(str).str.strip().str.casefold().eq("kg")
    ].copy()
    kg_prices["unit"] = "KG"
    return kg_prices


def calculate_annual_average(price_data: pd.DataFrame) -> pd.DataFrame:
    """Average duplicate crop prices per month, then average across months."""
    monthly_averages = (
        price_data.groupby(["crop_species", "unit", "month"], as_index=False)
        .agg(
            monthly_average_price=("price", "mean"),
        )
    )
    annual_averages = (
        monthly_averages.groupby(["crop_species", "unit"], as_index=False)
        .agg(
            annual_average_price=("monthly_average_price", "mean"),
            months_included=("month", "nunique"),
        )
    )
    source_details = (
        price_data.groupby(["crop_species", "unit"], as_index=False)
        .agg(
            source_names=("commodity", lambda names: "; ".join(sorted(names.unique()))),
            categories=("category", lambda categories: "; ".join(sorted(categories.unique()))),
        )
    )
    return (
        annual_averages.merge(source_details, on=["crop_species", "unit"], how="left")
        .assign(commodity_english=lambda frame: frame["crop_species"].str.replace("_", " ", regex=False))
        .sort_values("crop_species")
        .reset_index(drop=True)
    )


def build_ecocrop_price_alias_map(ecocrop_data: pd.DataFrame) -> dict[str, set[str]]:
    """Index EcoCrop species by English, Malay, and other common names."""
    alias_to_species: dict[str, set[str]] = {}
    for row in ecocrop_data.to_dict("records"):
        species = str(row.get("crop_species", "")).strip()
        if not species or species.casefold() == "nan":
            continue

        aliases = {species, species.replace("_", " ")}
        aliases.update(CROP_TYPE_ALIASES.get(species, ()))
        for common_name in re.split(r"[,;|]", str(row.get("COMNAME", ""))):
            aliases.add(common_name)

        # Add Malay labels whose known English translation matches this crop.
        species_aliases = {normalize_crop_name(alias) for alias in aliases}
        for malay_name, english_name in PRODUCE_TRANSLATIONS.items():
            if normalize_crop_name(english_name) in species_aliases:
                aliases.add(malay_name)

        for alias in aliases:
            normalized = normalize_crop_name(alias)
            # Ignore one-character fragments from malformed common-name
            # fields; substring matching would otherwise match any word.
            if normalized and normalized != "nan" and len(normalized) > 1:
                alias_to_species.setdefault(normalized, set()).add(species)
    return alias_to_species


def translate_malay_name(value: object) -> str:
    """Translate known Malaysian produce labels to English for matching."""
    translated = str(value)
    for malay_name, english_name in sorted(
        PRODUCE_TRANSLATIONS.items(), key=lambda item: len(item[0]), reverse=True
    ):
        translated = re.sub(
            rf"\b{re.escape(malay_name)}\b",
            english_name,
            translated,
            flags=re.IGNORECASE,
        )
    return translated


def match_name_to_ecocrop(value: object, alias_to_species: dict[str, set[str]]) -> str | None:
    """Find the most specific unambiguous English or Malay EcoCrop name."""
    normalized = normalize_crop_name(value)
    padded_name = f" {normalized} "
    matches: list[tuple[int, str]] = []
    for alias, species_set in alias_to_species.items():
        if f" {alias} " in padded_name:
            matches.extend((len(alias), species) for species in species_set)
    if not matches:
        return None

    longest_length = max(length for length, _ in matches)
    best_species = {species for length, species in matches if length == longest_length}
    return next(iter(best_species)) if len(best_species) == 1 else None


def match_price_row_to_ecocrop(
    row: pd.Series,
    alias_to_species: dict[str, set[str]],
    candidate_columns: tuple[str, ...],
) -> str | None:
    """Try exact species, original-language names, and translated names."""
    species_names = {
        species
        for species_set in alias_to_species.values()
        for species in species_set
    }
    canonical_species = {normalize_crop_name(species): species for species in species_names}
    candidates: list[str] = []
    for column in candidate_columns:
        value = row.get(column)
        if pd.isna(value):
            continue
        candidates.append(str(value))
        # The scraped workbook stores multiple source listings separated by semicolons.
        if column in {"source_product_names", "source_names"}:
            candidates.extend(part.strip() for part in str(value).split(";") if part.strip())

    for candidate in candidates:
        normalized = normalize_crop_name(candidate)
        if normalized in canonical_species:
            return canonical_species[normalized]

        matched = match_name_to_ecocrop(candidate, alias_to_species)
        if matched:
            return matched
        matched = match_name_to_ecocrop(translate_malay_name(candidate), alias_to_species)
        if matched:
            return matched
    return None


def process_scraped_price_data(scraped_prices: pd.DataFrame) -> pd.DataFrame:
    """Remove processed product forms and discount dried produce prices."""
    processed = scraped_prices.copy()
    if "produce_name" not in processed.columns:
        raise ValueError("Scraped price data must contain a 'produce_name' column")

    product_names = processed["produce_name"].fillna("").astype(str)
    excluded_pattern = "|".join(
        re.escape(term) for term in EXCLUDED_SCRAPED_PRODUCT_TERMS
    )
    excluded = product_names.str.contains(excluded_pattern, case=False, regex=True)
    processed = processed.loc[~excluded].copy()
    processed["processing_note"] = ""

    dried = processed["produce_name"].fillna("").astype(str).str.contains(
        "dried", case=False, regex=False
    )
    if "mean_price_myr_per_kg" in processed.columns:
        processed.loc[dried, "mean_price_myr_per_kg"] = pd.to_numeric(
            processed.loc[dried, "mean_price_myr_per_kg"], errors="coerce"
        ) * 0.15
    if "price" in processed.columns:
        processed.loc[dried, "price"] = pd.to_numeric(
            processed.loc[dried, "price"], errors="coerce"
        ) * 0.15
    processed.loc[dried, "processing_note"] = (
        "Dried product price adjusted to 15% of listed price"
    )
    return processed


def append_scraped_price_rows(
    new_prices: pd.DataFrame,
    workbook_path: Path = SCRAPED_PRICE_PATH,
) -> None:
    """Append newly discovered marketplace rows to the scraped price workbook."""
    if new_prices.empty:
        return

    workbook_path = Path(workbook_path)
    if workbook_path.exists():
        existing_prices = pd.read_excel(workbook_path, sheet_name="Mean price per kg")
        combined_prices = pd.concat(
            [existing_prices, new_prices], ignore_index=True, sort=False
        )
    else:
        combined_prices = new_prices.copy()

    if "source_urls" in combined_prices.columns:
        combined_prices = combined_prices.drop_duplicates(
            subset="source_urls", keep="last"
        )
    workbook_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
        combined_prices.to_excel(writer, sheet_name="Mean price per kg", index=False)
    print(f"Appended {len(new_prices)} new rows to {workbook_path}.")


def load_researched_wholesale_prices(
    workbook_path: Path,
    alias_to_species: dict[str, set[str]],
) -> pd.DataFrame:
    """Load researched wholesale prices and normalize them to MYR per kg."""
    researched = pd.read_excel(workbook_path)
    required_columns = {"crop_species", "price"}
    missing_columns = required_columns - set(researched.columns)
    if missing_columns:
        raise ValueError(
            f"Expected {sorted(required_columns)} in {workbook_path}; "
            f"missing {sorted(missing_columns)}"
        )

    candidate_columns = tuple(
        column
        for column in ("crop_species", "commodity_english", "website_product_name")
        if column in researched.columns
    )
    researched["_matched_crop_species"] = researched.apply(
        match_price_row_to_ecocrop,
        axis=1,
        alias_to_species=alias_to_species,
        candidate_columns=candidate_columns,
    )
    researched = researched.dropna(subset=["_matched_crop_species"]).copy()
    researched["_price_per_kg"] = pd.to_numeric(researched["price"], errors="coerce")

    unit_is_kg = pd.Series(False, index=researched.index)
    if "unit" in researched.columns:
        unit_is_kg |= researched["unit"].astype(str).str.contains(
            "kg", case=False, regex=False
        )
    if "website_price_unit" in researched.columns:
        unit_is_kg |= researched["website_price_unit"].astype(str).str.strip().str.casefold().eq("kg")

    if {"original_price_myr", "original_quantity_kg"}.issubset(researched.columns):
        original_price = pd.to_numeric(researched["original_price_myr"], errors="coerce")
        quantity_kg = pd.to_numeric(researched["original_quantity_kg"], errors="coerce")
        converted_price = original_price.div(quantity_kg.where(quantity_kg.gt(0)))
        researched.loc[~unit_is_kg, "_price_per_kg"] = converted_price.loc[~unit_is_kg]

    researched = researched.dropna(subset=["_price_per_kg"])
    researched = researched[researched["_price_per_kg"].gt(0)]
    if researched.empty:
        return pd.DataFrame(columns=[
            "crop_species", "researched_wholesale_price_myr_per_kg",
            "researched_wholesale_sources", "researched_wholesale_periods",
            "researched_wholesale_forms", "researched_wholesale_statuses",
            "researched_wholesale_source_urls",
        ])

    def join_unique(values: pd.Series) -> str:
        return "; ".join(sorted({
            str(value).strip()
            for value in values.dropna()
            if str(value).strip()
        }))

    aggregations: dict[str, tuple[str, object]] = {
        "researched_wholesale_price_myr_per_kg": ("_price_per_kg", "mean"),
    }
    for column, output_column in (
        ("source", "researched_wholesale_sources"),
        ("price_period", "researched_wholesale_periods"),
        ("produce_form", "researched_wholesale_forms"),
        ("verification_status", "researched_wholesale_statuses"),
    ):
        if column in researched.columns:
            aggregations[output_column] = (column, join_unique)

    url_columns = [
        column for column in ("source_url", "alternative_source_url")
        if column in researched.columns
    ]
    if url_columns:
        researched["_all_source_urls"] = researched[url_columns].fillna("").astype(str).agg(
            "; ".join, axis=1
        )
        aggregations["researched_wholesale_source_urls"] = ("_all_source_urls", join_unique)
    else:
        aggregations["researched_wholesale_source_urls"] = ("_matched_crop_species", "size")

    return (
        researched.groupby("_matched_crop_species", as_index=False)
        .agg(**aggregations)
        .rename(columns={"_matched_crop_species": "crop_species"})
    )


def combine_commodity_prices(
    scraped_prices_path: Path = SCRAPED_PRICE_PATH,
    annual_average_path: Path = OUTPUT_PATH,
    ecocrop_path: Path = ECOCROP_MATCHED_PATH,
    output_path: Path = FINAL_PRICE_OUTPUT_PATH,
) -> pd.DataFrame:
    """Combine marketplace and FAMA prices for every EcoCrop species.

    EcoCrop is the base table, so crops without a price match remain present
    with their ``crop_species`` and blank price fields. FAMA prices take
    priority, followed by current marketplace prices and the researched
    wholesale workbook for any remaining blank prices.
    """
    scraped_prices = pd.read_excel(scraped_prices_path, sheet_name="Mean price per kg")
    scraped_prices = process_scraped_price_data(scraped_prices)
    annual_averages = pd.read_csv(annual_average_path)
    ecocrop_data = pd.read_csv(ecocrop_path)
    required_ecocrop_columns = {"crop_species", "crop_type"}
    missing_ecocrop_columns = required_ecocrop_columns - set(ecocrop_data.columns)
    if missing_ecocrop_columns:
        raise ValueError(
            f"Expected {sorted(required_ecocrop_columns)} in {ecocrop_path}; "
            f"missing {sorted(missing_ecocrop_columns)}"
        )

    alias_to_species = build_ecocrop_price_alias_map(ecocrop_data)
    ecocrop_base = ecocrop_data[["crop_species", "crop_type"]].copy()
    annual_candidates = ("crop_species", "commodity_english", "source_names")

    # Resolve FAMA first; its annual average takes priority when available.
    if not annual_averages.empty:
        annual_averages["_matched_crop_species"] = annual_averages.apply(
            match_price_row_to_ecocrop,
            axis=1,
            alias_to_species=alias_to_species,
            candidate_columns=annual_candidates,
        )
        annual_averages = annual_averages.dropna(subset=["_matched_crop_species"])
        annual_averages["crop_species"] = annual_averages["_matched_crop_species"]
        annual_averages = annual_averages.drop(columns="_matched_crop_species")
        annual_averages = annual_averages.groupby("crop_species", as_index=False).agg(
            fama_annual_average_price=("annual_average_price", "mean"),
            fama_unit=("unit", "first"),
            fama_months_included=("months_included", "max"),
            fama_source_names=("source_names", lambda values: "; ".join(sorted(set(
                part.strip()
                for value in values.dropna()
                for part in str(value).split(";")
                if part.strip()
            )))),
            fama_categories=("categories", lambda values: "; ".join(sorted(set(
                part.strip()
                for value in values.dropna()
                for part in str(value).split(";")
                if part.strip()
            )))),
        )
    else:
        annual_averages = pd.DataFrame(columns=[
            "crop_species", "fama_annual_average_price", "fama_unit",
            "fama_months_included", "fama_source_names", "fama_categories",
        ])

    # Marketplace prices are a fallback only for EcoCrop crops without FAMA.
    fama_matched_species = set(annual_averages["crop_species"])
    unmatched_species = set(ecocrop_base["crop_species"]) - fama_matched_species
    if not scraped_prices.empty and unmatched_species:
        scraped_candidates = ("produce_name", "source_product_names")
        scraped_prices["_matched_crop_species"] = scraped_prices.apply(
            match_price_row_to_ecocrop,
            axis=1,
            alias_to_species=alias_to_species,
            candidate_columns=scraped_candidates,
        )
        scraped_prices = scraped_prices.dropna(subset=["_matched_crop_species"])
        scraped_prices = scraped_prices[
            scraped_prices["_matched_crop_species"].isin(unmatched_species)
        ].copy()
        scraped_prices["crop_species"] = scraped_prices["_matched_crop_species"]
        scraped_prices = scraped_prices.groupby("crop_species", as_index=False).agg(
            marketplace_mean_price_myr_per_kg=("mean_price_myr_per_kg", "mean"),
            marketplace_listing_count=("listing_count", "sum"),
            marketplace_websites=("websites", lambda values: "; ".join(sorted(set(
                part.strip()
                for value in values.dropna()
                for part in str(value).split(";")
                if part.strip()
            )))),
            marketplace_produce_names=("produce_name", lambda values: "; ".join(sorted(set(values.dropna().astype(str))))),
            marketplace_source_product_names=("source_product_names", lambda values: "; ".join(sorted(set(
                part.strip()
                for value in values.dropna()
                for part in str(value).split(";")
                if part.strip()
            )))),
            marketplace_processing_notes=("processing_note", lambda values: "; ".join(sorted(set(
                str(value).strip() for value in values.dropna() if str(value).strip()
            )))),
        )
    else:
        scraped_prices = pd.DataFrame(columns=[
            "crop_species", "marketplace_mean_price_myr_per_kg",
            "marketplace_listing_count", "marketplace_websites",
            "marketplace_produce_names", "marketplace_source_product_names",
            "marketplace_processing_notes",
        ])

    # Use researched wholesale prices only when neither FAMA nor current
    # marketplace data supplied a price for the crop.
    prior_price_species = set(
        annual_averages.loc[
            annual_averages["fama_annual_average_price"].notna(), "crop_species"
        ]
    )
    prior_price_species.update(
        scraped_prices.loc[
            scraped_prices["marketplace_mean_price_myr_per_kg"].notna(), "crop_species"
        ]
    )
    researched_prices = load_researched_wholesale_prices(
        RESEARCHED_WHOLESALE_PRICE_PATH,
        alias_to_species,
    )
    researched_prices = researched_prices[
        ~researched_prices["crop_species"].isin(prior_price_species)
    ].copy()

    # Left-join onto EcoCrop so every crop remains, even without a price.
    final_prices = ecocrop_base.merge(scraped_prices, on="crop_species", how="left")
    final_prices = final_prices.merge(annual_averages, on="crop_species", how="left")
    final_prices = final_prices.merge(researched_prices, on="crop_species", how="left")
    final_prices["price_myr_per_kg"] = final_prices[
        "fama_annual_average_price"
    ].combine_first(final_prices["marketplace_mean_price_myr_per_kg"]).combine_first(
        final_prices["researched_wholesale_price_myr_per_kg"]
    )
    final_prices["price_source"] = pd.NA
    fama_price_mask = final_prices["fama_annual_average_price"].notna()
    marketplace_fallback_mask = (
        ~fama_price_mask & final_prices["marketplace_mean_price_myr_per_kg"].notna()
    )
    researched_fallback_mask = (
        ~fama_price_mask
        & final_prices["marketplace_mean_price_myr_per_kg"].isna()
        & final_prices["researched_wholesale_price_myr_per_kg"].notna()
    )
    final_prices.loc[fama_price_mask, "price_source"] = "FAMA"
    final_prices.loc[marketplace_fallback_mask, "price_source"] = "Wholesale price scraped"
    final_prices.loc[researched_fallback_mask, "price_source"] = final_prices.loc[
        researched_fallback_mask, "researched_wholesale_sources"
    ]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_prices.to_csv(output_path, index=False)
    print(f"Saved prices for {len(final_prices):,} EcoCrop crops to {output_path}")
    return final_prices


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
    combine_commodity_prices(
        scraped_prices_path=SCRAPED_PRICE_PATH,
        annual_average_path=OUTPUT_PATH,
        ecocrop_path=ECOCROP_MATCHED_PATH,
        output_path=FINAL_PRICE_OUTPUT_PATH,
    )
    print(f"Saved {len(annual_averages):,} annual average prices to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
