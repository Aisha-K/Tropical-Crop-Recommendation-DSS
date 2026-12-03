"""Combine FAMA's 2026 prices with paginated Borong produce listings.

Run from any working directory with::

    python src/price_scraping.py
"""

from pathlib import Path
import argparse
import re
from html.parser import HTMLParser
from urllib.parse import urljoin

import pandas as pd
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PRICE_PATH = PROJECT_ROOT / "data" / "raw" / "DATA HARGA KOMODITI PILIHAN.xls"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ECOCROP_PATH = PROCESSED_DATA_DIR / "ecocrop_matched_cleaned.csv"
OUTPUT_PATH = RAW_DATA_DIR / "commodity_prices_2026_scraped.xlsx"

BORONG_CATEGORY_URLS = {
    "fruits": "https://market.borong.com/c/fruits-fresh",
    "vegetables": "https://market.borong.com/c/vegetables-fresh",
}
SUPPLYBUNNY_CATEGORY_URLS = {
    "fruits": "https://www.supplybunny.com/en/categories/fruits",
    "vegetables": "https://www.supplybunny.com/en/categories/vegetables",
}

CROP_NAME_ALIASES = {
    "areca_nut": ("areca nut", "betel nut", "pinang"),
    "asam_gelugor": ("asam gelugor", "asam keping"),
    "banana": ("banana", "pisang"),
    "betel_vine": ("betel vine", "betel leaf", "daun sirih"),
    "calamondin_lime": ("calamondin lime", "calamansi", "limau kasturi"),
    "cassava": ("cassava", "manioc", "ubi kayu"),
    "cekur": ("cekur", "fingerroot", "chinese ginger"),
    "cempedak": ("cempedak",),
    "ciku": ("ciku", "sapodilla"),
    "coconut": ("coconut", "kelapa"),
    "coffee": ("coffee",),
    "curry_tree": ("curry leaf", "curry leaves", "daun kari"),
    "dokong": ("dokong",),
    "dragon_fruit": ("dragon fruit", "pitaya", "buah naga"),
    "duku": ("duku", "langsat"),
    "durian": ("durian",),
    "fragrant_lemon_grass": ("lemongrass", "lemon grass", "serai"),
    "ginger": ("ginger", "halia"),
    "greater_galangal": ("greater galangal", "galangal", "lengkuas"),
    "guava": ("guava", "jambu batu"),
    "jackfruit": ("jackfruit", "nangka"),
    "jering": ("jering",),
    "kaffir_lime": ("kaffir lime", "makrut lime", "limau purut"),
    "langsat": ("langsat", "lanzones"),
    "lemon_grass": ("lemongrass", "lemon grass", "serai"),
    "lime": ("lime", "limau nipis"),
    "mango": ("mango", "mangga"),
    "mangosteen": ("mangosteen", "manggis"),
    "misai_kucing": ("cat's whiskers", "cats whiskers", "misai kucing"),
    "pandan": ("pandan",),
    "papaya": ("papaya", "pawpaw", "betik"),
    "pegaga": ("pegaga", "gotu kola"),
    "petai": ("petai", "stink bean"),
    "pineapple": ("pineapple", "nanas"),
    "pink_cone_ginger": ("torch ginger", "bunga kantan"),
    "pomelo": ("pomelo", "pummelo", "limau bali"),
    "pulasan": ("pulasan",),
    "rambutan": ("rambutan",),
    "roselle": ("roselle", "asam susur"),
    "sago": ("sago", "sagu"),
    "salak": ("salak", "snake fruit"),
    "starfruit": ("starfruit", "carambola", "belimbing"),
    "sweet_corn": ("sweet corn", "sweetcorn", "jagung manis"),
    "sweet_orange": ("sweet orange", "orange", "limau oren"),
    "sweet_potato": ("sweet potato", "yam", "keledek"),
    "turmeric": ("turmeric", "kunyit"),
    "water_celery": ("water celery", "pegaga air"),
    "watermelon": ("watermelon", "tembikai"),
    "yam": ("yam", "taro", "keladi"),
    "yellow_sugar_cane": ("sugar cane", "sugarcane", "tebu"),
}

FRUIT_CROPS = {
    "banana", "calamondin_lime", "cempedak", "ciku", "coconut", "dokong",
    "dragon_fruit", "duku", "durian", "guava", "jackfruit", "langsat", "lime",
    "mango", "mangosteen", "papaya", "pineapple", "pomelo", "pulasan", "rambutan",
    "salak", "starfruit", "sweet_orange", "watermelon",
}


def normalize_name(value: object) -> str:
    """Normalize produce names for matching across Malay and English sources."""
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


def map_name_to_crop_species(value: object) -> str | None:
    """Map a workbook or website produce label to an EcoCrop species key."""
    normalized = normalize_name(value)
    aliases = sorted(
        (
            (normalize_name(alias), crop_species)
            for crop_species, names in CROP_NAME_ALIASES.items()
            for alias in names
        ),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    for alias, crop_species in aliases:
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            return crop_species
    return None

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

MARKETPLACE_PRODUCE_ALIASES = {
    "angled luffa": ("angled luffa", "angled gourd", "petola"),
    "apple": ("apple",),
    "arugula": ("arugula", "rocket"),
    "asparagus": ("asparagus",),
    "avocado": ("avocado", "avocados"),
    "banana": ("banana", "pisang"),
    "banana leaves": ("banana leaves", "daun pisang"),
    "basil": ("basil", "selasih"),
    "bean sprouts": ("bean sprouts",),
    "beetroot": ("beetroot",),
    "bitter gourd": ("bitter gourd", "bitter melon", "peria"),
    "blueberry": ("blueberry", "blueberries"),
    "bottle gourd": ("bottle gourd", "labu air"),
    "broccoli": ("broccoli",),
    "brussels sprouts": ("brussels sprout", "brussel sprout", "brussels sprouts"),
    "burdock root": ("burdock root",),
    "cabbage": ("cabbage", "kubis"),
    "carrot": ("carrot", "lobak merah"),
    "cauliflower": ("cauliflower",),
    "celery": ("celery", "daun sup"),
    "chili": ("chili", "chilli", "cili"),
    "capsicum": ("capsicum", "bell pepper", "lada besar", "red pepper", "green pepper"),
    "cassava leaves": ("cassava leaf", "cassava leaves", "pucuk ubi"),
    "cherry": ("cherry", "cherries"),
    "chervil": ("chervil",),
    "Chinese chives": ("Chinese chives", "kuchai", "chives"),
    "Chinese kale": ("Chinese kale", "kailan"),
    "Chinese cabbage": ("Chinese cabbage", "napa cabbage", "sawi putih"),
    "choy sum": ("choy sum", "choy tam", "sawi hijau"),
    "coconut": ("coconut", "kelapa"),
    "corn": ("corn", "sweet corn", "sweetcorn", "jagung manis"),
    "coriander": ("coriander", "cilantro", "daun ketumbar", "Chinese parsley"),
    "cucumber": ("cucumber", "timun"),
    "curry leaves": ("curry leaves", "curry leaf", "daun kari"),
    "dill": ("dill",),
    "dragon fruit": ("dragon fruit", "buah naga"),
    "durian": ("durian",),
    "eggplant": ("eggplant", "aubergine", "brinjal", "terung"),
    "fennel": ("fennel",),
    "fern shoots": ("fiddlehead fern", "pucuk paku", "fern king"),
    "garlic": ("garlic", "bawang putih"),
    "ginger": ("ginger", "halia"),
    "galangal": ("galangal", "lengkuas"),
    "grape": ("grape", "grapes", "flame", "summer royal", "sweet sapphire", "shine muscat"),
    "grapefruit": ("grapefruit",),
    "guava": ("guava", "jambu batu"),
    "honeydew": ("honeydew", "honey dew"),
    "jackfruit": ("jackfruit", "nangka"),
    "kale": ("kale",),
    "kangkong": ("kangkong", "water spinach", "kangkung"),
    "kalamansi": ("kalamansi", "calamansi", "limau kasturi"),
    "kedondong": ("kedondong",),
    "kiwi": ("kiwi", "kiwifruit"),
    "leek": ("leek",),
    "lemon": ("lemon", "limau lemon"),
    "lettuce": ("lettuce", "salad", "romaine", "butterhead", "green coral", "red coral"),
    "lime": ("lime", "limau nipis"),
    "long bean": ("long bean", "longbean", "yardlong bean", "kacang panjang"),
    "longan": ("longan", "mata kucing"),
    "lotus root": ("lotus root", "lotus roots", "akar teratai"),
    "lychee": ("lychee", "litchi"),
    "mango": ("mango", "mangga"),
    "mangosteen": ("mangosteen", "manggis"),
    "mint": ("mint", "daun pudina"),
    "mushroom": ("mushroom", "mushrooms", "chanterelle", "matsutake", "morel", "porcini"),
    "mustard greens": ("mustard greens", "nai pak", "pak choy", "siew pak choy", "hong kong nai pak"),
    "onion": ("onion", "bawang besar"),
    "orange": ("orange", "limau manis"),
    "okra": ("okra", "ladies finger", "bendi"),
    "oregano": ("oregano",),
    "papaya": ("papaya", "betik"),
    "parsley": ("parsley", "italian parsley", "english parsley"),
    "passion fruit": ("passion fruit", "markisa"),
    "peanut": ("peanut", "kacang tanah"),
    "pear": ("pear", "pir"),
    "pineapple": ("pineapple", "pinapple", "nanas"),
    "plum": ("plum",),
    "pomelo": ("pomelo", "limau bali"),
    "pomegranate": ("pomegranate",),
    "potato": ("potato", "kentang"),
    "pumpkin": ("pumpkin", "labu manis"),
    "pandan": ("pandan", "daun pandan"),
    "radish": ("radish", "raddish", "lobak putih"),
    "rambutan": ("rambutan",),
    "rosemary": ("rosemary",),
    "shallot": ("shallot", "bawang merah"),
    "snake gourd": ("snake gourd",),
    "soursop": ("soursop",),
    "spinach": ("spinach", "bayam", "red spinach", "bayam merah"),
    "sweet leaf": ("pucuk manis",),
    "spring onion": ("spring onion", "green onion", "daun bawang"),
    "starfruit": ("starfruit", "starfruits", "carambola", "belimbing"),
    "strawberry": ("strawberry", "strawberi"),
    "sugar cane": ("sugar cane", "sugarcane", "tebu"),
    "sweet corn": ("sweet corn", "sweetcorn", "jagung manis"),
    "sweet potato": ("sweet potato", "sweet potatoes", "keledek", "ubi keledek"),
    "tarragon": ("tarragon",),
    "tomato": ("tomato", "tomatoes"),
    "torch ginger": ("torch ginger", "bunga kantan"),
    "thyme": ("thyme",),
    "turmeric": ("turmeric", "kunyit"),
    "water apple": ("water apple", "jambu air"),
    "watermelon": ("watermelon", "water melon", "tembikai"),
    "winter melon": ("winter melon", "wax gourd", "labu air"),
    "coconut milk": ("santan", "coconut milk"),
    "zucchini": ("zucchini", "courgette"),
    "yam": ("yam", "taro", "keladi"),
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
    """Add English species names, retaining the original workbook name."""
    translated = price_data.copy()
    normalized_names = translated["commodity"].str.strip().str.casefold()
    translated["commodity_english"] = normalized_names.map(PRODUCE_TRANSLATIONS)
    translated["crop_species"] = translated["commodity"].map(map_name_to_crop_species)
    translated["commodity_english"] = translated["crop_species"].map(
        lambda species: (
            species.replace("_", " ")
            if isinstance(species, str) and species
            else None
        )
    ).fillna(translated["commodity_english"])
    # Retain unmapped source names so they can still be inspected in the output.
    translated["commodity_english"] = translated["commodity_english"].fillna(
        translated["commodity"]
    )
    return translated


def calculate_annual_average(price_data: pd.DataFrame) -> pd.DataFrame:
    """Average all available FAMA monthly prices by EcoCrop species."""
    mapped_prices = price_data.dropna(subset=["crop_species"]).copy()
    annual_averages = (
        mapped_prices.groupby("crop_species", as_index=False)
        .agg(
            annual_average_price=("price", "mean"),
            months_included=("month", "nunique"),
            unit=("unit", "first"),
            source_names=("commodity", lambda names: "; ".join(sorted(names.unique()))),
            categories=("category", lambda categories: "; ".join(sorted(categories.unique()))),
        )
        .sort_values("crop_species")
        .reset_index(drop=True)
    )
    annual_averages["commodity_english"] = annual_averages["crop_species"].str.replace(
        "_", " ", regex=False
    )
    return annual_averages


class BorongListingParser(HTMLParser):
    """Collect product cards and the next-page link from a Borong page."""

    def __init__(self) -> None:
        super().__init__()
        self.products: list[dict[str, object]] = []
        self._current_anchor: dict[str, object] | None = None
        self.next_page_url: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._current_anchor = {
                "href": dict(attrs).get("href", ""),
                "text": [],
            }

    def handle_data(self, data: str) -> None:
        if self._current_anchor is not None:
            self._current_anchor["text"].append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._current_anchor is None:
            return
        href = str(self._current_anchor["href"] or "")
        text = re.sub(r"\s+", " ", " ".join(self._current_anchor["text"])).strip()
        self._current_anchor = None
        if re.search(r"\bnext\b", text, flags=re.IGNORECASE) and "page=" in href:
            self.next_page_url = href

        if "/product/" not in href:
            return
        match = re.search(r"(?:MYR|RM)\s*([\d,]+(?:\.\d{1,2})?)", text, flags=re.IGNORECASE)
        price = float(match.group(1).replace(",", "")) if match else None
        product_name = text[:match.start()].strip(" -|") if match else text
        product_name = re.sub(r"\s+Available\s+.*$", "", product_name, flags=re.IGNORECASE).strip()
        if not product_name:
            product_name = href.rstrip("/").rsplit("/", 2)[-2].replace("-", " ")
        unit_match = re.search(
            r"/\s*(kg|unit|piece|pack|outer|carton|bundle|box|tub|bottle|nos)\b",
            text,
            flags=re.IGNORECASE,
        )
        sale_unit_match = re.search(
            r"sold\s+(?:by|per)\s+(kg|kilo|kilogram|unit|piece|pack|outer|carton|bundle)",
            product_name,
            flags=re.IGNORECASE,
        )
        price_unit = unit_match.group(1).casefold() if unit_match else None
        self.products.append({
            "product_name": text,
            "product_name_original": product_name,
            "price_myr": price,
            "price_unit": price_unit,
            "sale_unit": sale_unit_match.group(1).casefold() if sale_unit_match else price_unit,
            "product_url": href,
        })


def build_ecocrop_alias_map(ecocrop_path: Path) -> dict[str, str]:
    """Map English and Malaysian EcoCrop common names to canonical species."""
    ecocrop = pd.read_csv(ecocrop_path)
    alias_species: dict[str, set[str]] = {}
    for row in ecocrop.to_dict("records"):
        species = str(row.get("crop_species", "")).strip()
        if not species or species.casefold() == "nan":
            continue
        aliases = [species.replace("_", " ")]
        aliases.extend(CROP_NAME_ALIASES.get(species, ()))
        aliases.extend(str(row.get("COMNAME", "")).split(","))
        for alias in aliases:
            normalized = normalize_name(alias)
            if normalized:
                alias_species.setdefault(normalized, set()).add(species)
    # Drop ambiguous common names to avoid attaching listings to the wrong crop.
    return {
        alias: next(iter(species))
        for alias, species in alias_species.items()
        if len(species) == 1
    }


def translate_malaysian_product_name(product_name: str) -> str:
    """Expand known Malaysian produce names into English for matching."""
    translated = product_name
    for malaysian_name, english_name in sorted(
        PRODUCE_TRANSLATIONS.items(), key=lambda pair: len(pair[0]), reverse=True
    ):
        translated = re.sub(
            rf"\b{re.escape(malaysian_name)}\b",
            english_name,
            translated,
            flags=re.IGNORECASE,
        )
    return translated


def match_borong_product_to_species(
    product_name: str,
    alias_map: dict[str, str],
) -> str | None:
    """Match a product using its original Malaysian/English name and translation."""
    names_to_check = [product_name, translate_malaysian_product_name(product_name)]
    aliases = sorted(alias_map, key=len, reverse=True)
    for name in names_to_check:
        normalized = normalize_name(name)
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", normalized):
                return alias_map[alias]
        matched_species = map_name_to_crop_species(name)
        if matched_species in alias_map.values():
            return matched_species
    return None


def scrape_borong_category(category: str, category_url: str) -> list[dict[str, object]]:
    """Scrape every paginated product listing in a Borong category."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; CropPriceResearch/1.0)"}
    products_by_url: dict[str, dict[str, object]] = {}
    page_url: str | None = category_url
    visited_pages: set[str] = set()

    while page_url and page_url not in visited_pages and len(visited_pages) < 100:
        visited_pages.add(page_url)
        response = requests.get(page_url, headers=headers, timeout=30)
        response.raise_for_status()
        parser = BorongListingParser()
        parser.feed(response.text)
        for product in parser.products:
            product_url = urljoin(page_url, str(product["product_url"]))
            products_by_url[product_url] = {
                **product,
                "category": category,
                "source_url": product_url,
                "listing_page": page_url,
            }
        page_url = urljoin(page_url, parser.next_page_url) if parser.next_page_url else None

    if len(visited_pages) >= 100:
        print(f"Stopped {category} pagination after 100 pages as a safety limit.")
    print(f"Scraped {len(products_by_url)} Borong {category} listings across {len(visited_pages)} pages.")
    return list(products_by_url.values())


def scrape_borong_prices() -> pd.DataFrame:
    """Scrape all Borong fruit and vegetable listings without filtering."""
    products: list[dict[str, object]] = []
    for category, category_url in BORONG_CATEGORY_URLS.items():
        try:
            products.extend(scrape_borong_category(category, category_url))
        except requests.RequestException as error:
            print(f"Could not scrape Borong {category} listings: {error}")

    for product in products:
        original_name = str(product.get("product_name_original", ""))
        product["product_name_english"] = translate_malaysian_product_name(original_name)
    return pd.DataFrame(products)


class SupplyBunnyListingParser(HTMLParser):
    """Collect product links and prices from a SupplyBunny category page."""

    def __init__(self) -> None:
        super().__init__()
        self.products: list[dict[str, object]] = []
        self._current_anchor: dict[str, object] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            self._current_anchor = {"href": dict(attrs).get("href", ""), "text": []}

    def handle_data(self, data: str) -> None:
        if self._current_anchor is not None:
            self._current_anchor["text"].append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._current_anchor is None:
            return
        href = str(self._current_anchor["href"] or "")
        text = re.sub(r"\s+", " ", " ".join(self._current_anchor["text"])).strip()
        self._current_anchor = None
        if "/en/products/" not in href:
            return
        price_match = re.search(r"RM\s*([\d,]+(?:\.\d{1,2})?)", text, flags=re.IGNORECASE)
        if not price_match:
            return
        price_unit_match = re.search(r"sold per\s+([a-z]+)", text, flags=re.IGNORECASE)
        name = text[:price_match.start()].strip(" -|")
        self.products.append({
            "product_name": text,
            "product_name_original": name,
            "price_myr": float(price_match.group(1).replace(",", "")),
            "price_unit": price_unit_match.group(1).casefold() if price_unit_match else "unit",
            "sale_unit": price_unit_match.group(1).casefold() if price_unit_match else "unit",
            "product_url": href,
        })


def scrape_supplybunny_category(category: str, category_url: str) -> list[dict[str, object]]:
    """Scrape currently listed products and RM prices from SupplyBunny."""
    response = requests.get(
        category_url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; CropPriceResearch/1.0)"},
        timeout=30,
    )
    response.raise_for_status()
    parser = SupplyBunnyListingParser()
    parser.feed(response.text)
    return [
        {
            **product,
            "category": category,
            "source_url": urljoin(category_url, str(product["product_url"])),
            "listing_page": category_url,
        }
        for product in parser.products
    ]


def scrape_supplybunny_prices() -> pd.DataFrame:
    """Scrape all SupplyBunny fruit and vegetable listings without filtering."""
    products: list[dict[str, object]] = []
    for category, category_url in SUPPLYBUNNY_CATEGORY_URLS.items():
        try:
            products.extend(scrape_supplybunny_category(category, category_url))
        except requests.RequestException as error:
            print(f"Could not scrape SupplyBunny {category} listings: {error}")

    for product in products:
        original_name = str(product.get("product_name_original", ""))
        product["product_name_english"] = translate_malaysian_product_name(original_name)
    return pd.DataFrame(products)


def scrape_website_prices(website: str = "both") -> pd.DataFrame:
    """Scrape Borong, SupplyBunny, or both without EcoCrop/Harga filtering."""
    website = website.casefold().strip()
    if website == "borong":
        listings = [("Borong", scrape_borong_prices())]
    elif website == "supplybunny":
        listings = [("SupplyBunny", scrape_supplybunny_prices())]
    elif website == "both":
        listings = [
            ("Borong", scrape_borong_prices()),
            ("SupplyBunny", scrape_supplybunny_prices()),
        ]
    else:
        raise ValueError("website must be 'both', 'borong', or 'supplybunny'")

    frames = []
    for source_name, products in listings:
        products = products.copy()
        products["website"] = source_name
        frames.append(products)
    return pd.concat(frames, ignore_index=True, sort=False)


def extract_package_weight_grams(product_name: object, price_unit: object) -> float | None:
    """Extract package weight and account for units sold in an outer/carton."""
    text = str(product_name)
    weight_range = re.search(
        r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*(kg|kgs|kilograms?|g|grams?)\b",
        text,
        flags=re.IGNORECASE,
    )
    weight_match = weight_range or re.search(
        r"(\d+(?:\.\d+)?)\s*(kg|kgs|kilograms?|g|grams?)\b",
        text,
        flags=re.IGNORECASE,
    )
    if not weight_match:
        return None

    if weight_range:
        quantity = (float(weight_match.group(1)) + float(weight_match.group(2))) / 2
        unit = weight_match.group(3).casefold()
    else:
        quantity = float(weight_match.group(1))
        unit = weight_match.group(2).casefold()
    weight_g = quantity * (1000 if unit.startswith("k") else 1)

    package_count = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:units?|pieces?|pcs)\s+per\s+(?:outer|carton|box|pack)",
        text,
        flags=re.IGNORECASE,
    )
    if package_count and str(price_unit).casefold() in {
        "outer", "carton", "box", "pack"
    }:
        weight_g *= float(package_count.group(1))
    return weight_g


def normalize_marketplace_produce_name(product_name: object) -> str:
    """Group marketplace product variants by their fruit or vegetable name."""
    text = str(product_name)
    text = re.sub(r"\([^)]*\)|\[[^]]*\]", " ", text)
    text = translate_malaysian_product_name(text)
    normalized = normalize_name(text)

    aliases = sorted(
        (
            (normalize_name(alias), produce_name)
            for produce_name, names in MARKETPLACE_PRODUCE_ALIASES.items()
            for alias in names
        ),
        key=lambda pair: len(pair[0]),
        reverse=True,
    )
    for alias, produce_name in aliases:
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            return produce_name

    # Keep unfamiliar listings rather than dropping them; remove common
    # descriptors and package text to consolidate repeated product names.
    fallback = re.sub(
        r"\b(local|fresh|young|old|baby|organic|china|thailand|vietnam|"
        r"south africa|australia|france|spain|taiwan|fruit puree|pulp|vegetable|"
        r"chilled|frozen|halal|pack|bundle|carton|unit|piece)\b",
        " ",
        normalized,
    )
    fallback = re.sub(r"\b\d+(?:\.\d+)?\s*(?:kg|kgs|g|grams?|units?|pcs?)\b", " ", fallback)
    fallback = re.sub(r"\s+", " ", fallback).strip()
    return fallback or normalized or "unknown produce"


def calculate_marketplace_price_per_kg(listings: pd.DataFrame) -> pd.DataFrame:
    """Convert prices to RM/kg and average listings into one row per produce."""
    if listings.empty:
        return pd.DataFrame(columns=[
            "produce_name", "categories", "mean_price_myr_per_kg", "listing_count",
            "converted_listing_count", "mean_package_weight_g", "package_weights_g", "websites",
            "source_product_names", "source_urls",
        ])

    prepared = listings.copy()
    prepared["listing_price_myr"] = pd.to_numeric(prepared["price_myr"], errors="coerce")
    prepared["produce_name"] = prepared["product_name_original"].map(
        normalize_marketplace_produce_name
    )
    prepared["package_weight_g"] = prepared.apply(
        lambda row: extract_package_weight_grams(
            row.get("product_name_original", ""), row.get("price_unit", "")
        ),
        axis=1,
    )

    def convert_price(row: pd.Series) -> float:
        price = row["listing_price_myr"]
        if pd.isna(price):
            return float("nan")
        units = {
            str(row.get("sale_unit", "")).casefold(),
            str(row.get("price_unit", "")).casefold(),
        }
        name = str(row.get("product_name_original", ""))
        sold_by_kg = re.search(
            r"sold\s+(?:by|per)\s+(?:kg|kilo|kilogram)\b",
            name,
            flags=re.IGNORECASE,
        )
        if sold_by_kg or units & {"kg", "kilo", "kilogram", "kilograms"}:
            return float(price)
        grams = row["package_weight_g"]
        if pd.isna(grams) or grams <= 0:
            return float("nan")
        return float(price) * 1000 / float(grams)

    prepared["price_myr_per_kg"] = prepared.apply(convert_price, axis=1)

    def join_unique(values: pd.Series) -> str:
        unique_values = sorted({str(value).strip() for value in values.dropna() if str(value).strip()})
        return "; ".join(unique_values)

    grouped = prepared.groupby("produce_name", as_index=False, dropna=False).agg(
        categories=("category", join_unique),
        mean_price_myr_per_kg=("price_myr_per_kg", "mean"),
        listing_count=("product_name_original", "size"),
        converted_listing_count=("price_myr_per_kg", "count"),
        mean_package_weight_g=("package_weight_g", "mean"),
        package_weights_g=("package_weight_g", join_unique),
        websites=("website", join_unique),
        source_product_names=("product_name_original", join_unique),
        source_urls=("source_url", join_unique),
    )
    grouped["mean_price_myr_per_kg"] = grouped["mean_price_myr_per_kg"].round(2)
    grouped["mean_package_weight_g"] = grouped["mean_package_weight_g"].round(2)
    return grouped.sort_values("produce_name").reset_index(drop=True)


def load_ecocrop_species(ecocrop_path: Path) -> list[str]:
    """Load the canonical crop species keys used by the EcoCrop matched data."""
    ecocrop = pd.read_csv(ecocrop_path)
    return sorted(ecocrop["crop_species"].dropna().astype(str).unique())


def build_final_price_dataframe(
    annual_averages: pd.DataFrame,
    crop_species: list[str],
    website_products: pd.DataFrame,
    website: str = "both",
    ecocrop_path: Path = ECOCROP_PATH,
) -> pd.DataFrame:
    """Match marketplace names to EcoCrop and fill crops missing a FAMA price.

    This matching/filtering step is intentionally separate from the scraper so
    callers such as ``data_processing.py`` can invoke it when needed.
    """
    website = website.casefold().strip()
    website_urls = {
        "borong": BORONG_CATEGORY_URLS,
        "supplybunny": SUPPLYBUNNY_CATEGORY_URLS,
        "both": {
            category: f"{BORONG_CATEGORY_URLS[category]}; {SUPPLYBUNNY_CATEGORY_URLS[category]}"
            for category in BORONG_CATEGORY_URLS
        },
    }
    if website not in website_urls:
        raise ValueError("website must be 'both', 'borong', or 'supplybunny'")
    website_category_urls = website_urls[website]
    alias_map = build_ecocrop_alias_map(ecocrop_path)
    crop_species_set = set(crop_species)
    fama_prices = annual_averages[
        annual_averages["crop_species"].isin(crop_species_set)
    ].set_index("crop_species")
    available_fama_species = set(fama_prices.index)
    missing_species = crop_species_set - available_fama_species

    output_rows: list[dict[str, object]] = []
    for species in sorted(available_fama_species):
        price = fama_prices.loc[species]
        output_rows.append({
            "crop_species": species,
            "commodity_english": species.replace("_", " "),
            "price_source": "FAMA 2026 annual average",
            "annual_average_price": price["annual_average_price"],
            "months_included": price["months_included"],
            "unit": price["unit"],
            "website_product_name": pd.NA,
            "website_price_myr": pd.NA,
            "website_price_unit": pd.NA,
            "source_names": price["source_names"],
            "source_url": pd.NA,
        })

    products_by_crop: dict[str, list[dict[str, object]]] = {}
    if not website_products.empty:
        for product in website_products.to_dict("records"):
            product_name = str(product.get("product_name_original", ""))
            matched_species = match_borong_product_to_species(product_name, alias_map)
            if matched_species in missing_species:
                product["matched_crop_species"] = matched_species
                products_by_crop.setdefault(matched_species, []).append(product)

    scraped_on = pd.Timestamp.now().normalize()
    for species in sorted(missing_species):
        matched_products = products_by_crop.get(species, [])
        if matched_products:
            for product in matched_products:
                output_rows.append({
                    "crop_species": species,
                    "commodity_english": species.replace("_", " "),
                    "price_source": f"{product.get('website', website.title())} current listing",
                    "annual_average_price": pd.NA,
                    "months_included": pd.NA,
                    "unit": pd.NA,
                    "website_product_name": product["product_name_original"],
                    "website_price_myr": product["price_myr"],
                    "website_price_unit": product["price_unit"],
                    "source_names": pd.NA,
                    "source_url": product["source_url"],
                    "scraped_on": scraped_on,
                })
        else:
            category = "fruits" if species in FRUIT_CROPS else "vegetables"
            output_rows.append({
                "crop_species": species,
                "commodity_english": species.replace("_", " "),
                "price_source": pd.NA,
                "annual_average_price": pd.NA,
                "months_included": pd.NA,
                "unit": pd.NA,
                "website_product_name": pd.NA,
                "website_price_myr": pd.NA,
                "website_price_unit": pd.NA,
                "source_names": pd.NA,
                "source_url": website_category_urls[category],
                "scraped_on": scraped_on,
            })

    return pd.DataFrame(output_rows).sort_values(
        ["crop_species", "price_source"], na_position="last"
    ).reset_index(drop=True)


def save_price_workbook(
    output_path: Path,
    marketplace_prices: pd.DataFrame,
) -> None:
    """Save marketplace produce prices, averaged per kg, to one Excel workbook."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        marketplace_prices.to_excel(writer, sheet_name="Mean price per kg", index=False)


def main(website: str = "both") -> None:
    website_products = scrape_website_prices(website)
    marketplace_prices = calculate_marketplace_price_per_kg(website_products)
    save_price_workbook(
        OUTPUT_PATH,
        marketplace_prices,
    )
    print(
        f"Saved {len(marketplace_prices):,} produce prices from "
        f"{len(website_products):,} {website} marketplace listings to {OUTPUT_PATH}"
    )
    print(marketplace_prices.head().to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Combine FAMA prices with Borong or SupplyBunny produce listings."
    )
    parser.add_argument(
        "--website",
        choices=("both", "borong", "supplybunny"),
        default="both",
        help="Marketplace(s) to scrape (default: both).",
    )
    main(website=parser.parse_args().website)
