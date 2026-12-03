"""Scrape and normalize prices from Borong and SupplyBunny.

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

try:
    from fetch_price_data import translate_malay_name
except ImportError:  # Support importing as ``src.price_scraping``.
    from src.fetch_price_data import translate_malay_name


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_PATH = RAW_DATA_DIR / "commodity_prices_2026_scraped.xlsx"

BORONG_CATEGORY_URLS = {
    "fruits": "https://market.borong.com/c/fruits-fresh",
    "vegetables": "https://market.borong.com/c/vegetables-fresh",
}
SUPPLYBUNNY_CATEGORY_URLS = {
    "fruits": "https://www.supplybunny.com/en/categories/fruits",
    "vegetables": "https://www.supplybunny.com/en/categories/vegetables",
}


def normalize_name(value: object) -> str:
    """Normalize marketplace produce names for grouping."""
    return re.sub(r"[^a-z0-9]+", " ", str(value).casefold()).strip()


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
        product["product_name_english"] = translate_malay_name(original_name)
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
        product["product_name_english"] = translate_malay_name(original_name)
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
    """Translate and clean a marketplace name to use as its group key."""
    text = str(product_name)
    text = re.sub(r"\([^)]*\)|\[[^]]*\]", " ", text)
    text = translate_malay_name(text)
    # Remove weights as a unit so attached forms like "250g" or "1.5kg"
    # do not leave a stray "g" or "kg" in the grouped produce name.
    text = re.sub(
        r"\b\d+(?:[.,]\d+)?\s*(?:kg|kgs|kilograms?|g|gm|gms|grams?)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(local|fresh|young|old|baby|organic|chilled|frozen|halal|pack|"
        r"bundle|carton|unit|piece|pcs|kg|kgs|g|grams?)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\b\d+(?:\.\d+)?\b", " ", text)
    normalized = normalize_name(text)
    return normalized or normalize_name(product_name) or "unknown produce"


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
    #print(marketplace_prices.head().to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Scrape Borong and SupplyBunny marketplace produce prices."
    )
    parser.add_argument(
        "--website",
        choices=("both", "borong", "supplybunny"),
        default="both",
        help="Marketplace(s) to scrape (default: both).",
    )
    main(website=parser.parse_args().website)
