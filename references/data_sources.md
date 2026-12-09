# Data sources

Datasets used by the crop recommendation DSS are recorded here.

## Core Raw Dataset Inventory

Raw datasets should be downloaded and stored in `/data/raw/` before running scripts, except the last two datasets which are retrieved from API calls by running the fetch_* scripts

Additionally, three datasets are included in this repo and used by the program


| Dataset / file | Role in the DSS | Source / publisher | Coverage (years) | Geography | Rows | Columns | Retrieved on | URL |
|---|---|---|---:|---|---:|---:|---|---|
| crops_district_area.csv | Yield prediction | OpenDOSM | 2017-2024 | Malaysia | 10555 | 6 | 2026-12-01 | [link](https://open.dosm.gov.my/data-catalogue/crops_district_area) |
| crops_district_production.csv | Yield prediction | OpenDOSM | 2017-2024 | Malaysia | 11002 | 6 | 2026-12-01 | [link](https://open.dosm.gov.my/data-catalogue/crops_district_production) |
| DATA HARGA KOMODITI PILIHAN | revenue calc | FAMA | 2015-2026 | Malaysia | - | - | 2026-01-06 | [link](https://www.fama.gov.my/maklumat-harga-agromakanan-terpilih) |
| EcoCrop_DB.csv | Ecological Suitability | FAE | NA | NA | 2568 | [fill in] | 2026-09-30 |[link](https://github.com/OpenCLIM/ecocrop/blob/main/EcoCrop_DB.csv) |
| malaysia.district.geoson | [Climate] | NA | NA | NA | - | - | 2026-10-17 |[link](https://github.com/mptwaktusolat/jakim.geojson/blob/master/malaysia.district.geojson) |
| API calls | [Climate] | NA | NA | NA | - | - | 2026-10-17 |[link](https://open-meteo.com/en/docs/historical-weather-api?) |
| Multiple at 5-15cm (soc, cec, pH, nitrogen, clay) | [soil] | NA | NA | NA | - | - | 2026-10-17 |[link](https://files.isric.org/soilgrids/latest/data_aggregated/5000m/) |


### Dataset size and quality (key Malaysian raw datasets)
s
Duplicates were removed first, then missing values, then certain rows excluded


| Value | Area DF | Production DF | Ecocrop | Harga DF | Dataset 5 |
|---|---|---|---|---|---|
|Number of records used| [fill in] | | | | |
|Duplicate records| [fill in] | | |
|Missing values| 5000 | | | |
|Number of records excluded| | | | | |
|Known limitations or caveats|  |  | | |


## Processed Dataset Inventory (Main datasets)

Running the data_processing.py creates the processed datasets. Three key ones are described below:


| Dataset / file | Input dataset(s) | Role in the DSS | Coverage (years) | Rows | Columns |
|---|---|---|---|---|---|
| yield_with_climate_cleaned | Area, production, soil, weather | Yield Prediction | 2017-2024 | 30182 | [fill in] |
| ecocrop_matched_cleaned | EcoCrop_DB | Ecological Rules | N/A | [fill in] | [fill in] |
| commodity_prices_2026_annual_average | DATA HARGA KOMODITI PILIHAN  | Revenue estimation | 2026 | 18 | 5 |



## Key Variable Information (Final files)

#### yield
Description: production (tonnes) of district divided by production area of district (hectares)

Processing Information: Merged on district and year (inner join)

Values: Numerical (tonnes/hectares)

#### crop_species
Description: The set of crops the DSS considers for recommendation by making yield predictions and considering suitability (and price for a subgroup)

Processing Information: The final list of crop species is achieved by intersecting crops with yield information from OpenDOSM with ecocrop. Four were manually dropped for other reason. 

Unique values: TODO


#### District
Description: 160 districts of Malaysia

Processing Information: Retrieved from a .geojson file along with boundaries

Unique values: 160 districts (string)


#### Soil variables (cec, clay, nitrogen, pH, soc)
Description: A set of 5 soil variables retrieved from an API.

Processing information: Tiff files soil data and malaysian district geojson boundaries used to get three data points per district which are then averaged to retrieve average soil values per district.

Values: Numerical


#### Weather variables
Found to not increase model performance therefore only used for testing.



## Notes

The price scraping files were used to test scraping wholesale data, but was discarded and is not used for the final DSS.