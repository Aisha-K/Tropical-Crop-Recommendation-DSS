# Data sources

Datasets used by the crop recommendation DSS are recorded here.

## Core Raw Dataset Inventory

Raw datasets should be downloaded and stored in `/data/raw/` before running scripts, except the last climate dataset which is retrieved from API calls by running the fetch_climate_data script

Additionally, three datasets are included in this repo and used by the program


| Dataset / file | Role in the DSS | Source / publisher | Coverage (years) | Geography | Rows | Columns | Retrieved on | URL |
|---|---|---|---:|---|---:|---:|---|---|
| crops_district_area.csv | Yield prediction | OpenDOSM | 2017-2024 | Malaysia | 103,101 | 6 | 2026-12-01 | [link](https://open.dosm.gov.my/data-catalogue/crops_district_area) |
| crops_district_production.csv | Yield prediction | OpenDOSM | 2017-2024 | Malaysia | 103,101 | 6 | 2026-12-01 | [link](https://open.dosm.gov.my/data-catalogue/crops_district_production) |
| DATA HARGA KOMODITI PILIHAN | revenue calc | FAMA | 2015-2026 | Malaysia | - | - | 2026-01-06 | [link](https://www.fama.gov.my/maklumat-harga-agromakanan-terpilih) |
| EcoCrop_DB.csv | Ecological Suitability | FAE | NA | Global | 2568 | 55 | 2026-09-30 |[link](https://github.com/OpenCLIM/ecocrop/blob/main/EcoCrop_DB.csv) |
| malaysia.district.geoson | Climate/Soil | NA | NA | Malaysia | - | - | 2026-10-17 |[link](https://github.com/mptwaktusolat/jakim.geojson/blob/master/malaysia.district.geojson) |
| API calls | Climate | Openmeteo | NA | Malaysia | - | - | 2026-10-17 |[link](https://open-meteo.com/en/docs/historical-weather-api?) |
| Multiple at 5-15cm (soc, cec, pH, nitrogen, clay) | Soil | isric | NA | Malaysia | - | - | 2026-10-17 |[link](https://files.isric.org/soilgrids/latest/data_aggregated/5000m/) |


### Dataset size and quality (key Malaysian raw datasets)
s
Duplicates were removed first, then missing values, then certain rows excluded


| Value | Area DF | Production DF | Ecocrop | Harga DF | 
|---|---|---|---|---|
|Number of records used| ~30k | ~30k | 66 | 18 | |
|Duplicate records| 0 | 0 | 0 | | |
|Zero/missing values excluded| 58284 (area) | 59,645 (prod)| | |
|Known limitations or caveats| Data aggregated to year and district | same as area | Limited tropical crops | Limited num of crops | |


## Processed Dataset Inventory (Main datasets)

Running the data_processing.py creates the processed datasets. Three key ones are described below:


| Dataset / file | Input dataset(s) | Role in the DSS | Coverage (years) | Rows | Columns |
|---|---|---|---|---|---|
| yield_with_climate_cleaned | Area, production, soil, weather | Yield Prediction | 2017-2024 | 31943 |  |
| ecocrop_matched_cleaned | EcoCrop_DB | Ecological Rules | N/A | 129 |  |
| commodity_prices_2026_annual_average | DATA HARGA KOMODITI PILIHAN  | Revenue estimation | 2026 | 18 | 5 |


### Key Processing steps:
- Merging (inner join) area and production files on district and year to calculate yield. Reduces number of rows to  43,421
- Merging with ecocrop dataset (inner join) reduces rows to approx 30k
- Merging with soil/climate data does not reduce rows
- Outlier removal
- Price data is kept seperate


## Key Variable Information (Final files)

#### yield
Description: production (tonnes) of district divided by production area of district (hectares)

Processing Information: Merged on district and year (inner join)

Values: Numerical (tonnes/hectares)

#### crop_species
Description: The set of crops the DSS considers for recommendation by making yield predictions and considering suitability (and price for a subgroup)

Processing Information: The final list of crop species is achieved by intersecting crops with yield (production/area) information from OpenDOSM (132 unique crops) with ecocrop. Four were manually dropped for other reason. 

Values: 66 remain - banana, durian, cucumber, brinjal, rambutan, pineapple, mustard, sweet_corn, water_spinach, coconut, jackfruit, cempedak, angled_loofah, bitter_gourd, papaya, mango, watermelon, mangosteen, pumpkin, guava, cassava, bottle_gourd, yellow_sugar_cane, langsat, sweet_orange, lemon_grass, ginger, sweet_potato, pomelo, french_bean, duku, ciku, lettuce, dragon_fruit, chinese_chives, turmeric, wax_gourd, spring_onion, coffee, tomato, pulasan, snake_gourd, sago, radish, cabbage, betel_vine, celery, pegaga, roselle, black_pepper, fragrant_lemon_grass, napier_grass, misai_kucing, cekur, chinese_cabbage, winged_yam, great_morinda, tea, asam_jawa, areca_nut, nipa_palm, nutmeg, yam, lime, calamondin lime, starfruit


#### Price
Description: Wholesale 2026 prices from FAMA for Malaysia

Processing: Extracted from excel sheets and matched with 63 crop_species for 18 remaining: banana, calamondin_lime, cassava, cempedak, durian, ginger, guava, jackfruit, lime, mango, papaya, pineapple, pomelo, rambutan, starfruit, sweet_potato, tomato, watermelon

Values: Float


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