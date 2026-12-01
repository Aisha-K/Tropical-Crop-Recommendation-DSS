# Data sources

Datasets used by the crop recommendation DSS are recorded here.

## Core Raw Dataset Inventory

Raw datasets should be downloaded and stored in `/data/raw/` before running scripts, except the last two datasets which is retrieved from API calls by running the fetch_* scripts

Additionally, three datasets are included in this repo and used by the program


| Dataset / file | Role in the DSS | Source / publisher | Coverage (years) | Geography | Rows | Columns | Retrieved on | URL |
|---|---|---|---:|---|---:|---:|---|---|
| crops_district_area.csv | Yield prediction | OpenDOSM | 2017-2024 | Malaysia | 10555 | 6 | 2026-09-30 | [link](https://open.dosm.gov.my/data-catalogue/crops_district_area) |
| crops_district_production.csv | Yield prediction | OpenDOSM | 2017-2024 | Malaysia | 11002 | 6 | 2026-09-30 | [link](https://open.dosm.gov.my/data-catalogue/crops_district_production) |
| DATA HARGA KOMODITI PILIHAN | ROI calculation | FAMA | 2015-2026 | Malaysia | - | - | 2026-01-06 | [link](https://www.fama.gov.my/maklumat-harga-agromakanan-terpilih) |
| EcoCrop_DB.csv | [Suitability] | FAE | NA | NA | 2568 | [fill in] | 2026-09-30 |[link](https://github.com/OpenCLIM/ecocrop/blob/main/EcoCrop_DB.csv) |
| malaysia.district.geoson | [Climate] | NA | NA | NA | - | - | 2026-10-17 |[link](https://github.com/mptwaktusolat/jakim.geojson/blob/master/malaysia.district.geojson) |
| API calls | [Climate] | NA | NA | NA | - | - | 2026-10-17 |[link](https://open-meteo.com/en/docs/historical-weather-api?) |
| Multiple at 5-15cm (soc, cec, pH, nitrogen, clay) | [soil] | NA | NA | NA | - | - | 2026-10-17 |[link](https://files.isric.org/soilgrids/latest/data_aggregated/5000m/) |


### Dataset size and quality

| Value | Dataset 1 | Dataset 2 | Dataset 3 | Dataset 4 | Dataset 5 |
|---|---|---|---|---|---|
|Number of records used| [fill in] | | | | |
|Number of records excluded| | | | | |
|Missing values| 5000 | | | |
|Duplicate records| [fill in] | | |
|Known limitations or caveats|  |  | | |


## Processed Dataset Inventory

Running the data_processing.py  creates the processed datasets. Train.py will still call feature.py to get the feature columns


| Dataset / file | Input dataset(s) | Role in the DSS | Coverage (years) | Rows | Columns | URL |
|---|---|---|---|---|---|---|
| yield_dataset_cleaned | [fill in] | [fill in] | [fill in] | [fill in] | [fill in] |
| ecocrop_matched_cleaned | [fill in] | [fill in] | [fill in] | [fill in] | [fill in] |
| weather_df_annual_cleaned | [fill in] | [fill in] | [fill in] | [fill in] | [fill in] |

## Key Variable Information

| Field / variable | Meaning | Unit | Data type | Missing values (n or %) | Used by the DSS? |
|---|---|---|---|---:|---|
| crop_species | 50 unique crop species | categorical | [fill in] | [fill in] | [yes] |
| yield |  | hectares/tonne | [fill in] | [fill in] | [yes] |


#### Dataset 1: Preparation and transformations

- **Source file format:** [fill in]
- **Cleaning / filtering performed:** [fill in]
- **Unit conversions:** [fill in]
- **Join keys and datasets joined:** [fill in]
- **Derived fields or calculations:** [fill in]
- **Processed output path(s):** [fill in]
- **Script or notebook used:** [fill in]



## Notes

- **Data dictionary location:** [fill in]
- **Reproduction instructions:** [fill in]
- **Contact / maintainer:** [fill in]
