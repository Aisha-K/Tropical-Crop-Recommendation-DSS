# Malaysian Crop Recommendation DSS — Starter

A Streamlit starter application for a master's thesis crop-recommendation
Decision Support System (DSS) for tropical regions. This project aims to
cover research gaps by creating a hybrid DSS combining yield prediction, with price estimatation, and ecological suitability  to provide
recommendations to farmers for crops to grow on their soil. Furthermore, it is trained on
Malaysian data to provide a model for tropical climates.

## Design

- Frontend: Streamlit UI (Material Design-inspired theme based on `jmedia65/awesome-streamlit-themes`)
- Backend: models 
    - API calls for weather data
    - ML Yield model (core)
    - Rule-based ecological ecocrop suitability model
    - Basic prica data for revenue

## Requirements

Python 3.10+ is required by current Streamlit releases.

Create and activate a virtual environment:

### Quickstart: Windows CMD

1. Download the required raw data (see ./resources/)

2. Creat a virtual env and install required libraries

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```


2. Run the scripts to process data, and create the model

```
python main.py
```

3. Run the app

Run with ONE of the following commands:

```cmd
streamlit ./streamlit/run app.py
python -m streamlit run ./streamlit/app.py
```



## Theme

The `.streamlit/config.toml` follows the Material Design theme from:

https://github.com/jmedia65/awesome-streamlit-themes/tree/main/material-design

The original theme uses Material Blue-700, Material greys, 4dp-style radius,
and Roboto typography.

This starter intentionally does not copy the original repository's old
dependency list. Dependencies are managed independently so they can be
updated for the DSS.

## Project structure (high-level)

```text
crop_recommendation_dss/
├── .gitignore
├── data/
│   ├── raw/
│   ├── models/
│   └── processed/
├── models/
├── references/
│   └── data_sources.md
├── src/
│   └── [main python sripts]
├── streamlit/
│   ├── .streamlit/
│   ├── app.py
│   ├── pages/
│   ├── static/
│   └── utils/
├── requirements.txt
└── README.md
```

## Future work

- Retrieve crop production/area (yield) data for more recent years, farm-level data, or verifiable data with more information
- Find + incorporate more price data
- Incorporate NPK
- Weather forecasting instead of historical data