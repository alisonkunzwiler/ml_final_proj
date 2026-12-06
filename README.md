# ml_final_proj

Predicting US flight delays from 2024 BTS flight data. A flight counts as delayed when it arrived 15+ minutes late (any BTS delay cause recorded). Test the dashboard at this link https://ml-flight-dashboard.streamlit.app

## Repo structure

```
ml_final_proj/
├── eda.ipynb                 data download, cleaning, exploratory plots
├── modeling.ipynb            delay models (logistic regression and XGBoost)
├── modeling_weather.ipynb    joins hourly airport weather, weather-based models, K-means
├── flight_dashboard/         Streamlit dashboard (see its README)
│   ├── app.py
│   ├── export_artifacts.py           writes the main model's files from modeling.ipynb
│   ├── export_weather_artifacts.py   trains and writes the weather model from modeling_weather.ipynb
│   └── artifacts/                    saved models and summary tables the app loads
├── data/                     downloaded parquet files (not in git, created by eda.ipynb)
└── ai_statement              how AI was used in this project
```

## Notebooks

- eda.ipynb: downloads the flight data from Kaggle, cleans it, saves `data/flight_data_2024_clean.parquet`, and plots delay rates by carrier, airport, hour, month and day.
- modeling.ipynb: logistic regression (airport one-hot, airport size bins, no airports, interaction terms) and XGBoost (depth 1 vs. depth 8). The depth-8 XGBoost model is the final model.
- modeling_weather.ipynb: adds origin and destination weather to each flight, fits a logistic regression with feature selection, clusters delayed flights with K-means, and exports a weather-aware XGBoost model.

## How to run

1. Run eda.ipynb to download and clean the data.
2. Run modeling.ipynb, then modeling_weather.ipynb. The last cell of each exports files to `flight_dashboard/artifacts/`.
3. Start the dashboard:
   ```bash
   cd flight_dashboard
   pip install -r requirements.txt
   streamlit run app.py
   ```
