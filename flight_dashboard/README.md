# Flight Delay Predictor (Streamlit dashboard)

Interactive dashboard for the flight-delay modeling project: predict a flight's delay risk,
compare the models, and explore 2024 delay patterns.

## Folder layout

```
flight_dashboard/
  app.py                  the Streamlit app
  export_artifacts.py     writes the files the app needs (run from the notebook)
  requirements.txt
  .streamlit/config.toml
  artifacts/              created by the export (model + small CSV/JSON files)
```

Put this folder next to `modeling.ipynb` (or copy `export_artifacts.py` beside the notebook).

## 1. Export from the notebook

The last cell of `modeling.ipynb` ("Export for the dashboard") does this. Run the notebook top to
bottom (or at least through the XGBoost and airport-bin sections), then run that cell. It reuses
variables already in memory, so nothing is retrained:

```python
import sys; sys.path.insert(0, "flight_dashboard")
from export_artifacts import export_artifacts

# (not named `scores`: that is the metrics helper defined in the interactions section)
test_scores = {
    "Logistic regression": proba,
    "XGBoost depth 1 (no interactions)": d1_proba,
    "XGBoost depth 8 (interactions)": d8_proba,
}
model_table = pd.concat([summarize_ap(n, s) for n, s in test_scores.items()], axis=1)
airport_table = pd.concat([s_onehot, s_binned, s_none], axis=1)

export_artifacts(
    df=df, xgb_model=xgb_d8, xgb_features=xgb_features,
    X_val=X_val, y_val=y_val, y_test=y_test,
    scores=test_scores, model_table=model_table, airport_table=airport_table,
    out_dir="flight_dashboard/artifacts",
    delay_definition="arrived 15+ minutes late",  # is_delayed = any BTS delay cause recorded (15+ min late)
)
```

**Model file format and size.** Models are saved in XGBoost's JSON format (no UBJSON). The depth-8
model (~2,000 trees) is about 128 MB as plain JSON, which is over GitHub's 100 MB file limit, so the
export writes `artifacts/xgb_d8.json.xz`: the same JSON, lzma-compressed. This is lossless (predictions
are identical) and shrinks the file about 8x, to about 16 MB. The app decompresses it in memory when it
starts. As a safety net, if the compressed file would exceed `max_mb` (default 45, below GitHub's 50 MB
warning), the export drops trailing trees until it fits and prints the validation-AUC cost. `n_trees=`
lets you cap the tree count yourself.

The export prints the tree count and file size, for example
`Model: 1994 of 1994 trees, 16.1 MB compressed (128 MB uncompressed)`.

## 1b. Export the weather model (Predict with weather tab)

The **Predict with weather** tab and the weather section of **Explore the data** use a second model:
the same depth-8 XGBoost on the same flight features, **plus** the weather reported at the origin and
destination (thunderstorm / rain / snow / fog / freezing-precip flags, wind, visibility, cloud ceiling,
precipitation, temperature; latest report up to 3 h before scheduled departure). Until it is exported,
those sections show these instructions and the rest of the dashboard works as before.

Run `modeling_weather.ipynb` through the weather join and K-means cells, then its last cell
("Export weather model for the dashboard"). Unlike the original export, this one **trains** the model:

```python
import sys; sys.path.insert(0, "flight_dashboard")
from export_weather_artifacts import export_weather_artifacts
export_weather_artifacts(df, out_dir="flight_dashboard/artifacts", cluster_summary=cluster_summary)
```

It writes `xgb_d8_weather.json.xz`, `weather_meta.json`, `weather_typical.csv`, `weather_condition.csv`
and `wx_eda_*.csv`. It uses the same split as `modeling.ipynb` and, when the frame has the same number of
flights as the original export, scores the original model on the same test set for a fair
"without vs. with weather" comparison. Pass `sample=200_000` for a quick trial run.

To add the notebook's feature-selected **logistic regression + weather** to the **Model comparison** tab,
run the next cell too. It doesn't retrain anything; it saves that model's test-set metrics and ROC curve
into `weather_meta.json`:

```python
from export_weather_artifacts import add_weather_logit
add_weather_logit(y_prob, y_test, selected_features, out_dir="flight_dashboard/artifacts")
```

## 2. Run locally

```bash
cd flight_dashboard
pip install -r requirements.txt
streamlit run app.py
```

## 3. Push to GitHub / deploy

`flight_dashboard/` lives inside the project repo, so commit it with the rest of the project
(`data/` stays ignored):

```bash
git add flight_dashboard .gitignore modeling.ipynb
git commit -m "Flight delay dashboard"
git push
```

`artifacts/` is committed on purpose so the deployed app has the model. To host for free, connect the
repo at share.streamlit.io and set the main file path to `flight_dashboard/app.py`
(Streamlit Cloud uses the `requirements.txt` next to it).
