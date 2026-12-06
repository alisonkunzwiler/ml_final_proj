"""Train the weather-aware delay model and export what the dashboard's Weather tab needs.

Run this at the END of modeling_weather.ipynb, after the cells that join origin/destination
weather onto `df` (see README.md for the exact cell). It trains ONE new model: the same depth-8
XGBoost as modeling.ipynb, on the same flight features PLUS the observed weather at the origin and
destination airports (latest report up to 3 h before scheduled departure). It writes:

    artifacts/xgb_d8_weather.json.xz    the fitted booster (XGBoost JSON, lzma-compressed)
    artifacts/weather_meta.json         features, categories, calibration, metrics, ROC, importance
    artifacts/weather_typical.csv       median temperature & wind per airport and month (form defaults)
    artifacts/weather_condition.csv     median measurements when each condition is reported
    artifacts/wx_eda_*.csv              pre-aggregated weather delay rates for the Explore tab

The split (80/20 test, then 10% of train for early stopping, stratified, random_state=42) is the
same as modeling.ipynb, so on the same rows the test set is identical. If the original model
(artifacts/xgb_d8.json.xz) is present and trained on the same number of flights, it is scored on this
test set for a fair "without weather vs. with weather" comparison.
"""
from __future__ import annotations

import json
import lzma
from pathlib import Path

import numpy as np
import pandas as pd

CAT_COLS = ["op_unique_carrier", "origin", "dest"]
FLIGHT_FEATURES = ["op_unique_carrier", "origin", "dest", "month", "day_of_week", "day_of_month",
                   "crs_dep_hour", "crs_arr_hour", "crs_elapsed_time", "distance"]
# snow_depth_cm is left out: it is missing for 99.8% of observations.
WX_VARS = ["wx_thunderstorm", "wx_rain", "wx_snow", "wx_fog", "wx_freezing_precip",
           "wind_speed_ms", "visibility_m", "ceiling_m", "precip_1h_mm", "temp_c"]
WX_FEATURES = [f"{side}_{v}" for side in ("origin", "dest") for v in WX_VARS]
CONDITIONS = {"Thunderstorm": "wx_thunderstorm", "Rain": "wx_rain", "Snow": "wx_snow",
              "Fog": "wx_fog", "Freezing precip": "wx_freezing_precip"}
CAUSES = {"Carrier": "carrier_delay", "Weather": "weather_delay", "NAS (air traffic)": "nas_delay",
          "Security": "security_delay", "Late aircraft": "late_aircraft_delay"}
MODEL_FILE = "xgb_d8_weather.json.xz"
BASE_MODEL_FILE = "xgb_d8.json.xz"
NO_WX = "XGBoost depth 8 (no weather)"
WITH_WX = "XGBoost depth 8 + weather"
LOGIT_WX = "Logistic regression + weather (selected features)"


def _compressed_model(booster) -> bytes:
    return lzma.compress(bytes(booster.save_raw("json")), preset=9 | lzma.PRESET_EXTREME)


def _rates(df: pd.DataFrame, by, min_flights: int = 0) -> pd.DataFrame:
    out = (df.groupby(by, observed=True)
             .agg(flights=("is_delayed", "size"), delay_rate=("is_delayed", "mean"),
                  weather_delay_rate=("weather_delayed", "mean"))
             .reset_index())
    out = out[out["flights"] >= min_flights]
    return out.round({"delay_rate": 5, "weather_delay_rate": 5})


def _binned(flown: pd.DataFrame, side: str, unlimited_m: float) -> pd.DataFrame:
    """Delay rates by binned weather measurement (bins in U.S. units for display)."""
    specs = {
        "Wind speed": (flown[f"{side}_wind_speed_ms"] / 0.44704,
                       [0, 5, 10, 15, 20, 25, np.inf],
                       ["0–5 mph", "5–10", "10–15", "15–20", "20–25", "25+ mph"]),
        "Visibility": (flown[f"{side}_visibility_m"] / 1609.34,
                       [0, 1, 3, 5, 9.5, np.inf],
                       ["< 1 mi", "1–3", "3–5", "5–9.5", "10 mi (clear)"]),
        "Cloud ceiling": (flown[f"{side}_ceiling_m"].where(flown[f"{side}_ceiling_m"] < unlimited_m, np.inf) * 3.28084,
                          [0, 500, 1000, 3000, 10000, 1e9, np.inf],
                          ["< 500 ft", "500–1k", "1k–3k", "3k–10k", "10k+ ft", "No ceiling"]),
        "Temperature": (flown[f"{side}_temp_c"] * 9 / 5 + 32,
                        [-np.inf, 20, 32, 50, 70, 90, np.inf],
                        ["< 20°F", "20–32", "32–50", "50–70", "70–90", "90+°F"]),
        "Precipitation": (flown[f"{side}_precip_1h_mm"] / 25.4,
                          [-np.inf, 1e-9, 0.1, 0.25, np.inf],
                          ["No precip", "≤ 0.1 in/h", "0.1–0.25", "> 0.25 in/h"]),
    }
    parts = []
    for name, (vals, edges, labels) in specs.items():
        b = pd.cut(vals, edges, labels=labels, right=False)
        r = _rates(flown.assign(bin=b), "bin")
        r["order"] = r["bin"].cat.codes
        r["bin"] = r["bin"].astype(str)
        r.insert(0, "variable", name)
        parts.append(r)
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "side", side)
    return out


def _conditions(flown: pd.DataFrame, side: str) -> pd.DataFrame:
    cols = [f"{side}_{c}" for c in CONDITIONS.values()]
    d = flown.dropna(subset=cols)
    flags = d[cols].eq(1)
    rows = []
    groups = {label: flags[f"{side}_{c}"] for label, c in CONDITIONS.items()}
    groups["None reported"] = ~flags.any(axis=1)
    for label, mask in groups.items():
        s = d.loc[mask]
        rows.append({"side": side, "condition": label, "flights": int(len(s)),
                     "delay_rate": round(float(s["is_delayed"].mean()), 5),
                     "weather_delay_rate": round(float(s["weather_delayed"].mean()), 5)})
    return pd.DataFrame(rows)


def export_weather_artifacts(
    df: pd.DataFrame,
    out_dir: str | Path = "flight_dashboard/artifacts",
    cluster_summary: pd.DataFrame | None = None,
    n_estimators: int = 2000,
    max_mb: float = 45.0,
    sample: int | None = None,
    logit_proba=None,
    logit_y_test=None,
    logit_features: list[str] | None = None,
) -> None:
    """
    df               the notebook's flight frame after the weather join: needs origin_*/dest_* weather
                     columns, is_delayed, the five *_delay cause columns, cancelled, diverted,
                     crs_dep_time, crs_arr_time and the flight features. Cancelled/diverted rows are
                     dropped here (same population as modeling.ipynb).
    cluster_summary  optional: the K-means cluster table from the notebook, shown in the Explore tab
    n_estimators     maximum trees (early stopping usually ends sooner)
    sample           optional: train on a random subset of N flights (faster; for a quick test run)
    logit_proba      optional: the notebook's feature-selected weather logistic regression test-set
                     probabilities (`y_prob`). Its split matches this one, so it joins the comparison.
    logit_y_test     optional: the notebook's `y_test`, used to check the test sets line up
    logit_features   optional: the features it kept (`selected_features`), shown in the dashboard
    """
    import xgboost as xgb
    from sklearn.isotonic import IsotonicRegression
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score, roc_curve)
    from sklearn.model_selection import train_test_split

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    flown = df[(df["cancelled"] == 0) & (df["diverted"] == 0)].reset_index(drop=True)
    flown = flown.assign(
        crs_dep_hour=(flown["crs_dep_time"] % 2400 // 100).astype("int8"),
        crs_arr_hour=(flown["crs_arr_time"] % 2400 // 100).astype("int8"),
        weather_delayed=(flown["weather_delay"].fillna(0) > 0).astype("int8"),
    )
    for c in WX_FEATURES:
        flown[c] = flown[c].astype("float32")
    unlimited_m = float(np.nanmax(flown["origin_ceiling_m"]))  # ISD code for "no ceiling" (22,000 m)

    # --- Train -------------------------------------------------------------------
    features = FLIGHT_FEATURES + WX_FEATURES
    X = flown[features].copy()
    for c in CAT_COLS:
        X[c] = X[c].astype(str).astype("category")
    y = flown["is_delayed"]
    if sample:
        X, y = X.sample(n=sample, random_state=42), y.sample(n=sample, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.1, stratify=y_train,
                                                random_state=42)
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    model = xgb.XGBClassifier(
        n_estimators=n_estimators, max_depth=8, learning_rate=0.1,
        tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
        scale_pos_weight=spw, eval_metric="auc", early_stopping_rounds=50,
        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42,
    )
    print(f"Training on {len(X_tr):,} flights with {len(features)} features "
          f"({len(WX_FEATURES)} weather)…")
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    print(f"  {model.best_iteration + 1} trees, validation AUC {model.best_score:.4f}")

    booster = model.get_booster()[: model.best_iteration + 1]
    blob = _compressed_model(booster)
    n_keep = model.best_iteration + 1
    while len(blob) / 1e6 > max_mb:
        n_keep = max(1, int(n_keep * max_mb / (len(blob) / 1e6) * 0.97))
        booster = booster[:n_keep]
        blob = _compressed_model(booster)
    (out / MODEL_FILE).write_bytes(blob)
    print(f"  Saved {n_keep} trees, {len(blob) / 1e6:.1f} MB -> {out / MODEL_FILE}")

    dm = lambda Xp: xgb.DMatrix(Xp, enable_categorical=True)
    raw_val = booster.predict(dm(X_val))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_val, np.asarray(y_val))
    wx_test = booster.predict(dm(X_test))

    # --- Baseline: the original no-weather model on the SAME test set -----------------
    test_scores = {}
    base_path, base_meta_path = out / BASE_MODEL_FILE, out / "meta.json"
    if base_path.exists() and base_meta_path.exists() and not sample:
        base_meta = json.loads(base_meta_path.read_text())
        if base_meta.get("n_flights") == len(flown):
            base = xgb.Booster()
            base.load_model(bytearray(lzma.decompress(base_path.read_bytes())))
            Xb = X_test[base_meta["features"]].copy()
            for c in CAT_COLS:
                Xb[c] = pd.Categorical(Xb[c].astype(str), categories=base_meta["categories"][c])
            test_scores[NO_WX] = base.predict(dm(Xb))
        else:
            print(f"  Skipping baseline comparison: original model used {base_meta.get('n_flights'):,} "
                  f"flights, this frame has {len(flown):,}, so the test sets would differ.")
    test_scores[WITH_WX] = wx_test

    def summarize(s):
        c = (s >= 0.5).astype(int)
        return {"ROC AUC": roc_auc_score(y_test, s), "Accuracy": accuracy_score(y_test, c),
                "Precision": precision_score(y_test, c, zero_division=0),
                "Recall": recall_score(y_test, c), "F1": f1_score(y_test, c),
                "Avg precision": average_precision_score(y_test, s)}

    model_table = pd.DataFrame({n: summarize(s) for n, s in test_scores.items()}).round(4)
    print(model_table.to_string())
    roc = {}
    for n, s in test_scores.items():
        fpr, tpr, _ = roc_curve(y_test, s)
        idx = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
        roc[n] = {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}

    gain = pd.Series(booster.get_score(importance_type="total_gain"))
    importance = (gain / gain.sum()).sort_values(ascending=False).round(4).to_dict()

    meta = {
        "features": features,
        "flight_features": FLIGHT_FEATURES,
        "weather_features": WX_FEATURES,
        "categories": {c: [str(v) for v in X[c].cat.categories] for c in CAT_COLS},
        "calibration": {"x": iso.X_thresholds_.round(6).tolist(), "y": iso.y_thresholds_.round(6).tolist()},
        "model_file": MODEL_FILE,
        "n_trees": int(n_keep),
        "xgboost_version": xgb.__version__,
        "n_flights": int(len(flown)),
        "n_trained_on": int(len(X)),
        "base_rate": float(flown["is_delayed"].mean()),
        "weather_delay_rate": float(flown["weather_delayed"].mean()),
        "weather_coverage": float(flown["origin_temp_c"].notna().mean()),
        "ceiling_unlimited_m": unlimited_m,
        "model_table": model_table.to_dict(),
        "roc": roc,
        "importance": importance,
    }
    (out / "weather_meta.json").write_text(json.dumps(meta, indent=1))

    # --- Defaults for the form ------------------------------------------------------
    typical = (flown.groupby(["origin", "month"], observed=True)
                    .agg(temp_c=("origin_temp_c", "median"), wind_speed_ms=("origin_wind_speed_ms", "median"))
                    .reset_index().rename(columns={"origin": "airport"}).dropna())
    typical["airport"] = typical["airport"].astype(str)
    typical.round(2).to_csv(out / "weather_typical.csv", index=False)

    num = ["wind_speed_ms", "visibility_m", "ceiling_m", "precip_1h_mm", "temp_c"]
    o = {v: flown[f"origin_{v}"] for v in WX_VARS}
    cond_rows = []
    clear = ~pd.concat([o[c].eq(1) for c in CONDITIONS.values()], axis=1).any(axis=1)
    for label, mask in [("Clear", clear)] + [(lbl, o[c].eq(1)) for lbl, c in CONDITIONS.items()]:
        row = {"condition": label}
        for v in num:
            med = o[v][mask].median()
            row[v] = 0.0 if pd.isna(med) else float(med)
        cond_rows.append(row)
    pd.DataFrame(cond_rows).round(2).to_csv(out / "weather_condition.csv", index=False)

    # --- EDA aggregates ---------------------------------------------------------------
    delayed = flown.loc[flown["is_delayed"] == 1, list(CAUSES.values())].fillna(0)
    pd.DataFrame({"cause": list(CAUSES), "share": (delayed > 0).mean().round(5).values}
                 ).to_csv(out / "wx_eda_causes.csv", index=False)
    pd.concat([_conditions(flown, "origin"), _conditions(flown, "dest")]
              ).to_csv(out / "wx_eda_conditions.csv", index=False)
    pd.concat([_binned(flown, "origin", unlimited_m), _binned(flown, "dest", unlimited_m)]
              ).to_csv(out / "wx_eda_bins.csv", index=False)
    _rates(flown, "month").to_csv(out / "wx_eda_month.csv", index=False)
    _rates(flown, "op_unique_carrier").to_csv(out / "wx_eda_carrier.csv", index=False)
    _rates(flown, "origin", min_flights=1000).to_csv(out / "wx_eda_origin.csv", index=False)
    if cluster_summary is not None:
        cluster_summary.reset_index().round(2).to_csv(out / "wx_eda_clusters.csv", index=False)

    if logit_proba is not None and logit_y_test is not None and not sample:
        if len(logit_y_test) == len(y_test) and np.array_equal(np.asarray(logit_y_test), y_test.to_numpy()):
            add_weather_logit(logit_proba, logit_y_test, logit_features, out_dir=out)
        else:
            print("  Skipping the logistic regression: its test set doesn't line up with this one.")
    print(f"Wrote weather artifacts to {out.resolve()}")


def _metrics_and_roc(y_true, s):
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                                 recall_score, roc_auc_score, roc_curve)
    c = (s >= 0.5).astype(int)
    metrics = {"ROC AUC": roc_auc_score(y_true, s), "Accuracy": accuracy_score(y_true, c),
               "Precision": precision_score(y_true, c, zero_division=0), "Recall": recall_score(y_true, c),
               "F1": f1_score(y_true, c), "Avg precision": average_precision_score(y_true, s)}
    fpr, tpr, _ = roc_curve(y_true, s)
    idx = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
    return ({k: round(float(v), 4) for k, v in metrics.items()},
            {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()})


def add_weather_logit(
    logit_proba,
    logit_y_test,
    logit_features: list[str] | None = None,
    out_dir: str | Path = "flight_dashboard/artifacts",
) -> None:
    """Add the notebook's feature-selected weather logistic regression to the Model comparison tab,
    WITHOUT retraining anything: appends its test-set metrics and ROC curve to weather_meta.json.

    logit_proba     test-set probabilities (`y_prob` in modeling_weather.ipynb)
    logit_y_test    the matching labels (`y_test`). The notebook splits the same flights with the same
                    80/20 stratified split (random_state=42) as the XGBoost models, so the test sets match.
    logit_features  the features it kept (`selected_features`)
    """
    path = Path(out_dir) / "weather_meta.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run export_weather_artifacts first.")
    meta = json.loads(path.read_text())
    y = np.asarray(logit_y_test)
    p = np.asarray(logit_proba, dtype=float)
    if len(y) != len(p):
        raise ValueError(f"{len(p):,} probabilities but {len(y):,} labels.")
    expected = int(round(meta["n_trained_on"] * 0.2))
    if abs(len(y) - expected) > 1:
        raise ValueError(f"Test set has {len(y):,} flights; the weather XGBoost's has about {expected:,}, "
                         "so they aren't the same split.")
    metrics, roc = _metrics_and_roc(y, p)
    for row, v in metrics.items():
        meta["model_table"].setdefault(LOGIT_WX, {})[row] = v
    meta["roc"][LOGIT_WX] = roc
    meta["logit_features"] = list(logit_features) if logit_features is not None else None
    path.write_text(json.dumps(meta, indent=1))
    print(f"Added {LOGIT_WX} to {path} (ROC AUC {metrics['ROC AUC']:.4f})")
