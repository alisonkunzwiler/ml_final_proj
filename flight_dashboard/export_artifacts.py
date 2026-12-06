"""Export everything the Streamlit dashboard needs from modeling.ipynb.

Run this at the END of the notebook (see README.md for the exact cell). It writes
small files to ./artifacts so the app never needs the 7M-row parquet or any retraining:

    artifacts/xgb_d8.json.xz      the fitted depth-8 XGBoost booster (XGBoost JSON, lzma-compressed)
    artifacts/meta.json           feature list, categories, calibration, metrics, ROC, importance
    artifacts/routes.csv          valid carrier/origin/dest combos + typical distance & scheduled time
    artifacts/eda_*.csv           pre-aggregated delay rates for the explore tab
"""
from __future__ import annotations

import json
import lzma
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_curve

CAT_COLS = ["op_unique_carrier", "origin", "dest"]
MODEL_FILE = "xgb_d8.json.xz"


def _compressed_model(booster) -> bytes:
    """Booster -> lzma-compressed XGBoost JSON bytes. Lossless; the depth-8 model shrinks ~8x."""
    return lzma.compress(bytes(booster.save_raw("json")), preset=9 | lzma.PRESET_EXTREME)


def _rate(df: pd.DataFrame, by, min_flights: int = 0) -> pd.DataFrame:
    out = (df.groupby(by, observed=True)["is_delayed"]
             .agg(flights="size", delay_rate="mean")
             .reset_index())
    out = out[out["flights"] >= min_flights]
    out["delay_rate"] = out["delay_rate"].round(5)
    return out


def export_artifacts(
    df: pd.DataFrame,
    xgb_model,
    xgb_features: list[str],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    y_test: pd.Series,
    scores: dict[str, np.ndarray],
    model_table: pd.DataFrame,
    airport_table: pd.DataFrame,
    out_dir: str | Path = "artifacts",
    n_trees: int | None = None,
    max_mb: float = 45.0,
    delay_definition: str = "arrived 15+ minutes late",
) -> None:
    """
    df             cleaned modeling frame (needs crs_dep_hour, crs_arr_hour columns, like the notebook has)
    xgb_model      fitted depth-8 XGBClassifier (xgb_d8)
    xgb_features   feature list the model was trained on
    X_val, y_val   the early-stopping validation split (used to calibrate probabilities)
    y_test         test labels
    scores         {"Logistic regression": proba, "XGBoost depth 1 (no interactions)": d1_proba,
                    "XGBoost depth 8 (interactions)": d8_proba}  - test-set scores, for ROC curves
    model_table    the 3-model comparison table (columns = models, rows = metrics)
    airport_table  the airport one-hot / size bins / none comparison table
    n_trees        optionally keep only the first N trees
    max_mb         size limit for the model file (GitHub warns over 50 MB and rejects over 100 MB). The model is
                   saved lzma-compressed, which is lossless and normally enough on its own; if it is
                   still too big, trailing trees are dropped until it fits and the AUC cost is printed.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    import xgboost as xgb
    from sklearn.metrics import roc_auc_score

    booster = xgb_model.get_booster()
    best = getattr(xgb_model, "best_iteration", None)
    total = (best + 1) if best is not None else booster.num_boosted_rounds()
    n_keep = min(n_trees or total, total)
    blob = _compressed_model(booster[:n_keep])
    full_mb = len(blob) / 1e6
    while len(blob) / 1e6 > max_mb:
        # Tree size is roughly constant, so scale the tree count to the budget (with 3% headroom).
        n_keep = max(1, int(n_keep * max_mb / (len(blob) / 1e6) * 0.97))
        blob = _compressed_model(booster[:n_keep])
    booster = booster[:n_keep]
    (out / MODEL_FILE).write_bytes(blob)
    for old in ("xgb_d8.ubj", "xgb_d8.ubj.xz"):  # remove UBJSON copies from older exports
        (out / old).unlink(missing_ok=True)
    print(f"Model: {n_keep} of {total} trees, {len(blob) / 1e6:.1f} MB compressed "
          f"({len(booster.save_raw('json')) / 1e6:.0f} MB uncompressed) -> {out / MODEL_FILE}")
    if n_keep < total and n_trees is None:
        dv = lambda b: b.predict(xgb.DMatrix(X_val[xgb_features], enable_categorical=True))
        full_auc = roc_auc_score(y_val, dv(xgb_model.get_booster()[:total]))
        print(f"  Trimmed to fit {max_mb:g} MB (all {total} trees = {full_mb:.1f} MB). Validation AUC "
              f"{full_auc:.4f} -> {roc_auc_score(y_val, dv(booster)):.4f}")

    # --- Probability calibration -------------------------------------------------
    # The model is trained with scale_pos_weight, so raw scores overstate delay risk.
    # Isotonic regression on held-out validation data maps scores back to real-world rates.
    Xv = X_val[xgb_features]
    raw_val = booster.predict(xgb.DMatrix(Xv, enable_categorical=True))
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw_val, np.asarray(y_val))
    calibration = {"x": iso.X_thresholds_.round(6).tolist(), "y": iso.y_thresholds_.round(6).tolist()}

    # --- Categories & encodings --------------------------------------------------
    categories = {}
    for c in CAT_COLS:
        col = Xv[c]
        cats = col.cat.categories if str(col.dtype) == "category" else sorted(df[c].dropna().unique())
        categories[c] = [str(x) for x in cats]

    # --- ROC curves (downsampled) ------------------------------------------------
    roc = {}
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_test, s)
        idx = np.unique(np.linspace(0, len(fpr) - 1, 300).astype(int))
        roc[name] = {"fpr": fpr[idx].round(4).tolist(), "tpr": tpr[idx].round(4).tolist()}

    # --- Feature importance (share of total gain) --------------------------------
    gain = pd.Series(booster.get_score(importance_type="total_gain"))
    importance = (gain / gain.sum()).sort_values(ascending=False).round(4).to_dict()

    meta = {
        "features": list(xgb_features),
        "categories": categories,
        "calibration": calibration,
        "model_file": MODEL_FILE,
        "n_trees": int(n_keep),
        "xgboost_version": xgb.__version__,
        "n_flights": int(len(df)),
        "base_rate": float(df["is_delayed"].mean()),
        "always_on_time_accuracy": float(1 - y_test.mean()),
        "delay_definition": delay_definition,
        "dow_min": int(df["day_of_week"].astype(int).min()),  # 1 => BTS style Mon=1..Sun=7
        "model_table": model_table.round(4).to_dict(),
        "airport_table": airport_table.round(4).to_dict(),
        "roc": roc,
        "importance": importance,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    # --- Route lookup for the predictor form -------------------------------------
    routes = (df.groupby(CAT_COLS, observed=True)
                .agg(flights=("is_delayed", "size"),
                     distance=("distance", "median"),
                     crs_elapsed_time=("crs_elapsed_time", "median"))
                .reset_index())
    routes = routes[routes["flights"] >= 20]
    for c in CAT_COLS:
        routes[c] = routes[c].astype(str)
    routes.round(1).to_csv(out / "routes.csv", index=False)

    # --- EDA aggregates ----------------------------------------------------------
    _rate(df, "month").to_csv(out / "eda_month.csv", index=False)
    _rate(df, "day_of_week").to_csv(out / "eda_dow.csv", index=False)
    _rate(df, "crs_dep_hour").to_csv(out / "eda_hour.csv", index=False)
    _rate(df, "op_unique_carrier").to_csv(out / "eda_carrier.csv", index=False)
    _rate(df, ["day_of_week", "crs_dep_hour"]).to_csv(out / "eda_dow_hour.csv", index=False)
    _rate(df, ["month", "crs_dep_hour"]).to_csv(out / "eda_month_hour.csv", index=False)
    _rate(df, "origin", min_flights=1000).to_csv(out / "eda_origin.csv", index=False)
    _rate(df, "dest", min_flights=1000).to_csv(out / "eda_dest.csv", index=False)

    total_mb = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    print(f"Wrote {len(list(out.iterdir()))} files to {out.resolve()} ({total_mb:.1f} MB total)")
