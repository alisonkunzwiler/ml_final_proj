"""Flight delay dashboard (Streamlit). Run with:  streamlit run app.py"""
from __future__ import annotations

import json
import lzma
from datetime import date
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

ART = Path(__file__).parent / "artifacts"
ACCENT = "#2563eb"
MUTED = "#94a3b8"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CAT_COLS = ["op_unique_carrier", "origin", "dest"]

# Best-effort display names; unknown codes fall back to the code itself.
CARRIERS = {
    "9E": "Endeavor Air", "AA": "American", "AS": "Alaska", "B6": "JetBlue", "C5": "CommuteAir",
    "DL": "Delta", "F9": "Frontier", "G4": "Allegiant", "G7": "GoJet", "HA": "Hawaiian",
    "MQ": "Envoy Air", "NK": "Spirit", "OH": "PSA Airlines", "OO": "SkyWest", "QX": "Horizon",
    "UA": "United", "WN": "Southwest", "YV": "Mesa", "YX": "Republic", "ZW": "Air Wisconsin",
}


def carrier_label(code: str) -> str:
    return f"{CARRIERS[code]} ({code})" if code in CARRIERS else code


st.set_page_config(page_title="Flight Delay Predictor", page_icon="✈️", layout="wide")


# --------------------------------------------------------------------------- loading
# Each loader takes the file's modification time so a re-export is picked up on refresh
# instead of being served from Streamlit's cache.
def mtime(name: str) -> float:
    return (ART / name).stat().st_mtime


@st.cache_resource(show_spinner="Loading model…")
def load_model(name: str, version: float):
    """The booster is stored as lzma-compressed UBJSON to stay under GitHub's 100 MB file limit."""
    path = ART / name
    booster = xgb.Booster()
    booster.load_model(bytearray(lzma.decompress(path.read_bytes())) if path.suffix == ".xz" else path)
    return booster


@st.cache_data
def load_meta(version: float) -> dict:
    return json.loads((ART / "meta.json").read_text())


@st.cache_data
def load_routes(version: float) -> pd.DataFrame:
    return pd.read_csv(ART / "routes.csv")


@st.cache_data
def read_eda(name: str, version: float) -> pd.DataFrame:
    return pd.read_csv(ART / f"eda_{name}.csv")


def load_eda(name: str) -> pd.DataFrame:
    return read_eda(name, mtime(f"eda_{name}.csv"))


if not (ART / "meta.json").exists():
    st.error("No model artifacts found. Run the export cell at the end of modeling.ipynb first "
             "(see README.md), then refresh this page.")
    st.stop()

meta = load_meta(mtime("meta.json"))
MODEL_FILE = meta.get("model_file", "xgb_d8.ubj")
if not (ART / MODEL_FILE).exists():
    st.error(f"artifacts/{MODEL_FILE} is missing. Re-run the export cell at the end of "
             "modeling.ipynb (see README.md), then refresh this page.")
    st.stop()
routes = load_routes(mtime("routes.csv"))
booster = load_model(MODEL_FILE, mtime(MODEL_FILE))
BASE = meta["base_rate"]
DOW_MIN = meta["dow_min"]
cal_x, cal_y = np.array(meta["calibration"]["x"]), np.array(meta["calibration"]["y"])


def score(rows: pd.DataFrame) -> np.ndarray:
    """Calibrated delay probability for each row."""
    X = rows[meta["features"]].copy()
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c], categories=meta["categories"][c])
    raw = booster.predict(xgb.DMatrix(X, enable_categorical=True))
    return np.interp(raw, cal_x, cal_y)


def make_rows(base: dict, **sweeps) -> pd.DataFrame:
    """Repeat one flight, varying one or more columns (each given as a list)."""
    n = len(next(iter(sweeps.values())))
    rows = pd.DataFrame([base] * n)
    for col, vals in sweeps.items():
        rows[col] = vals
    return rows


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


# --------------------------------------------------------------------------- header
st.title("✈️ Flight Delay Predictor")
st.caption(
    f"Machine-learning models trained on {meta['n_flights']:,} U.S. domestic flights from 2024. "
    f"A flight counts as delayed if it {meta['delay_definition']}. "
    f"Overall, {pct(BASE)} of flights were delayed."
)

tab_predict, tab_models, tab_explore, tab_about = st.tabs(
    ["🎯 Predict a flight", "📊 Model comparison", "🔎 Explore the data", "ℹ️ About"]
)

# =========================================================================== PREDICT
with tab_predict:
    st.subheader("How likely is this flight to be delayed?")
    st.markdown("Only information available **before departure** is used, so this is a "
                "forecast, not a live status check.")

    left, right = st.columns([1, 1.25], gap="large")

    with left:
        carriers = sorted(routes["op_unique_carrier"].unique())
        carrier = st.selectbox("Airline", carriers, format_func=carrier_label,
                               index=carriers.index("DL") if "DL" in carriers else 0)
        r1 = routes[routes["op_unique_carrier"] == carrier]
        origins = sorted(r1["origin"].unique())
        origin = st.selectbox("From", origins, index=origins.index("ATL") if "ATL" in origins else 0)
        r2 = r1[r1["origin"] == origin]
        dests = sorted(r2["dest"].unique())
        dest = st.selectbox("To", dests, index=0)
        route = r2[r2["dest"] == dest].iloc[0]

        flight_date = st.date_input("Date", value=date(2024, 7, 4),
                                    help="The model learned 2024 patterns, so other years are treated "
                                         "as if they had the same seasonal and weekday effects.")
        dep_hour = st.select_slider("Scheduled departure hour", options=list(range(24)), value=17,
                                    format_func=lambda h: f"{h:02d}:00")
        default_arr = (dep_hour + round(route["crs_elapsed_time"] / 60)) % 24
        arr_hour = st.select_slider(
            "Scheduled arrival hour (local time at destination)", options=list(range(24)),
            value=int(default_arr), format_func=lambda h: f"{h:02d}:00",
            key=f"arr_{carrier}_{origin}_{dest}_{dep_hour}",
            help="Pre-filled from the typical flight time on this route. Adjust if the schedule "
                 "crosses time zones.")
        st.caption(f"Typical for this route: {route['distance']:.0f} miles, "
                   f"{route['crs_elapsed_time']:.0f} min scheduled · {int(route['flights']):,} flights in 2024")

    dow = flight_date.isoweekday() if DOW_MIN == 1 else flight_date.weekday()
    flight = {
        "op_unique_carrier": carrier, "origin": origin, "dest": dest,
        "month": flight_date.month, "day_of_week": dow, "day_of_month": flight_date.day,
        "crs_dep_hour": dep_hour, "crs_arr_hour": arr_hour,
        "crs_elapsed_time": float(route["crs_elapsed_time"]), "distance": float(route["distance"]),
    }
    prob = float(score(pd.DataFrame([flight]))[0])

    with right:
        c1, c2 = st.columns(2)
        c1.metric("Chance of delay", pct(prob))
        diff = prob - BASE
        c2.metric("vs. average flight", f"{BASE * 100:.1f}%",
                  delta=f"{diff * 100:+.1f} pts", delta_color="inverse")
        st.progress(min(max(prob, 0.0), 1.0))
        if prob < BASE * 0.8:
            st.success("Lower-than-typical delay risk.")
        elif prob > BASE * 1.25:
            st.warning("Higher-than-typical delay risk.")
        else:
            st.info("Close to the typical delay risk.")

        st.markdown("##### What if only one thing changed?")
        which = st.radio("Vary", ["Departure hour", "Month", "Day of week"], horizontal=True,
                         label_visibility="collapsed")
        if which == "Departure hour":
            xs = list(range(24))
            arr = [(h + arr_hour - dep_hour) % 24 for h in xs]  # keep the chosen arrival offset
            sweep = make_rows(flight, crs_dep_hour=xs, crs_arr_hour=arr)
            labels = [f"{h:02d}" for h in xs]; cur = f"{dep_hour:02d}"; xt = "Departure hour"
        elif which == "Month":
            xs = list(range(1, 13)); sweep = make_rows(flight, month=xs)
            labels = MONTHS; cur = MONTHS[flight_date.month - 1]; xt = "Month"
        else:
            xs = list(range(DOW_MIN, DOW_MIN + 7)); sweep = make_rows(flight, day_of_week=xs)
            labels = DAYS; cur = DAYS[dow - DOW_MIN]; xt = "Day of week"
        chart_df = pd.DataFrame({"x": labels, "prob": score(sweep)})
        chart_df["selected"] = chart_df["x"] == cur
        bars = alt.Chart(chart_df).mark_bar().encode(
            x=alt.X("x:N", sort=labels, title=xt, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("prob:Q", title="Chance of delay", axis=alt.Axis(format="%")),
            color=alt.condition("datum.selected", alt.value(ACCENT), alt.value(MUTED)),
            tooltip=[alt.Tooltip("x:N", title=xt), alt.Tooltip("prob:Q", title="Chance", format=".1%")],
        )
        rule = alt.Chart(pd.DataFrame({"y": [BASE]})).mark_rule(strokeDash=[4, 4], color="#ef4444").encode(y="y:Q")
        st.altair_chart((bars + rule).properties(height=260), width="stretch")
        st.caption("Dashed line = average flight. Blue bar = your selection.")

# =========================================================================== MODELS
with tab_models:
    mt = pd.DataFrame(meta["model_table"])
    names = list(mt.columns)
    st.subheader("Do interactions between features matter?")
    d1 = next(n for n in names if "depth 1" in n)
    d8 = next(n for n in names if "depth 8" in n)
    lr = next(n for n in names if "Logistic" in n)

    k1, k2, k3 = st.columns(3)
    k1.metric("Logistic regression · ROC AUC", f"{mt.loc['ROC AUC', lr]:.3f}")
    k2.metric("XGBoost, no interactions · ROC AUC", f"{mt.loc['ROC AUC', d1]:.3f}",
              delta=f"{mt.loc['ROC AUC', d1] - mt.loc['ROC AUC', lr]:+.3f} vs logistic")
    k3.metric("XGBoost, with interactions · ROC AUC", f"{mt.loc['ROC AUC', d8]:.3f}",
              delta=f"{mt.loc['ROC AUC', d8] - mt.loc['ROC AUC', d1]:+.3f} vs no interactions")
    st.markdown(
        "Same features, same data. **Depth-1** trees can only learn one-feature-at-a-time effects, "
        "just like logistic regression but with flexible shapes, and they barely beat it. "
        "**Depth-8** trees can combine airport, month, hour and carrier, and the jump in performance "
        "shows the signal lives in those combinations."
    )

    c_left, c_right = st.columns([1.2, 1], gap="large")
    with c_left:
        roc_rows = []
        for n, v in meta["roc"].items():
            roc_rows += [{"model": n, "fpr": a, "tpr": b} for a, b in zip(v["fpr"], v["tpr"])]
        roc_df = pd.DataFrame(roc_rows)
        roc_chart = alt.Chart(roc_df).mark_line().encode(
            x=alt.X("fpr:Q", title="False positive rate"), y=alt.Y("tpr:Q", title="True positive rate"),
            color=alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom", direction="vertical")),
        )
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            strokeDash=[4, 4], color=MUTED).encode(x="x:Q", y="y:Q")
        st.markdown("##### ROC curves (test set)")
        st.altair_chart((roc_chart + diag).properties(height=360), width="stretch")
    with c_right:
        st.markdown("##### All metrics (test set)")
        st.dataframe(mt.style.format("{:.3f}"), width="stretch")
        st.caption(
            f"Accuracy looks low next to the {pct(meta['always_on_time_accuracy'])} you would get by "
            "always guessing \"on time\". That is deliberate: models are weighted to catch delayed "
            "flights (recall), which trades away accuracy. ROC AUC and average precision are "
            "threshold-free and fairer comparisons."
        )

    st.divider()
    i_left, i_right = st.columns(2, gap="large")
    with i_left:
        st.markdown("##### What the depth-8 model relies on")
        imp = pd.DataFrame({"feature": list(meta["importance"]), "share": list(meta["importance"].values())})
        st.altair_chart(
            alt.Chart(imp).mark_bar(color=ACCENT).encode(
                x=alt.X("share:Q", title="Share of total gain", axis=alt.Axis(format="%")),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", alt.Tooltip("share:Q", format=".1%")],
            ).properties(height=300), width="stretch")
    with i_right:
        st.markdown("##### Does it help to encode every airport?")
        st.dataframe(pd.DataFrame(meta["airport_table"]).style.format("{:.3f}", subset=pd.IndexSlice[:"F1", :])
                     .format("{:.0f}", subset=pd.IndexSlice[["# features"], :]),
                     width="stretch")
        st.caption("Logistic regression with one-hot airports vs. 3 size bins vs. no airport information. "
                   "Airport identity adds a little, but far less than interactions do.")

# =========================================================================== EXPLORE
with tab_explore:
    st.subheader("When and where do flights get delayed?")
    st.caption("Share of 2024 flights that were delayed. Dashed line = overall average.")
    avg_rule = alt.Chart(pd.DataFrame({"y": [BASE]})).mark_rule(strokeDash=[4, 4], color="#ef4444").encode(y="y:Q")
    PCT = alt.Axis(format="%")

    def bar(df, x, sort, title, **kw):
        b = alt.Chart(df).mark_bar(color=ACCENT).encode(
            x=alt.X(f"{x}:N", sort=sort, title=title, axis=alt.Axis(labelAngle=kw.get("angle", 0))),
            y=alt.Y("delay_rate:Q", title="Delay rate", axis=PCT),
            tooltip=[alt.Tooltip(f"{x}:N", title=title), alt.Tooltip("delay_rate:Q", format=".1%"),
                     alt.Tooltip("flights:Q", format=",")])
        return (b + avg_rule).properties(height=250)

    e1, e2 = st.columns(2, gap="large")
    m = load_eda("month"); m["label"] = m["month"].map(lambda i: MONTHS[int(i) - 1])
    e1.markdown("##### By month"); e1.altair_chart(bar(m, "label", MONTHS, "Month"), width="stretch")
    d = load_eda("dow"); d["label"] = d["day_of_week"].map(lambda i: DAYS[int(i) - DOW_MIN])
    e2.markdown("##### By day of week"); e2.altair_chart(bar(d, "label", DAYS, "Day"), width="stretch")

    e3, e4 = st.columns(2, gap="large")
    h = load_eda("hour"); h["label"] = h["crs_dep_hour"].map(lambda i: f"{int(i):02d}")
    e3.markdown("##### By scheduled departure hour")
    e3.altair_chart(bar(h, "label", sorted(h["label"]), "Hour"), width="stretch")
    c = load_eda("carrier").sort_values("delay_rate", ascending=False)
    c["label"] = c["op_unique_carrier"].map(carrier_label)
    e4.markdown("##### By airline")
    e4.altair_chart(bar(c, "label", list(c["label"]), "Airline", angle=-45), width="stretch")

    st.markdown("##### Day of week × departure hour")
    hm = load_eda("dow_hour"); hm["day"] = hm["day_of_week"].map(lambda i: DAYS[int(i) - DOW_MIN])
    st.altair_chart(alt.Chart(hm).mark_rect().encode(
        x=alt.X("crs_dep_hour:O", title="Scheduled departure hour"),
        y=alt.Y("day:N", sort=DAYS, title=None),
        color=alt.Color("delay_rate:Q", title="Delay rate", scale=alt.Scale(scheme="blues"),
                        legend=alt.Legend(format="%")),
        tooltip=["day", "crs_dep_hour", alt.Tooltip("delay_rate:Q", format=".1%"),
                 alt.Tooltip("flights:Q", format=",")]).properties(height=240), width="stretch")

    st.markdown("##### Airports")
    a1, a2, a3 = st.columns([1, 1, 2])
    side = a1.radio("Show", ["Departures", "Arrivals"], horizontal=True)
    min_f = a2.select_slider("Min. flights", options=[1000, 5000, 10000, 25000, 50000], value=10000)
    top_n = a3.slider("Airports shown", 5, 40, 15)
    ap = load_eda("origin" if side == "Departures" else "dest")
    col = "origin" if side == "Departures" else "dest"
    ap = ap[ap["flights"] >= min_f].sort_values("delay_rate", ascending=False)
    worst, best = ap.head(top_n), ap.tail(top_n)
    p1, p2 = st.columns(2, gap="large")
    for box, data, ttl in [(p1, worst, "Highest delay rates"), (p2, best.iloc[::-1], "Lowest delay rates")]:
        box.markdown(f"**{ttl}**")
        box.altair_chart(alt.Chart(data).mark_bar(color=ACCENT).encode(
            x=alt.X("delay_rate:Q", title="Delay rate", axis=PCT),
            y=alt.Y(f"{col}:N", sort=list(data[col]), title=None),
            tooltip=[col, alt.Tooltip("delay_rate:Q", format=".1%"), alt.Tooltip("flights:Q", format=",")]
        ).properties(height=max(120, 20 * len(data))), width="stretch")

# =========================================================================== ABOUT
with tab_about:
    st.subheader("About this project")
    st.markdown(f"""
**Goal.** Predict whether a U.S. domestic flight will be delayed, using only what is known before it departs.

**Data.** 2024 U.S. domestic flight records ({meta['n_flights']:,} completed flights; cancelled and diverted flights excluded).
Post-departure fields such as taxi time, wheels-off and actual elapsed time were removed to avoid leaking the answer.

**Features.** Airline, origin, destination, month, day of week, day of month, scheduled departure and arrival hour,
scheduled flight time and distance.

**Models.** A class-weighted logistic regression baseline, then XGBoost with depth-1 trees (no interactions)
and depth-8 trees (interactions). Evaluation uses a stratified 80/20 train/test split.

**Probabilities.** Because models are weighted toward the rarer "delayed" class, raw scores overstate risk.
The predictor therefore passes the depth-8 model's score through isotonic calibration fitted on held-out
validation data, so "30%" means roughly 3 in 10 similar flights were delayed.

**Limitations.** Weather, aircraft rotation, and day-of-travel disruptions are not features, so even the best
model has a ROC AUC of about {meta['model_table'][next(n for n in meta['model_table'] if 'depth 8' in n)]['ROC AUC']:.2f}.
Predictions reflect 2024 patterns and should not be used to make travel decisions.
""")
