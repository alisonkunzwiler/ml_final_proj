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
    "MQ": "Envoy Air", "NK": "Spirit (rip)", "OH": "PSA Airlines", "OO": "SkyWest", "QX": "Horizon Air",
    "UA": "United", "WN": "Southwest", "YV": "Mesa Airlines", "YX": "Republic Airways", "ZW": "Air Wisconsin Airlines",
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
    """The booster is stored as lzma-compressed XGBoost JSON to keep the file small for GitHub."""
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
MODEL_FILE = meta.get("model_file", "xgb_d8.json.xz")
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


# --------------------------------------------------------------------------- weather model
# Optional: written by export_weather_artifacts.py from modeling_weather.ipynb. The rest of the
# dashboard works without it; the Weather tab and weather EDA explain how to create it.
@st.cache_data
def load_json(name: str, version: float) -> dict:
    return json.loads((ART / name).read_text())


@st.cache_data
def read_csv(name: str, version: float) -> pd.DataFrame:
    return pd.read_csv(ART / name)


def load_csv(name: str) -> pd.DataFrame | None:
    return read_csv(name, mtime(name)) if (ART / name).exists() else None


wx_meta = load_json("weather_meta.json", mtime("weather_meta.json")) if (ART / "weather_meta.json").exists() else None
HAS_WX = wx_meta is not None and (ART / wx_meta["model_file"]).exists()
if HAS_WX:
    wx_booster = load_model(wx_meta["model_file"], mtime(wx_meta["model_file"]))
    wx_cal_x, wx_cal_y = np.array(wx_meta["calibration"]["x"]), np.array(wx_meta["calibration"]["y"])
    WX_UNLIMITED = wx_meta["ceiling_unlimited_m"]

# Condition label -> model column suffix. Order = priority when several are picked (most severe first).
WX_CONDS = {"Thunderstorm": "wx_thunderstorm", "Freezing precip": "wx_freezing_precip",
            "Snow": "wx_snow", "Fog": "wx_fog", "Rain": "wx_rain"}
# Model names as written by export_weather_artifacts.py
WX_NO, WX_WITH = "XGBoost depth 8 (no weather)", "XGBoost depth 8 + weather"
WX_LOGIT = "Logistic regression + weather (selected features)"
WX_EXPORT_HELP = """
The weather model hasn't been exported yet. At the end of `modeling_weather.ipynb` (after the cells that
join origin/destination weather onto `df`), run the **Export weather model for the dashboard** cell:

```python
import sys; sys.path.insert(0, "flight_dashboard")
from export_weather_artifacts import export_weather_artifacts
export_weather_artifacts(df, out_dir="flight_dashboard/artifacts", cluster_summary=cluster_summary)
```

Then refresh this page. See `flight_dashboard/README.md` for details.
"""


def score_wx(rows: pd.DataFrame) -> np.ndarray:
    """Calibrated delay probability from the weather-aware model."""
    X = rows[wx_meta["features"]].copy()
    for c in CAT_COLS:
        X[c] = pd.Categorical(X[c], categories=wx_meta["categories"][c])
    X[wx_meta["weather_features"]] = X[wx_meta["weather_features"]].astype("float32")
    raw = wx_booster.predict(xgb.DMatrix(X, enable_categorical=True))
    return np.interp(raw, wx_cal_x, wx_cal_y)


def wx_values(conds: list[str], temp_f: float, wind_mph: float, vis_mi: float,
              ceiling_ft: float | None, precip_in: float) -> dict:
    """U.S.-unit form inputs -> the model's metric weather columns (without the origin_/dest_ prefix)."""
    vals = {col: float(lbl in conds) for lbl, col in WX_CONDS.items()}
    vals.update({
        "temp_c": (temp_f - 32) * 5 / 9, "wind_speed_ms": wind_mph * 0.44704,
        "visibility_m": vis_mi * 1609.34, "precip_1h_mm": precip_in * 25.4,
        "ceiling_m": WX_UNLIMITED if ceiling_ft is None else ceiling_ft / 3.28084,
    })
    return vals


def prefixed(side: str, vals: dict) -> dict:
    return {f"{side}_{k}": v for k, v in vals.items()}


# --------------------------------------------------------------------------- header
st.title("✈️ Flight Delay Predictor")
st.caption(
    f"Machine-learning models trained on {meta['n_flights']:,} U.S. domestic flights from 2024. "
    f"A flight counts as delayed if it {meta['delay_definition']}. "
    f"Overall, {pct(BASE)} of flights were delayed."
)

tab_predict, tab_weather, tab_models, tab_explore, tab_about = st.tabs(
    ["🎯 Predict a flight", "🌦️ Predict with weather", "📊 Model comparison", "🔎 Explore the data", "ℹ️ About"]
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

# =========================================================================== WEATHER
def weather_form(side: str, airport: str, month: int) -> tuple[list[str], dict]:
    """Weather inputs for one airport. Defaults: typical temp/wind for that airport and month, and the
    median measurements observed when the chosen condition was reported. Returns (conditions, values)."""
    typ, cond = load_csv("weather_typical.csv"), load_csv("weather_condition.csv").set_index("condition")
    t = typ[(typ["airport"] == airport) & (typ["month"] == month)]
    temp_c = float(t["temp_c"].iloc[0]) if len(t) else float(typ["temp_c"].median())
    wind_ms = float(t["wind_speed_ms"].iloc[0]) if len(t) else float(typ["wind_speed_ms"].median())

    conds = st.multiselect("Conditions reported", list(WX_CONDS), key=f"wxc_{side}",
                           placeholder="None (clear)")
    lead = next((c for c in WX_CONDS if c in conds), "Clear")
    ref = cond.loc[lead]
    if lead == "Clear":
        vis_mi, ceil_ft, precip_in = 10.0, None, 0.0
    else:
        vis_mi = ref["visibility_m"] / 1609.34
        ceil_ft = None if ref["ceiling_m"] >= WX_UNLIMITED else ref["ceiling_m"] * 3.28084
        precip_in = ref["precip_1h_mm"] / 25.4
        wind_ms = max(wind_ms, ref["wind_speed_ms"])
        if lead in ("Snow", "Freezing precip"):
            temp_c = min(temp_c, ref["temp_c"])

    k = f"{side}_{airport}_{month}_{lead}"  # new defaults whenever airport, month or condition changes
    temp_f = st.slider("Temperature (°F)", -20, 115, int(round(temp_c * 9 / 5 + 32)), key=f"wxt_{k}")
    wind = st.slider("Wind speed (mph)", 0, 50, int(round(wind_ms / 0.44704)), key=f"wxw_{k}")
    vis = st.slider("Visibility (miles)", 0.0, 10.0, float(min(10.0, round(vis_mi * 4) / 4)), step=0.25,
                    key=f"wxv_{k}")
    no_ceiling = st.checkbox("No cloud ceiling (clear or scattered clouds)", value=ceil_ft is None,
                             key=f"wxnc_{k}")
    ceiling = st.slider("Cloud ceiling (ft)", 0, 20000,
                        int(min(20000, round((ceil_ft or 5000) / 100) * 100)), step=100,
                        disabled=no_ceiling, key=f"wxcl_{k}")
    precip = st.slider("Precipitation (inches / hour)", 0.0, 1.0, float(min(1.0, round(precip_in, 2))),
                       step=0.01, key=f"wxp_{k}")
    return conds, wx_values(conds, temp_f, wind, vis, None if no_ceiling else ceiling, precip)


with tab_weather:
    st.subheader("How does the weather change the forecast?")
    st.markdown("Same flight inputs as **Predict a flight**, plus the weather reported at both airports "
                "around departure time. Compare the weather-aware model with the original one, which "
                "knows nothing about the weather.")

    if not HAS_WX:
        st.info(WX_EXPORT_HELP)
    else:
        left, right = st.columns([1, 1.25], gap="large")

        with left:
            carriers_w = sorted(routes["op_unique_carrier"].unique())
            carrier_w = st.selectbox("Airline", carriers_w, format_func=carrier_label, key="wx_carrier",
                                     index=carriers_w.index("DL") if "DL" in carriers_w else 0)
            rw1 = routes[routes["op_unique_carrier"] == carrier_w]
            origins_w = sorted(rw1["origin"].unique())
            origin_w = st.selectbox("From", origins_w, key="wx_origin",
                                    index=origins_w.index("ATL") if "ATL" in origins_w else 0)
            rw2 = rw1[rw1["origin"] == origin_w]
            dests_w = sorted(rw2["dest"].unique())
            dest_w = st.selectbox("To", dests_w, index=0, key="wx_dest")
            route_w = rw2[rw2["dest"] == dest_w].iloc[0]

            date_w = st.date_input("Date", value=date(2024, 7, 4), key="wx_date",
                                   help="The model learned 2024 patterns, so other years are treated "
                                        "as if they had the same seasonal and weekday effects.")
            dep_w = st.select_slider("Scheduled departure hour", options=list(range(24)), value=17,
                                     format_func=lambda h: f"{h:02d}:00", key="wx_dep")
            arr_default_w = (dep_w + round(route_w["crs_elapsed_time"] / 60)) % 24
            arr_w = st.select_slider(
                "Scheduled arrival hour (local time at destination)", options=list(range(24)),
                value=int(arr_default_w), format_func=lambda h: f"{h:02d}:00",
                key=f"wx_arr_{carrier_w}_{origin_w}_{dest_w}_{dep_w}",
                help="Pre-filled from the typical flight time on this route. Adjust if the schedule "
                     "crosses time zones.")
            st.caption(f"Typical for this route: {route_w['distance']:.0f} miles, "
                       f"{route_w['crs_elapsed_time']:.0f} min scheduled · "
                       f"{int(route_w['flights']):,} flights in 2024")

            st.markdown("##### Weather around departure time")
            st.caption("Pre-filled with typical conditions for each airport in that month. Picking a "
                       "condition fills in measurements typical of it; adjust any slider.")
            w_o, w_d = st.tabs([f"🛫 Origin ({origin_w})", f"🛬 Destination ({dest_w})"])
            with w_o:
                conds_o, wx_o = weather_form("origin", origin_w, date_w.month)
            with w_d:
                conds_d, wx_d = weather_form("dest", dest_w, date_w.month)

        dow_w = date_w.isoweekday() if DOW_MIN == 1 else date_w.weekday()
        flight_w = {
            "op_unique_carrier": carrier_w, "origin": origin_w, "dest": dest_w,
            "month": date_w.month, "day_of_week": dow_w, "day_of_month": date_w.day,
            "crs_dep_hour": dep_w, "crs_arr_hour": arr_w,
            "crs_elapsed_time": float(route_w["crs_elapsed_time"]), "distance": float(route_w["distance"]),
        }
        flight_wx = {**flight_w, **prefixed("origin", wx_o), **prefixed("dest", wx_d)}
        prob_wx = float(score_wx(pd.DataFrame([flight_wx]))[0])
        prob_no = float(score(pd.DataFrame([flight_w]))[0])

        with right:
            c1, c2, c3 = st.columns(3)
            c1.metric("With weather", pct(prob_wx), help="Chance of delay from the weather-aware model")
            c2.metric("Without weather", pct(prob_no), help="The original model, which ignores weather",
                      delta=f"weather {(prob_wx - prob_no) * 100:+.1f} pts", delta_color="inverse")
            c3.metric("Average flight", pct(BASE))
            st.progress(min(max(prob_wx, 0.0), 1.0))
            if prob_wx > prob_no * 1.15:
                st.warning("This weather **raises** the delay risk compared with what the schedule alone suggests.")
            elif prob_wx < prob_no * 0.87:
                st.success("This weather **lowers** the delay risk compared with what the schedule alone suggests.")
            else:
                st.info("This weather doesn't change the forecast much for this flight.")

            st.markdown("##### What if the weather were different?")
            s1, s2 = st.columns([1, 2])
            side_lbl = s1.radio("Change the weather at", ["Origin", "Destination"], horizontal=True,
                                key="wx_side")
            vary = s2.radio("Vary", ["Weather type", "Wind speed", "Visibility", "Temperature"],
                            horizontal=True, key="wx_vary")
            side = "origin" if side_lbl == "Origin" else "dest"
            cur = wx_o if side == "origin" else wx_d
            rule_no = alt.Chart(pd.DataFrame({"y": [prob_no]})).mark_rule(
                strokeDash=[4, 4], color="#ef4444").encode(y="y:Q")

            if vary == "Weather type":
                cond_tbl = load_csv("weather_condition.csv").set_index("condition")
                scen_rows, scen_labels = [flight_wx], ["Your inputs"]
                for lbl in ["Clear"] + list(WX_CONDS):
                    r = cond_tbl.loc[lbl]
                    temp = r["temp_c"] if lbl in ("Snow", "Freezing precip") else cur["temp_c"]
                    vals = {col: float(c == lbl) for c, col in WX_CONDS.items()}
                    vals.update({"temp_c": temp, "wind_speed_ms": r["wind_speed_ms"],
                                 "visibility_m": r["visibility_m"], "ceiling_m": r["ceiling_m"],
                                 "precip_1h_mm": r["precip_1h_mm"]})
                    scen_rows.append({**flight_wx, **prefixed(side, vals)})
                    scen_labels.append(lbl)
                sc = pd.DataFrame({"x": scen_labels, "prob": score_wx(pd.DataFrame(scen_rows))})
                sc["selected"] = sc["x"] == "Your inputs"
                chart = alt.Chart(sc).mark_bar().encode(
                    x=alt.X("x:N", sort=scen_labels, title=f"Weather at {side_lbl.lower()}",
                            axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("prob:Q", title="Chance of delay", axis=alt.Axis(format="%")),
                    color=alt.condition("datum.selected", alt.value(ACCENT), alt.value(MUTED)),
                    tooltip=[alt.Tooltip("x:N", title="Weather"),
                             alt.Tooltip("prob:Q", title="Chance", format=".1%")])
                note = ("Each grey bar swaps in measurements typical of that condition (2024 medians) at the "
                        f"{side_lbl.lower()}; the other airport keeps your inputs.")
            else:
                spec = {
                    "Wind speed": ("wind_speed_ms", np.arange(0, 41, 2), lambda v: v * 0.44704,
                                   "Wind speed (mph)", cur["wind_speed_ms"] / 0.44704),
                    "Visibility": ("visibility_m", np.arange(0, 10.01, 0.5), lambda v: v * 1609.34,
                                   "Visibility (miles)", cur["visibility_m"] / 1609.34),
                    "Temperature": ("temp_c", np.arange(-10, 111, 5), lambda v: (v - 32) * 5 / 9,
                                    "Temperature (°F)", cur["temp_c"] * 9 / 5 + 32),
                }[vary]
                col, xs, to_model, xtitle, now = spec
                sweep = make_rows(flight_wx, **{f"{side}_{col}": [to_model(v) for v in xs]})
                sw = pd.DataFrame({"x": xs, "prob": score_wx(sweep)})
                line = alt.Chart(sw).mark_line(color=ACCENT, point=True).encode(
                    x=alt.X("x:Q", title=xtitle),
                    y=alt.Y("prob:Q", title="Chance of delay", axis=alt.Axis(format="%")),
                    tooltip=[alt.Tooltip("x:Q", title=xtitle, format=".1f"),
                             alt.Tooltip("prob:Q", title="Chance", format=".1%")])
                here = alt.Chart(pd.DataFrame({"x": [now], "prob": [prob_wx]})).mark_point(
                    size=160, filled=True, color="#f59e0b").encode(x="x:Q", y="prob:Q")
                chart = line + here
                note = "Orange dot = your inputs. Everything else stays as entered."
            st.altair_chart((chart + rule_no).properties(height=260), width="stretch")
            st.caption(f"Dashed red line = the original no-weather model for this flight. {note}")

        # --------------------------------------------------- does weather help the model?
        st.divider()
        st.subheader("Does knowing the weather make the model better?")
        wt = pd.DataFrame(wx_meta["model_table"])
        wt = wt[[n for n in (WX_NO, WX_WITH) if n in wt.columns]]  # this section compares the two XGBoosts
        with_name, no_name = WX_WITH, (WX_NO if WX_NO in wt.columns else None)
        k1, k2, k3 = st.columns(3)
        if no_name:
            k1.metric("No weather · ROC AUC", f"{wt.loc['ROC AUC', no_name]:.3f}")
            k2.metric("With weather · ROC AUC", f"{wt.loc['ROC AUC', with_name]:.3f}",
                      delta=f"{wt.loc['ROC AUC', with_name] - wt.loc['ROC AUC', no_name]:+.3f}")
            k3.metric("With weather · Avg precision", f"{wt.loc['Avg precision', with_name]:.3f}",
                      delta=f"{wt.loc['Avg precision', with_name] - wt.loc['Avg precision', no_name]:+.3f}")
        else:
            k1.metric("With weather · ROC AUC", f"{wt.loc['ROC AUC', with_name]:.3f}")
            k2.metric("With weather · Avg precision", f"{wt.loc['Avg precision', with_name]:.3f}")
        st.markdown(
            "Both models are depth-8 XGBoost with the same flight features, scored on the same held-out "
            f"test flights. The weather model adds {len(wx_meta['weather_features'])} weather features: "
            "thunderstorm, rain, snow, fog and freezing-precipitation flags, plus wind, visibility, cloud "
            "ceiling, precipitation and temperature, each at the origin and the destination. It uses the "
            "latest report from up to 3 hours before scheduled departure, so only information "
            "available before the flight leaves."
        )

        m_left, m_right = st.columns([1.2, 1], gap="large")
        with m_left:
            rr = [{"model": n, "fpr": a, "tpr": b}
                  for n, v in wx_meta["roc"].items() if n in wt.columns for a, b in zip(v["fpr"], v["tpr"])]
            roc_w = alt.Chart(pd.DataFrame(rr)).mark_line().encode(
                x=alt.X("fpr:Q", title="False positive rate"), y=alt.Y("tpr:Q", title="True positive rate"),
                color=alt.Color("model:N", title=None, scale=alt.Scale(range=[MUTED, ACCENT]),
                                legend=alt.Legend(orient="bottom", direction="vertical")))
            diag_w = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                strokeDash=[4, 4], color=MUTED).encode(x="x:Q", y="y:Q")
            st.markdown("##### ROC curves (test set)")
            st.altair_chart((roc_w + diag_w).properties(height=340), width="stretch")
        with m_right:
            st.markdown("##### All metrics (test set)")
            st.dataframe(wt.style.format("{:.3f}"), width="stretch")
            st.markdown("##### What the weather model relies on")
            wimp = pd.DataFrame({"feature": list(wx_meta["importance"]),
                                 "share": list(wx_meta["importance"].values())})
            wimp["type"] = np.where(wimp["feature"].isin(wx_meta["weather_features"]), "Weather", "Flight")
            st.altair_chart(alt.Chart(wimp.head(15)).mark_bar().encode(
                x=alt.X("share:Q", title="Share of total gain", axis=alt.Axis(format="%")),
                y=alt.Y("feature:N", sort="-x", title=None),
                color=alt.Color("type:N", title=None, scale=alt.Scale(domain=["Flight", "Weather"],
                                                                      range=[MUTED, ACCENT]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["feature", "type", alt.Tooltip("share:Q", format=".1%")],
            ).properties(height=320), width="stretch")
            wshare = wimp.loc[wimp["type"] == "Weather", "share"].sum()
            st.caption(f"Top 15 features. Weather features account for {pct(wshare)} of the total gain.")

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

    # ----------------------------------------------------------------------- weather models
    st.divider()
    st.subheader("🌦️ What happens when we add weather?")
    if not HAS_WX:
        st.info(WX_EXPORT_HELP)
    else:
        wt_all = pd.DataFrame(wx_meta["model_table"])
        same_test = WX_NO in wt_all.columns  # weather export scored the original model on the same test set
        wx_cols = [n for n in (WX_LOGIT, WX_WITH) if n in wt_all.columns]
        has_logit = WX_LOGIT in wx_cols

        cols = st.columns(4 if has_logit else 2)
        if has_logit:
            cols[0].metric("Logistic regression · ROC AUC", f"{mt.loc['ROC AUC', lr]:.3f}")
            cols[1].metric("Logistic + weather · ROC AUC", f"{wt_all.loc['ROC AUC', WX_LOGIT]:.3f}",
                           delta=f"{wt_all.loc['ROC AUC', WX_LOGIT] - mt.loc['ROC AUC', lr]:+.3f} vs logistic")
        cols[-2].metric("XGBoost depth 8 · ROC AUC", f"{mt.loc['ROC AUC', d8]:.3f}")
        cols[-1].metric("XGBoost depth 8 + weather · ROC AUC", f"{wt_all.loc['ROC AUC', WX_WITH]:.3f}",
                        delta=f"{wt_all.loc['ROC AUC', WX_WITH] - mt.loc['ROC AUC', d8]:+.3f} vs depth 8")

        logit_txt = (
            "- **Logistic regression + weather** (from `modeling_weather.ipynb`): class-weighted logistic "
            "regression on flight and weather features, trimmed by backward feature elimination to the "
            f"{len(wx_meta['logit_features'] or [])} most useful: "
            + ", ".join(f"`{f}`" for f in (wx_meta["logit_features"] or [])) + ".\n"
        ) if has_logit else ""
        st.markdown(
            "Two weather-aware models, each compared with its no-weather counterpart above:\n\n"
            + logit_txt +
            "- **XGBoost depth 8 + weather**: the depth-8 model above, with the same settings and flight "
            f"features plus {len(wx_meta['weather_features'])} weather features (conditions, wind, "
            "visibility, cloud ceiling, precipitation and temperature at both airports, observed up to 3 hours "
            "before scheduled departure). This is the model behind the **Predict with weather** tab."
        )

        if same_test:
            combined = pd.concat([mt, wt_all[wx_cols]], axis=1)
            roc_src = {**meta["roc"], **{n: wx_meta["roc"][n] for n in wx_cols}}
        else:
            combined = wt_all[wx_cols]
            roc_src = {n: wx_meta["roc"][n] for n in wx_cols}
        combined = combined.loc[[r for r in mt.index if r in combined.index]]

        wl, wr = st.columns([1.2, 1], gap="large")
        with wl:
            rows = [{"model": n, "fpr": a, "tpr": b, "weather": "With weather" if n in wx_cols else "No weather"}
                    for n, v in roc_src.items() for a, b in zip(v["fpr"], v["tpr"])]
            roc_all = alt.Chart(pd.DataFrame(rows)).mark_line().encode(
                x=alt.X("fpr:Q", title="False positive rate"), y=alt.Y("tpr:Q", title="True positive rate"),
                color=alt.Color("model:N", title=None, legend=alt.Legend(orient="bottom", direction="vertical")),
                strokeDash=alt.StrokeDash("weather:N", title=None, sort=["With weather", "No weather"],
                                          scale=alt.Scale(range=[[1, 0], [5, 4]])),
            )
            diag_all = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                strokeDash=[2, 2], color=MUTED).encode(x="x:Q", y="y:Q")
            st.markdown("##### ROC curves (test set)")
            st.altair_chart((roc_all + diag_all).properties(height=380), width="stretch")
            st.caption("Solid = uses weather, dashed = doesn't.")
        with wr:
            st.markdown("##### ROC AUC by model")
            auc = pd.DataFrame({"model": combined.columns, "auc": combined.loc["ROC AUC"].values})
            auc["weather"] = np.where(auc["model"].isin(wx_cols), "With weather", "No weather")
            lo = max(0.5, float(auc["auc"].min()) - 0.03)
            st.altair_chart(alt.Chart(auc).mark_bar().encode(
                x=alt.X("auc:Q", title="ROC AUC", scale=alt.Scale(domain=[lo, 1.0 if auc["auc"].max() > 0.95 else
                                                                         round(float(auc["auc"].max()) + 0.03, 2)])),
                y=alt.Y("model:N", sort="x", title=None, axis=alt.Axis(labelLimit=260)),
                color=alt.Color("weather:N", title=None, scale=alt.Scale(domain=["No weather", "With weather"],
                                                                         range=[MUTED, ACCENT]),
                                legend=alt.Legend(orient="bottom")),
                tooltip=["model", alt.Tooltip("auc:Q", title="ROC AUC", format=".3f")],
            ).properties(height=260), width="stretch")
            st.caption(f"Axis starts at {lo:.2f} so differences are visible (0.5 = random guessing).")

        st.markdown("##### All metrics (test set)")
        st.dataframe(combined.style.format("{:.3f}", na_rep="–"), width="stretch")
        if same_test:
            st.caption("Every model is scored on the same held-out test flights (same 80/20 split), so the "
                       "columns are directly comparable. Accuracy, precision, recall and F1 use a 0.5 "
                       "threshold on class-weighted scores, as above.")
        else:
            st.caption("⚠️ The weather models were trained on a different set of flights from the original "
                       "models, so their test sets differ and only the weather models are shown here.")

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

    # ----------------------------------------------------------------------- weather EDA
    st.divider()
    st.subheader("🌦️ How does weather relate to delays?")
    if load_csv("wx_eda_conditions.csv") is None:
        st.info(WX_EXPORT_HELP)
    else:
        st.caption(
            "Weather observed at each airport (latest report up to 3 hours before scheduled departure), "
            "joined to 2024 flights. **Any delay** = flight counts as delayed; **weather delay** = the "
            f"airline recorded weather as a cause ({pct(wx_meta['weather_delay_rate'])} of all flights)."
            if wx_meta else "")

        w1, w2 = st.columns(2, gap="large")
        causes = load_csv("wx_eda_causes.csv")
        w1.markdown("##### Recorded causes among delayed flights")
        w1.altair_chart(alt.Chart(causes).mark_bar(color=ACCENT).encode(
            x=alt.X("cause:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("share:Q", title="% of delayed flights", axis=PCT),
            tooltip=["cause", alt.Tooltip("share:Q", format=".1%")]).properties(height=260),
            width="stretch")
        w1.caption("A delayed flight can have several causes, so bars add up to more than 100%. "
                   "Weather is rarely the recorded cause on its own; much weather impact is filed "
                   "under NAS (air traffic) or late aircraft.")

        cond = load_csv("wx_eda_conditions.csv")
        w2.markdown("##### Delay rate by weather condition")
        side_c = w2.radio("Weather at", ["Origin", "Destination"], horizontal=True, key="wx_eda_side")
        metric_c = w2.radio("Show", ["Any delay", "Weather delay"], horizontal=True, key="wx_eda_metric")
        ycol = "delay_rate" if metric_c == "Any delay" else "weather_delay_rate"
        cs = cond[cond["side"] == ("origin" if side_c == "Origin" else "dest")]
        cbars = alt.Chart(cs).mark_bar().encode(
            x=alt.X("condition:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{ycol}:Q", title=f"{metric_c} rate", axis=PCT),
            color=alt.condition(alt.datum.condition == "None reported", alt.value(MUTED), alt.value(ACCENT)),
            tooltip=["condition", alt.Tooltip(f"{ycol}:Q", title=metric_c, format=".1%"),
                     alt.Tooltip("flights:Q", format=",")])
        w2.altair_chart((cbars + avg_rule if ycol == "delay_rate" else cbars).properties(height=200),
                        width="stretch")

        st.markdown("##### Delay rate by weather measurement")
        bins = load_csv("wx_eda_bins.csv")
        b1, b2, b3 = st.columns([2, 1, 1])
        var = b1.radio("Measurement", list(dict.fromkeys(bins["variable"])), horizontal=True, key="wx_eda_var")
        side_b = b2.radio("At", ["Origin", "Destination"], horizontal=True, key="wx_eda_bside")
        metric_b = b3.radio("Show", ["Any delay", "Weather delay"], horizontal=True, key="wx_eda_bmetric")
        yb = "delay_rate" if metric_b == "Any delay" else "weather_delay_rate"
        bs = bins[(bins["variable"] == var) & (bins["side"] == ("origin" if side_b == "Origin" else "dest"))]
        bs = bs.sort_values("order")
        bbars = alt.Chart(bs).mark_bar(color=ACCENT).encode(
            x=alt.X("bin:N", sort=list(bs["bin"]), title=var, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{yb}:Q", title=f"{metric_b} rate", axis=PCT),
            tooltip=[alt.Tooltip("bin:N", title=var), alt.Tooltip(f"{yb}:Q", title=metric_b, format=".1%"),
                     alt.Tooltip("flights:Q", format=",")])
        st.altair_chart((bbars + avg_rule if yb == "delay_rate" else bbars).properties(height=250),
                        width="stretch")

        w3, w4 = st.columns(2, gap="large")
        wm = load_csv("wx_eda_month.csv"); wm["label"] = wm["month"].map(lambda i: MONTHS[int(i) - 1])
        w3.markdown("##### Weather delays by month")
        w3.altair_chart(alt.Chart(wm).mark_bar(color=ACCENT).encode(
            x=alt.X("label:N", sort=MONTHS, title="Month", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("weather_delay_rate:Q", title="Weather delay rate", axis=PCT),
            tooltip=["label", alt.Tooltip("weather_delay_rate:Q", format=".2%"),
                     alt.Tooltip("flights:Q", format=",")]).properties(height=250), width="stretch")
        wc = load_csv("wx_eda_carrier.csv").sort_values("weather_delay_rate", ascending=False)
        wc["label"] = wc["op_unique_carrier"].map(carrier_label)
        w4.markdown("##### Weather delays by airline")
        w4.altair_chart(alt.Chart(wc).mark_bar(color=ACCENT).encode(
            x=alt.X("label:N", sort=list(wc["label"]), title="Airline", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("weather_delay_rate:Q", title="Weather delay rate", axis=PCT),
            tooltip=["label", alt.Tooltip("weather_delay_rate:Q", format=".2%"),
                     alt.Tooltip("flights:Q", format=",")]).properties(height=250), width="stretch")

        wo = load_csv("wx_eda_origin.csv")
        if wo is not None:
            st.markdown("##### Departure airports with the most weather delays")
            top_w = wo[wo["flights"] >= 10000].nlargest(15, "weather_delay_rate")
            st.altair_chart(alt.Chart(top_w).mark_bar(color=ACCENT).encode(
                x=alt.X("weather_delay_rate:Q", title="Weather delay rate", axis=PCT),
                y=alt.Y("origin:N", sort=list(top_w["origin"]), title=None),
                tooltip=["origin", alt.Tooltip("weather_delay_rate:Q", format=".2%"),
                         alt.Tooltip("delay_rate:Q", title="Any delay", format=".1%"),
                         alt.Tooltip("flights:Q", format=",")]).properties(height=320), width="stretch")
            st.caption("Airports with at least 10,000 departures in 2024.")

        clusters = load_csv("wx_eda_clusters.csv")
        if clusters is not None:
            st.markdown("##### Do different weather types cause longer delays? (K-means clusters)")
            st.caption("Flights delayed 15+ minutes at departure, clustered on delay length and the weather "
                       "flags at the origin. Weather columns show the % of flights in each cluster with that "
                       "condition.")
            st.dataframe(clusters, width="stretch", hide_index=True)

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

**Limitations.** Aircraft rotation, staffing issues, and day-of-travel disruptions are not features, so even the best
model has a ROC AUC of about {meta['model_table'][next(n for n in meta['model_table'] if 'depth 8' in n)]['ROC AUC']:.2f}.
Predictions reflect 2024 patterns and should not be used to make travel decisions.

**Group Members.** Alison Kunzwiler, Julia Peldunas, Megan Timmes
""")
