"""
Shared configuration for the flight disruption project.

Used by train_models.py (Layer 1 training), build_schedule.py, live_checks.py (Layer 2)
and app.py (Streamlit). Keeping the feature code in ONE place guarantees that the app
builds exactly the same features the models were trained on.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
from zoneinfo import ZoneInfo          # on Windows run: pip install tzdata

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

# --------------------------------------------------------------------------------------
# Paths (override DATA_DIR with the FLIGHT_DATA_DIR environment variable if you like)
# --------------------------------------------------------------------------------------
# --------------------------------------------------------------------------------------
# Paths (override DATA_DIR with the FLIGHT_DATA_DIR environment variable if desired)
# --------------------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("FLIGHT_DATA_DIR") or _HERE)
INPUT_NAME = "bts_weather_2024_2025_clean_exploratory_revised_combined_sample.csv"

_default_artifacts = DATA_DIR / "model_artifacts"
ARTIFACT_DIR = (
    _default_artifacts
    if _default_artifacts.exists() or (DATA_DIR / "model_metadata.json").exists() is False
    else DATA_DIR
)
SCHEDULE_FILE = (
    ARTIFACT_DIR / "schedule_lookup.csv"
    if (ARTIFACT_DIR / "schedule_lookup.csv").exists()
    else DATA_DIR / "schedule_lookup.csv"
)

# --------------------------------------------------------------------------------------
# AIRPORT REGION MAPPING (documented, used by the Layer 2 regional-disruption rule)
#   Regions are the project team's five groups. Coordinates are approximate airport
#   reference points (used for weather look-ups); time zones are IANA names.
# --------------------------------------------------------------------------------------
AIRPORTS = {
    # code: (name, region, latitude, longitude, IANA time zone)
    "DEN": ("Denver International Airport", "West", 39.8561, -104.6737, "America/Denver"),
    "PHX": ("Phoenix Sky Harbor International Airport", "West", 33.4342, -112.0116, "America/Phoenix"),
    "LAX": ("Los Angeles International Airport", "West", 33.9416, -118.4085, "America/Los_Angeles"),
    "SFO": ("San Francisco International Airport", "West", 37.6213, -122.3790, "America/Los_Angeles"),
    "SEA": ("Seattle-Tacoma International Airport", "West", 47.4502, -122.3088, "America/Los_Angeles"),
    "DFW": ("Dallas/Fort Worth International Airport", "Southwest", 32.8998, -97.0403, "America/Chicago"),
    "IAH": ("George Bush Intercontinental Airport", "Southwest", 29.9902, -95.3368, "America/Chicago"),
    "AUS": ("Austin-Bergstrom International Airport", "Southwest", 30.1945, -97.6699, "America/Chicago"),
    "SAT": ("San Antonio International Airport", "Southwest", 29.5337, -98.4698, "America/Chicago"),
    "ABQ": ("Albuquerque International Sunport", "Southwest", 35.0402, -106.6092, "America/Denver"),
    "ORD": ("Chicago O'Hare International Airport", "Midwest", 41.9742, -87.9073, "America/Chicago"),
    "DTW": ("Detroit Metropolitan Wayne County Airport", "Midwest", 42.2162, -83.3554, "America/New_York"),
    "MSP": ("Minneapolis-Saint Paul International Airport", "Midwest", 44.8848, -93.2223, "America/Chicago"),
    "STL": ("St. Louis Lambert International Airport", "Midwest", 38.7487, -90.3700, "America/Chicago"),
    "MCI": ("Kansas City International Airport", "Midwest", 39.2976, -94.7139, "America/Chicago"),
    "ATL": ("Hartsfield-Jackson Atlanta International Airport", "Southeast", 33.6407, -84.4277, "America/New_York"),
    "CLT": ("Charlotte Douglas International Airport", "Southeast", 35.2144, -80.9473, "America/New_York"),
    "MIA": ("Miami International Airport", "Southeast", 25.7959, -80.2870, "America/New_York"),
    "MCO": ("Orlando International Airport", "Southeast", 28.4312, -81.3081, "America/New_York"),
    "BNA": ("Nashville International Airport", "Southeast", 36.1263, -86.6774, "America/Chicago"),
    "BWI": ("Baltimore/Washington International Thurgood Marshall Airport", "Northeast", 39.1774, -76.6684, "America/New_York"),
    "PHL": ("Philadelphia International Airport", "Northeast", 39.8744, -75.2424, "America/New_York"),
    "BOS": ("Boston Logan International Airport", "Northeast", 42.3656, -71.0096, "America/New_York"),
    "JFK": ("John F. Kennedy International Airport", "Northeast", 40.6413, -73.7781, "America/New_York"),
    "PIT": ("Pittsburgh International Airport", "Northeast", 40.4915, -80.2329, "America/New_York"),
}
REGION_OF = {code: v[1] for code, v in AIRPORTS.items()}
REGIONS = {}
for _code, _region in REGION_OF.items():
    REGIONS.setdefault(_region, []).append(_code)


def airport_label(code: str) -> str:
    return f"{code} ({AIRPORTS[code][0]})" if code in AIRPORTS else code


# --------------------------------------------------------------------------------------
# Model features: ONLY information available at least 24 hours before departure
# --------------------------------------------------------------------------------------
LEAKY = ["ARR_DELAY", "ARR_DEL15", "CANCELLED", "DIVERTED",
         "ELIGIBLE_CANCEL", "ELIGIBLE_DELAY_CLASS", "ELIGIBLE_DELAY_REG"]
CAT = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
WX_VARS = ("temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "cloud_cover")
WEATHER = [f"{side}_{v}_previous_day2" for side in ("origin", "dest") for v in WX_VARS]
NUM = (["dep_hour", "arr_hour", "CRS_ELAPSED_TIME", "DISTANCE", "MONTH", "dow", "dom",
        "is_weekend", "days_to_holiday", "near_holiday"] + WEATHER)
FEATURES = CAT + NUM
assert not set(FEATURES) & set(LEAKY), "A leaky column slipped into the features"

FRIENDLY = {
    "dep_hour": ("Scheduled departure hour (local)", ""),
    "arr_hour": ("Scheduled arrival hour (local)", ""),
    "CRS_ELAPSED_TIME": ("Scheduled flight time", " min"),
    "DISTANCE": ("Route distance", " mi"),
    "MONTH": ("Month of year", ""),
    "dow": ("Day of week (0 = Monday)", ""),
    "dom": ("Day of month", ""),
    "is_weekend": ("Weekend flight (1 = yes)", ""),
    "days_to_holiday": ("Days to nearest US federal holiday", ""),
    "near_holiday": ("Within 3 days of a federal holiday (1 = yes)", ""),
}
for _side, _who in (("origin", "Origin"), ("dest", "Destination")):
    FRIENDLY[f"{_side}_temperature_2m_previous_day2"] = (f"{_who} forecast temperature", " °C")
    FRIENDLY[f"{_side}_precipitation_previous_day2"] = (f"{_who} forecast precipitation", " mm/h")
    FRIENDLY[f"{_side}_snowfall_previous_day2"] = (f"{_who} forecast snowfall", " cm/h")
    FRIENDLY[f"{_side}_wind_speed_10m_previous_day2"] = (f"{_who} forecast wind speed", " km/h")
    FRIENDLY[f"{_side}_cloud_cover_previous_day2"] = (f"{_who} forecast cloud cover", " %")


# --------------------------------------------------------------------------------------
# Feature engineering shared by training and serving
# --------------------------------------------------------------------------------------
_HOLIDAYS = USFederalHolidayCalendar().holidays("2022-12-01", "2030-12-31").values


def days_to_nearest_holiday(dates) -> np.ndarray:
    d = pd.to_datetime(pd.Series(dates)).values
    i = np.searchsorted(_HOLIDAYS, d)
    prev = _HOLIDAYS[np.clip(i - 1, 0, len(_HOLIDAYS) - 1)]
    nxt = _HOLIDAYS[np.clip(i, 0, len(_HOLIDAYS) - 1)]
    return np.minimum(np.abs((d - prev) / np.timedelta64(1, "D")),
                      np.abs((nxt - d) / np.timedelta64(1, "D")))


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Training-time feature engineering (adds the derived columns to the BTS frame)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["FL_DATE"])
    df["dep_hour"] = df["DEP_MINUTES"] // 60
    df["arr_hour"] = df["ARR_MINUTES"] // 60
    df["dow"] = df["date"].dt.dayofweek
    df["dom"] = df["date"].dt.day
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    gap = days_to_nearest_holiday(df["date"])
    df["days_to_holiday"] = gap
    df["near_holiday"] = (gap <= 3).astype(int)
    for c in [c for c in WEATHER if "cloud_cover" in c]:       # data has -1 and 101
        df[c] = df[c].clip(0, 100)
    return df


def build_serving_row(carrier, origin, dest, travel_date: date, dep_minutes: int,
                      arr_minutes: int, elapsed: float, distance: float,
                      weather: dict) -> pd.DataFrame:
    """One-row DataFrame with exactly the model's FEATURES, built from app inputs."""
    d = pd.Timestamp(travel_date)
    gap = float(days_to_nearest_holiday([d])[0])
    row = {
        "OP_UNIQUE_CARRIER": carrier, "ORIGIN": origin, "DEST": dest,
        "dep_hour": int(dep_minutes) // 60, "arr_hour": int(arr_minutes) // 60,
        "CRS_ELAPSED_TIME": float(elapsed), "DISTANCE": float(distance),
        "MONTH": d.month, "dow": d.dayofweek, "dom": d.day,
        "is_weekend": int(d.dayofweek >= 5), "days_to_holiday": gap,
        "near_holiday": int(gap <= 3),
    }
    for c in WEATHER:
        v = weather.get(c, np.nan)
        row[c] = np.nan if v is None else (min(max(v, 0), 100) if "cloud_cover" in c else v)
    return pd.DataFrame([row])[FEATURES]


# --------------------------------------------------------------------------------------
# Time and geometry helpers
# --------------------------------------------------------------------------------------
def departure_utc(airport: str, travel_date: date, dep_minutes: int) -> datetime:
    tz = ZoneInfo(AIRPORTS[airport][4])
    local = datetime(travel_date.year, travel_date.month, travel_date.day, tzinfo=tz) \
        + timedelta(minutes=int(dep_minutes))
    return local.astimezone(timezone.utc)


def arrival_utc(dep_utc: datetime, elapsed_minutes: float) -> datetime:
    return dep_utc + timedelta(minutes=float(elapsed_minutes))


def local_minutes(airport: str, when_utc: datetime) -> int:
    t = when_utc.astimezone(ZoneInfo(AIRPORTS[airport][4]))
    return t.hour * 60 + t.minute


def distance_miles(a: str, b: str) -> float:
    la1, lo1, la2, lo2 = map(radians, (AIRPORTS[a][2], AIRPORTS[a][3], AIRPORTS[b][2], AIRPORTS[b][3]))
    h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 2 * 3958.8 * asin(sqrt(h))


def fmt_clock(minutes: int) -> str:
    return f"{int(minutes) // 60:02d}:{int(minutes) % 60:02d}"


# --------------------------------------------------------------------------------------
# Risk bands and decision-tree explanation
# --------------------------------------------------------------------------------------
def risk_band(p: float, thresholds: dict) -> str:
    if p >= thresholds["high"]:
        return "High"
    if p >= thresholds["moderate"]:
        return "Moderate"
    return "Low"


def _describe_split(name: str, thr: float, went_left: bool, value: float) -> str:
    cats = [c for c in CAT if name.startswith(c + "_")]
    if cats:                                            # one-hot column, e.g. ORIGIN_ORD
        col = cats[0]
        code = name[len(col) + 1:]
        label = {"OP_UNIQUE_CARRIER": "Carrier", "ORIGIN": "Origin airport",
                 "DEST": "Destination airport"}[col]
        return f"{label} is not {code}" if went_left else f"{label} is {code}"
    label, unit = FRIENDLY.get(name, (name, ""))
    if name in ("is_weekend", "near_holiday"):
        return f"{label.split(' (')[0]}: {'no' if went_left else 'yes'}"
    op = "≤" if went_left else ">"
    return f"{label} {op} {thr:.1f}{unit}  (this flight: {value:.1f}{unit})"


def explain_path(pipe, X_row: pd.DataFrame):
    """Walk one flight down a fitted explanatory tree. Returns (steps, leaf_rate, leaf_n)."""
    pre, tree = pipe.named_steps["pre"], pipe.named_steps["model"]
    Xt = pre.transform(X_row)
    names = pre.get_feature_names_out()
    nodes = tree.decision_path(Xt).indices
    steps = []
    for node in nodes[:-1]:
        f, thr = tree.tree_.feature[node], tree.tree_.threshold[node]
        value = float(Xt[0, f])
        steps.append(_describe_split(names[f], thr, value <= thr, value))
    leaf = nodes[-1]
    vals = tree.tree_.value[leaf][0]
    return steps, float(vals[1] / vals.sum()), int(tree.tree_.n_node_samples[leaf])
