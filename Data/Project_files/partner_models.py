"""
Partner models for the Streamlit app (second opinion on delay minutes).

The partner built two regression models. They use different column names and different targets than
the models trained in train_models.py, so this module translates the app's flight row into the
partner's input format and calls their models. Nothing here changes the main models.

  * Gradient boosting + weather: typical arrival time versus schedule for ANY flight that operates
    (negative = early, positive = late). Trained on all completed flights.
  * Ridge (no weather): delay minutes IF the flight is delayed 15+ minutes (never below 15).

The files come from refit_partner_models.py, which rebuilds the partner's original models with
the same settings under this project's scikit-learn version (their originals were saved with
scikit-learn 1.5.2 and cannot be opened by the version used here).
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

import flight_common as fc

GB_FILE = fc.ARTIFACT_DIR / "partner_gb_weather_v1.joblib"
RIDGE_FILE = fc.ARTIFACT_DIR / "partner_ridge_v1.joblib"
INFO_FILE = fc.ARTIFACT_DIR / "partner_models_info.json"

# The partner's column names (see the write-up for how they differ from this project's columns)
CATEGORICAL = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
BASE_NUMERIC = ["departure_minutes", "arrival_minutes", "CRS_ELAPSED_TIME", "DISTANCE", "month", "day_of_week"]
GB_FEATURES = CATEGORICAL + BASE_NUMERIC + fc.WEATHER      # 19 inputs, includes the 10 weather forecasts
RIDGE_FEATURES = CATEGORICAL + BASE_NUMERIC                # 9 inputs, no weather
MIN_DELAY_IF_DELAYED = 15.0                                # the partner floors the Ridge output at 15 minutes


def load():
    """Load both models. Returns (bundle, message). bundle is None, with a plain-language message,
    if a file is missing or cannot be opened. It never raises."""
    missing = [p.name for p in (GB_FILE, RIDGE_FILE) if not p.exists()]
    if missing:
        return None, ("partner model files not found (" + ", ".join(missing) +
                      "); run refit_partner_models.py or copy them into the model_artifacts folder")
    try:
        models = {"gb": joblib.load(GB_FILE), "ridge": joblib.load(RIDGE_FILE)}
        info = json.loads(INFO_FILE.read_text(encoding="utf-8")) if INFO_FILE.exists() else {}
    except Exception as exc:                                # wrong scikit-learn version, corrupt file, etc.
        return None, (f"partner models could not be opened ({type(exc).__name__}). They must be built with "
                      "this computer's scikit-learn version: run refit_partner_models.py")
    return {"models": models, "info": info}, ""


def partner_row(X_row: pd.DataFrame, dep_minutes: int, arr_minutes: int) -> pd.DataFrame:
    """Translate the app's one-row feature frame (this project's columns) into the partner's columns.

    The partner uses scheduled LOCAL minutes after midnight (not whole hours), so those come from the
    schedule leg directly; month and day_of_week come from the travel date already in X_row."""
    r = X_row.iloc[0]
    row = {"OP_UNIQUE_CARRIER": r["OP_UNIQUE_CARRIER"], "ORIGIN": r["ORIGIN"], "DEST": r["DEST"],
           "departure_minutes": int(dep_minutes), "arrival_minutes": int(arr_minutes),
           "CRS_ELAPSED_TIME": r["CRS_ELAPSED_TIME"], "DISTANCE": r["DISTANCE"],
           "month": r["MONTH"], "day_of_week": r["dow"]}
    for c in fc.WEATHER:                                    # identical column names and units
        row[c] = r[c]
    return pd.DataFrame([row])[GB_FEATURES]


def predict(bundle: dict, X_row: pd.DataFrame, dep_minutes: int, arr_minutes: int) -> dict:
    """Run both partner models for one flight."""
    frame = partner_row(X_row, dep_minutes, arr_minutes)
    gb = float(bundle["models"]["gb"].predict(frame[GB_FEATURES])[0])
    ridge = float(bundle["models"]["ridge"].predict(frame[RIDGE_FEATURES])[0])
    return {"typical_arrival_vs_schedule_min": gb,
            "delay_if_delayed_min": max(MIN_DELAY_IF_DELAYED, ridge),
            "weather_missing": bool(frame[fc.WEATHER].isna().any(axis=None))}
