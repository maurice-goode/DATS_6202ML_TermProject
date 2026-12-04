# %% [markdown]
# # REBUILD THE PARTNER'S TWO MODELS SO THEY RUN IN THIS APP
#
# WHY THIS FILE EXISTS
#   The partner's model files (arrival_delay_gb_weather_v1.joblib and ridge_delay_v1.joblib) were
#   saved with scikit-learn 1.5.2. This project (and the exported models) uses scikit-learn 1.8.0.
#   A joblib file can only be opened by the version that wrote it, and the partner's gradient
#   boosting file does NOT open under 1.8.0. One Streamlit app can only run one version.
#
# WHAT IT DOES
#   It rebuilds the SAME two models, with the SAME settings, on the SAME training rows and the SAME
#   date cutoff (2025-08-10), but with the scikit-learn version installed on this computer.
#   The settings below were read directly from the partner's original files:
#       * Gradient boosting: GradientBoostingRegressor(loss='huber', alpha=0.9, learning_rate=0.05,
#         max_depth=3, min_samples_leaf=30, n_estimators=100, random_state=42), trained on ALL
#         completed flights, predicting arrival delay in minutes (negative = early).
#       * Ridge: Ridge(alpha=1.0, solver='lsqr') on log(1 + delay), trained on flights delayed
#         15+ minutes only, no weather inputs.
#       * Both: text columns -> most-frequent fill + one-hot; numeric columns -> median fill +
#         standardize.
#   Run it once. It writes two new files into the model_artifacts folder.
#
# HOW TO USE THIS FILE IN VS CODE
#   * Every line that starts with `# %%` begins a "cell". Click "Run Cell" above it (or press
#     Shift+Enter) to run ONE cell at a time, in order, top to bottom.
#   * Or run everything at once:  python refit_partner_models.py


# %% 1. IMPORTS AND SETTINGS
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import TransformedTargetRegressor

import flight_common as fc          # shared file: folder paths

CUTOFF = pd.Timestamp("2025-08-10")      # the partner trained on dates BEFORE this day (same as our split)

# The partner's column names (different from ours: see the write-up for the full comparison)
CATEGORICAL = ["OP_UNIQUE_CARRIER", "ORIGIN", "DEST"]
BASE_NUMERIC = ["departure_minutes", "arrival_minutes", "CRS_ELAPSED_TIME", "DISTANCE", "month", "day_of_week"]
WEATHER = [f"{side}_{var}_previous_day2" for side in ("origin", "dest")
           for var in ("temperature_2m", "precipitation", "snowfall", "wind_speed_10m", "cloud_cover")]
GB_FEATURES = CATEGORICAL + BASE_NUMERIC + WEATHER        # 19 inputs (weather included)
RIDGE_FEATURES = CATEGORICAL + BASE_NUMERIC               # 9 inputs (no weather)

GB_FILE = fc.ARTIFACT_DIR / "partner_gb_weather_v1.joblib"
RIDGE_FILE = fc.ARTIFACT_DIR / "partner_ridge_v1.joblib"
print("scikit-learn on this computer:", sklearn.__version__)
print("Files will be written to:", fc.ARTIFACT_DIR)


# %% 2. LOAD THE TRAINING DATA AND BUILD THE PARTNER'S COLUMNS
# Same sample file the other models use. The partner's columns are our columns under other names:
#   departure_minutes = DEP_MINUTES, arrival_minutes = ARR_MINUTES, month = MONTH, day_of_week = weekday
path = fc.DATA_DIR / fc.INPUT_NAME
if not path.exists():
    path = sorted(fc.DATA_DIR.glob("*combined_sample*.csv"))[0]
data = pd.read_csv(path, low_memory=False)
data["date"] = pd.to_datetime(data["FL_DATE"])
data["departure_minutes"] = data["DEP_MINUTES"]
data["arrival_minutes"] = data["ARR_MINUTES"]
data["month"] = data["MONTH"]
data["day_of_week"] = data["date"].dt.dayofweek            # Monday = 0
print(f"Read {len(data):,} flights from {path.name}")

train = data[data["date"] < CUTOFF]
# Gradient boosting trains on every completed (not cancelled, not diverted) flight, early or late
gb_rows = train[train["ELIGIBLE_DELAY_CLASS"] == 1]
# Ridge trains only on flights that arrived 15 or more minutes late
ridge_rows = train[train["ELIGIBLE_DELAY_REG"] == 1]
print(f"Gradient boosting training rows: {len(gb_rows):,} | Ridge training rows: {len(ridge_rows):,}")


# %% 3. DEFINE THE TWO PIPELINES (settings copied from the partner's files)
def preprocessing(numeric_columns):
    """Text columns: fill blanks with the most common value, then one-hot. Numbers: fill blanks with
    the median, then standardize."""
    return ColumnTransformer([
        ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), numeric_columns),
    ])


gb_model = Pipeline([
    ("preprocess", preprocessing(BASE_NUMERIC + WEATHER)),
    ("regression", GradientBoostingRegressor(loss="huber", alpha=0.9, learning_rate=0.05, max_depth=3,
                                             min_samples_leaf=30, n_estimators=100, random_state=42)),
])

ridge_model = Pipeline([
    ("preprocess", preprocessing(BASE_NUMERIC)),
    ("regression", TransformedTargetRegressor(regressor=Ridge(alpha=1.0, solver="lsqr"),
                                              func=np.log1p, inverse_func=np.expm1)),
])
print("Pipelines defined.")


# %% 4. TRAIN BOTH MODELS
gb_model.fit(gb_rows[GB_FEATURES], gb_rows["ARR_DELAY"])          # predicts signed delay minutes
ridge_model.fit(ridge_rows[RIDGE_FEATURES], ridge_rows["ARR_DELAY"])   # predicts delay minutes if delayed
print("Both models trained.")


# %% 5. SANITY CHECK ON THE HELD-OUT DATES
# Held-out = flights on or after the cutoff date. MAE = average miss in minutes, RMSE = same idea but
# punishing big misses more (lower is better for both). The Ridge result should be about 46.1 minutes,
# the validation error the partner reported in ridge_delay_v1_metadata.json.
test = data[data["date"] >= CUTOFF]
test_all = test[test["ELIGIBLE_DELAY_CLASS"] == 1]       # every completed test flight
test_late = test[test["ELIGIBLE_DELAY_REG"] == 1]        # test flights that were 15+ minutes late

gb_err = test_all["ARR_DELAY"] - gb_model.predict(test_all[GB_FEATURES])
ridge_err = test_late["ARR_DELAY"] - np.maximum(15.0, ridge_model.predict(test_late[RIDGE_FEATURES]))
gb_mean_base = test_all["ARR_DELAY"] - gb_rows["ARR_DELAY"].mean()       # "always the training mean"
gb_med_base = test_all["ARR_DELAY"] - gb_rows["ARR_DELAY"].median()      # "always the training median"
ridge_base = test_late["ARR_DELAY"] - ridge_rows["ARR_DELAY"].median()   # "always the training median"

def summary(err):
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))), "bias": float(np.mean(err))}

TEST_METRICS = {
    "gradient_boosting_all_completed_flights": {"flights": int(len(test_all)), **summary(gb_err),
        "baseline_training_mean": summary(gb_mean_base), "baseline_training_median": summary(gb_med_base)},
    "ridge_flights_delayed_15_plus": {"flights": int(len(test_late)), **summary(ridge_err),
        "baseline_training_median": summary(ridge_base)},
}
g, r = TEST_METRICS["gradient_boosting_all_completed_flights"], TEST_METRICS["ridge_flights_delayed_15_plus"]
print(f"Gradient boosting, all completed test flights ({g['flights']:,}): MAE {g['MAE']:.1f} min "
      f"(always the training median {g['baseline_training_median']['MAE']:.1f}, mean {g['baseline_training_mean']['MAE']:.1f})")
print(f"Ridge, test flights delayed 15+ min ({r['flights']:,}): MAE {r['MAE']:.1f} min, RMSE {r['RMSE']:.1f} "
      f"(always the training median: MAE {r['baseline_training_median']['MAE']:.1f})")


# %% 6. SAVE THE FILES FOR THE APP
fc.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(gb_model, GB_FILE)
joblib.dump(ridge_model, RIDGE_FILE)

info = {
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "note": "Rebuilt from the partner's original models (scikit-learn 1.5.2) with identical settings, "
            "training rows and cutoff, using the scikit-learn version below so they load in this app.",
    "scikit_learn": sklearn.__version__, "cutoff_exclusive": str(CUTOFF.date()),
    "test_period_start": str(test["date"].min().date()), "test_period_end": str(test["date"].max().date()),
    "test_metrics": TEST_METRICS,
    "gradient_boosting": {"file": GB_FILE.name, "inputs": GB_FEATURES, "training_rows": int(len(gb_rows)),
                          "predicts": "arrival delay in minutes for any completed flight (negative = early)"},
    "ridge": {"file": RIDGE_FILE.name, "inputs": RIDGE_FEATURES, "training_rows": int(len(ridge_rows)),
              "predicts": "arrival delay in minutes IF the flight is delayed 15+ minutes (floor of 15)"},
}
(fc.ARTIFACT_DIR / "partner_models_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print("Saved:", GB_FILE.name, RIDGE_FILE.name, "and partner_models_info.json")
