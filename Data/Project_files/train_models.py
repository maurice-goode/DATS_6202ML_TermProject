# %% [markdown]
# # LAYER 1: Historical machine-learning models
#
# HOW TO USE THIS FILE IN VS CODE
#   * Every line that starts with `# %%` marks the beginning of a "cell".
#   * With the Python + Jupyter extensions installed, VS Code shows "Run Cell" above each cell.
#     Click it (or press Shift+Enter) to run ONE cell at a time. The results appear in the
#     Interactive Window, and variables stay in memory so the next cell can use them.
#   * RUN THE CELLS IN ORDER, top to bottom. Later cells use variables built by earlier ones.
#   * You can also run the whole file at once:  python train_models.py
#
# WHAT THE FILE DOES
#   1. Reads the combined sample file and builds features known >= 24 hours before departure
#      (schedule, calendar and the weather-forecast columns that are in the CSV).
#   2. Splits by DATE: the earliest 80% of dates train the models, the latest 20% test them.
#   3. Tunes and compares three models with date-based cross-validation:
#         single decision tree  ->  random forest  ->  histogram gradient boosting
#   4. Calibrates the probabilities, scores them on the held-out dates, and saves everything
#      the Streamlit app needs (models, explanatory trees, metrics, risk thresholds).


# %% 1. IMPORTS AND SETTINGS
# Libraries used below. Nothing here needs to be changed.
import json
import os
import platform
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier)
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             make_scorer, mean_absolute_error, mean_pinball_loss,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

import flight_common as fc          # shared file: paths, feature list, airport/region table

matplotlib.use("Agg")               # save charts as PNG files instead of opening windows
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ---- Settings you may want to change ----
TEST_SIZE = 0.20            # the latest 20% of dates are held out as the final test
N_CV_FOLDS = 4              # number of date-based cross-validation folds
MAX_TRAIN_ROWS = 600_000    # if the training data is bigger, use an evenly spaced subset (keeps date order)
RANDOM_STATE = 42           # makes random choices repeatable
# Set FLIGHT_FAST=1 in your environment for a quick test run (fewer trees, tiny tuning grid)
FAST = os.environ.get("FLIGHT_FAST") == "1"
# Cancellations are rare (about 1%), so training uses "balanced" class weights, which make the
# model pay more attention to cancellations. Probabilities are calibrated afterwards.
CLASS_WEIGHT = {"cancel": "balanced", "delay": None}
# How probabilities are calibrated (sigmoid is steadier when there are few positive examples)
CALIBRATION = {"cancel": "sigmoid", "delay": "isotonic"}
# Risk bands are RELATIVE to the historical base rate:
#   Moderate = at least (first number) x the base rate, High = at least (second number) x the base rate
RISK_MULTIPLIERS = {"cancel": (1.5, 3.0), "delay": (1.25, 1.75)}
# ------------------------------------------

fc.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)     # folder where everything is saved
print("Settings loaded. Output folder:", fc.ARTIFACT_DIR)


# %% 2. HELPER FUNCTIONS: reading data and splitting by date
# These cells only DEFINE functions (nothing runs yet).

def load_data():
    """Read the combined sample CSV, add the model features, and sort by date."""
    path = fc.DATA_DIR / fc.INPUT_NAME
    if not path.exists():                               # fall back if the file name differs slightly
        matches = sorted(fc.DATA_DIR.glob("*combined_sample*.csv"))
        if not matches:
            raise FileNotFoundError(f"No combined sample file found in {fc.DATA_DIR}")
        path = matches[0]
    print(f"Reading {path.name}")
    df = fc.add_features(pd.read_csv(path, low_memory=False))   # adds hour, weekday, holiday columns, etc.
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def date_split(df):
    """Chronological 80/20 split. The cutoff is a DATE, so all rows of one date stay together."""
    cutoff = df["date"].iloc[int(len(df) * (1 - TEST_SIZE))]
    return df["date"] < cutoff, cutoff                  # (True for training rows, cutoff date)


def date_folds(dates, n_splits=N_CV_FOLDS, first_frac=0.4):
    """Expanding-window cross-validation on whole dates.
    Fold 1 trains on the earliest dates and validates on the next block of dates, fold 2 trains on
    a longer stretch and validates on the block after that, and so on. The model never trains on
    dates that come after the ones it is validated on."""
    d = dates.values
    days = np.sort(np.unique(d))
    start = int(len(days) * first_frac)
    edges = np.linspace(start, len(days), n_splits + 1).astype(int)
    folds = []
    for k in range(n_splits):
        lo = days[edges[k]]
        hi = days[edges[k + 1]] if edges[k + 1] < len(days) else None
        train_idx = np.where(d < lo)[0]
        valid_idx = np.where((d >= lo) & ((d < hi) if hi is not None else True))[0]
        folds.append((train_idx, valid_idx))
    return folds


def stride_sample(frame, cap):
    """If there are more than `cap` rows, keep an evenly spaced subset (date order is preserved)."""
    if len(frame) <= cap:
        return frame
    keep = np.linspace(0, len(frame) - 1, cap).astype(int)
    return frame.iloc[keep]


print("Data helper functions defined.")


# %% 3. HELPER FUNCTIONS: the three models
# A "pipeline" bundles the data preparation and the model so they always travel together.
# The models read raw columns, so the SAME pipeline can be used later inside the app.

def onehot_pre():
    """Turn text columns (carrier, origin, destination) into 0/1 columns. Used by the tree and forest.
    Numeric columns, including all the weather forecast columns, pass through unchanged."""
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), fc.CAT)],
        remainder="passthrough", verbose_feature_names_out=False)


def ordinal_pre():
    """Turn text columns into category numbers. Gradient boosting reads these as categories.
    Numeric columns, including the weather columns, pass through unchanged."""
    return ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), fc.CAT)],
        remainder="passthrough", verbose_feature_names_out=False)


# Tells gradient boosting which columns are categories (the first three) and which are numbers
CAT_MASK = [True] * len(fc.CAT) + [False] * len(fc.NUM)


def candidates(class_weight):
    """The three models to compare, each with the settings that cross-validation will try."""
    n_trees = 40 if FAST else 200
    return {
        "Decision tree": (
            Pipeline([("pre", onehot_pre()),
                      ("model", DecisionTreeClassifier(class_weight=class_weight, random_state=RANDOM_STATE))]),
            {"model__max_depth": [3, 5] if FAST else [3, 4, 5, 6, 8],
             "model__min_samples_leaf": [100] if FAST else [50, 100, 200]}),
        "Random forest": (
            Pipeline([("pre", onehot_pre()),
                      ("model", RandomForestClassifier(
                          n_estimators=n_trees, max_features="sqrt", max_samples=0.5,
                          class_weight=("balanced_subsample" if class_weight else None),
                          n_jobs=-1, random_state=RANDOM_STATE))]),
            {"model__max_depth": [10] if FAST else [8, 14],
             "model__min_samples_leaf": [30] if FAST else [20, 60]}),
        "Gradient boosting": (
            Pipeline([("pre", ordinal_pre()),
                      ("model", HistGradientBoostingClassifier(
                          learning_rate=0.05, min_samples_leaf=100, l2_regularization=1.0,
                          categorical_features=CAT_MASK, class_weight=class_weight,
                          early_stopping=False, random_state=RANDOM_STATE))]),
            {"model__max_iter": [100] if FAST else [100, 250],
             "model__max_depth": [4] if FAST else [4, 6]}),
    }


print("Model helper functions defined.")


# %% 4. HELPER FUNCTIONS: scoring the probabilities
def expected_calibration_error(y, p, bins=10):
    """Average gap between predicted probability and the real rate, across 10 equal-sized groups.
    0 is perfect: when the model says 20%, about 20% of those flights really are delayed."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    ece = 0.0
    for b in np.unique(idx):
        m = idx == b
        ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return ece


def clf_metrics(y, p, base):
    """All classification scores in one dictionary.
    PR AUC / ROC AUC: how well flights are ranked (higher is better).
    Brier score / log loss: how good the probabilities are (lower is better).
    The 'base rate only' versions show what a model with no skill would score."""
    y = np.asarray(y)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"PR_AUC": average_precision_score(y, p), "ROC_AUC": roc_auc_score(y, p),
            "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, p, labels=[0, 1]),
            "ECE": expected_calibration_error(y, p),
            "Brier_base_rate_only": brier_score_loss(y, np.full(len(y), base)),
            "LogLoss_base_rate_only": log_loss(y, np.full(len(y), base), labels=[0, 1])}


print("Scoring helper functions defined.")


# %% 5. LOAD THE DATA, BUILD FEATURES, AND SPLIT BY DATE
df = load_data()                                  # one row per flight, with all model features
is_train, cutoff = date_split(df)                 # True = training row, False = held-out test row
print(f"{len(df):,} flights, {df['ORIGIN'].nunique()} origin airports | "
      f"train dates < {cutoff.date()} <= test dates")

# This dictionary collects everything that gets saved to model_metadata.json at the end
out = {
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "sklearn_version": sklearn.__version__, "python_version": platform.python_version(),
    "source_file": fc.INPUT_NAME, "n_rows_total": int(len(df)),
    "train_date_range": [str(df.loc[is_train, "date"].min().date()), str(df.loc[is_train, "date"].max().date())],
    "test_date_range": [str(df.loc[~is_train, "date"].min().date()), str(df.loc[~is_train, "date"].max().date())],
    "split": f"chronological {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} on whole dates",
    "cv": f"{N_CV_FOLDS} expanding-window date-based folds inside the training part",
    "features": {"categorical": fc.CAT, "numeric": fc.NUM, "all": fc.FEATURES,
                 "excluded_outcome_columns": fc.LEAKY,
                 "weather_note": "forecast values issued about 48 hours before the valid hour "
                                 "(Open-Meteo previous_day2), so they are available 24 h before departure"},
    "categories": {c: sorted(df[c].dropna().unique().tolist()) for c in fc.CAT},
    "tasks": {},
}

# The weather columns that come straight from the CSV and are given to every model:
print("\nWeather columns used as model inputs:")
for c in fc.WEATHER:
    print("  ", c)


# %% 6. PREPARE EACH PREDICTION TASK
# Each task answers one question and uses a different set of flights:
#   cancel : "Will the flight be cancelled?"      -> all flights
#   delay  : "Will it arrive 15+ minutes late?"   -> flights that were not cancelled or diverted
TASKS = {
    "cancel": {"label": "Cancellation probability", "mask": df["ELIGIBLE_CANCEL"] == 1, "target": "CANCELLED"},
    "delay": {"label": "Arrival delay >= 15 min probability", "mask": df["ELIGIBLE_DELAY_CLASS"] == 1,
              "target": "ARR_DEL15"},
}

DATA = {}                                         # per task: training rows, test rows, targets, CV folds
for key, t in TASKS.items():
    d = df[t["mask"]].reset_index(drop=True)
    train_flag = is_train[t["mask"]].values
    tr = stride_sample(d[train_flag], MAX_TRAIN_ROWS).reset_index(drop=True)   # training rows
    te = d[~train_flag].reset_index(drop=True)                                 # held-out test rows
    ytr, yte = tr[t["target"]].astype(int), te[t["target"]].astype(int)        # 1 = event happened
    DATA[key] = {"tr": tr, "te": te, "ytr": ytr, "yte": yte, "base": float(ytr.mean()),
                 "folds": date_folds(tr["date"])}
    print(f"{t['label']}: train {len(tr):,} rows ({tr['date'].min().date()} to {tr['date'].max().date()}), "
          f"event rate {ytr.mean():.2%} | test {len(te):,} rows "
          f"({te['date'].min().date()} to {te['date'].max().date()}), rate {yte.mean():.2%}")


# %% 7. TUNE THE THREE MODELS WITH DATE-BASED CROSS-VALIDATION
# For each model, GridSearchCV tries every setting in the grid on the date-based folds and
# keeps the setting with the best average PR AUC. (PR AUC suits rare events like cancellations.)
# Models are compared HERE, using only training dates. The test dates are not touched.
TUNED, CV_ROWS = {}, {}
for key, D in DATA.items():
    print(f"\n=== {TASKS[key]['label']} ===")
    TUNED[key], CV_ROWS[key] = {}, []
    for name, (pipe, grid) in candidates(CLASS_WEIGHT[key]).items():
        search = GridSearchCV(pipe, grid, cv=D["folds"], n_jobs=1, refit=False,
                              scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"})
        search.fit(D["tr"][fc.FEATURES], D["ytr"])          # features include the weather columns
        cvr = pd.DataFrame(search.cv_results_)
        best = cvr["mean_test_pr_auc"].idxmax()              # row with the best average PR AUC
        params = {k.replace("model__", ""): v for k, v in cvr.loc[best, "params"].items()}
        TUNED[key][name] = pipe.set_params(**cvr.loc[best, "params"])   # model with the winning settings
        CV_ROWS[key].append({"model": name, "CV_PR_AUC": cvr.loc[best, "mean_test_pr_auc"],
                             "CV_PR_AUC_std": cvr.loc[best, "std_test_pr_auc"],
                             "CV_ROC_AUC": cvr.loc[best, "mean_test_roc_auc"], "best_params": params})
        print(f"  {name:<18} CV PR AUC {cvr.loc[best, 'mean_test_pr_auc']:.3f} "
              f"(+/-{cvr.loc[best, 'std_test_pr_auc']:.3f})  settings {params}")


# %% 8. CALIBRATE THE PROBABILITIES AND PREDICT THE TEST DATES
# Balanced weights help the models notice rare cancellations but inflate the raw probabilities.
# Calibration re-scales them so "10%" really means about 10%. Each date fold trains a copy of the
# model and calibrates it on the later validation block; the copies' predictions are averaged.
CAL, PROBS = {}, {}
for key, D in DATA.items():
    CAL[key], PROBS[key] = {}, {}
    for name, tuned in TUNED[key].items():
        calibrated = CalibratedClassifierCV(tuned, method=CALIBRATION[key], cv=D["folds"], ensemble=True)
        calibrated.fit(D["tr"][fc.FEATURES], D["ytr"])
        CAL[key][name] = calibrated                                              # the model that gets saved
        PROBS[key][name] = calibrated.predict_proba(D["te"][fc.FEATURES])[:, 1]  # P(event) for each test flight
    print(f"{TASKS[key]['label']}: calibrated and predicted {len(D['te']):,} test flights")


# %% 9. TEST-SET RESULTS AND CHOOSING THE PRODUCTION MODEL
# The production model per task is the one with the best cross-validation PR AUC (step 7),
# chosen WITHOUT looking at the test dates. The test results below are the honest final scores.
SELECTED, TEST_ROWS, CV_DF = {}, {}, {}
for key, D in DATA.items():
    CV_DF[key] = pd.DataFrame(CV_ROWS[key]).set_index("model")
    SELECTED[key] = CV_DF[key]["CV_PR_AUC"].idxmax()
    TEST_ROWS[key] = {n: clf_metrics(D["yte"], p, D["base"]) for n, p in PROBS[key].items()}
    table = pd.DataFrame(TEST_ROWS[key]).T
    print(f"\n=== {TASKS[key]['label']}: test-set results (calibrated probabilities) ===")
    print(table[["PR_AUC", "ROC_AUC", "Brier", "LogLoss", "ECE"]].round(4).to_string())
    print(f"No-skill reference: Brier {table['Brier_base_rate_only'].iloc[0]:.4f}, "
          f"log loss {table['LogLoss_base_rate_only'].iloc[0]:.4f}, PR AUC = base rate {D['yte'].mean():.4f}")
    print(f"Selected production model (best CV PR AUC): {SELECTED[key]}")


# %% 10. CALIBRATION CHARTS
# A calibration chart plots predicted probability (x) against the real rate (y).
# Points near the dashed diagonal mean the probabilities can be trusted.
for key, D in DATA.items():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for name, p in PROBS[key].items():
        frac, mean = calibration_curve(D["yte"], p, n_bins=10, strategy="quantile")
        axes[0].plot(mean, frac, marker="o", label=name)
    top = max(axes[0].get_xlim()[1], axes[0].get_ylim()[1])
    axes[0].plot([0, top], [0, top], "k--", lw=1, label="Perfect")
    axes[0].set(xlabel="Predicted probability", ylabel="Observed rate",
                title=f"{TASKS[key]['label']}: calibration (test set)")
    axes[0].legend()
    axes[1].hist(PROBS[key][SELECTED[key]], bins=40, color="#2a6f97")
    axes[1].set(xlabel="Predicted probability", ylabel="Flights", title=f"Predictions, {SELECTED[key]}")
    fig.tight_layout()
    fig.savefig(fc.ARTIFACT_DIR / f"calibration_{key}.png", dpi=130)
    plt.close(fig)
print("Saved calibration charts to", fc.ARTIFACT_DIR)


# %% 11. EXPLANATORY DECISION TREES
# These shallow trees (3 levels deep) are for EXPLAINING, not for predicting. They are trained
# without class weights so the percentages in each leaf are real historical rates. The app shows
# which path a flight follows through them. The production models are the calibrated ones above.
for key, D in DATA.items():
    expl = Pipeline([("pre", onehot_pre()),
                     ("model", DecisionTreeClassifier(max_depth=3, min_samples_leaf=200,
                                                      random_state=RANDOM_STATE))])
    expl.fit(D["tr"][fc.FEATURES], D["ytr"])
    names = expl.named_steps["pre"].get_feature_names_out()
    fig, ax = plt.subplots(figsize=(22, 8))
    plot_tree(expl.named_steps["model"], feature_names=names, class_names=["No", "Yes"],
              filled=True, proportion=True, fontsize=8, ax=ax)
    fig.savefig(fc.ARTIFACT_DIR / f"explain_tree_{key}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    (fc.ARTIFACT_DIR / f"explain_tree_{key}_rules.txt").write_text(
        export_text(expl.named_steps["model"], feature_names=list(names)), encoding="utf-8")
    joblib.dump(expl, fc.ARTIFACT_DIR / f"explain_tree_{key}.joblib")
    print(f"{TASKS[key]['label']}: saved explanatory tree (picture, text rules, model)")


# %% 12. RISK THRESHOLDS
# "Low / Moderate / High" are relative to how common the event is historically.
# Example: if 1% of flights are cancelled and the multipliers are 1.5 and 3, then Moderate starts
# at 1.5% and High at 3%. The table shows the REAL rate in each band on the test dates, which
# tells you whether the bands actually separate risky flights from safe ones.
RISK, BAND_TABLES = {}, {}
for key, D in DATA.items():
    moderate, high = (m * D["base"] for m in RISK_MULTIPLIERS[key])
    RISK[key] = {"moderate": float(moderate), "high": float(high)}
    bands = pd.cut(PROBS[key][SELECTED[key]], [-np.inf, moderate, high, np.inf], labels=["Low", "Moderate", "High"])
    BAND_TABLES[key] = (pd.DataFrame({"band": bands, "y": D["yte"].values})
                        .groupby("band", observed=False)["y"].agg(flights="size", observed_rate="mean"))
    print(f"\n{TASKS[key]['label']}: risk bands on the test set "
          f"(Moderate >= {moderate:.2%}, High >= {high:.2%})")
    print(BAND_TABLES[key].round(4).to_string())


# %% 13. SAVE THE CLASSIFICATION MODELS AND RECORD THEIR METRICS
# production_<task>.joblib is the file the Streamlit app loads.
for key, D in DATA.items():
    for name, model in CAL[key].items():                       # save all three for comparison
        joblib.dump(model, fc.ARTIFACT_DIR / f"model_{key}_{name.lower().replace(' ', '_')}.joblib")
    joblib.dump(CAL[key][SELECTED[key]], fc.ARTIFACT_DIR / f"production_{key}.joblib")

    out["tasks"][key] = {
        "label": TASKS[key]["label"], "selected_model": SELECTED[key],
        "selection_rule": "highest mean date-fold CV PR AUC",
        "train_rows": int(len(D["tr"])), "test_rows": int(len(D["te"])),
        "train_positive_rate": D["base"], "test_positive_rate": float(D["yte"].mean()),
        "cv": CV_DF[key].reset_index().to_dict(orient="records"),
        "test_metrics": {n: {k: float(v) for k, v in r.items()} for n, r in TEST_ROWS[key].items()},
        "risk_thresholds": {**RISK[key], "rule": f"Moderate >= {RISK_MULTIPLIERS[key][0]}x and High >= "
                                                 f"{RISK_MULTIPLIERS[key][1]}x the training base rate"},
        "risk_band_test_rates": {str(k): {"flights": int(v["flights"]),
                                          "observed_rate": None if pd.isna(v["observed_rate"]) else float(v["observed_rate"])}
                                 for k, v in BAND_TABLES[key].iterrows()},
        "class_weight_in_training": CLASS_WEIGHT[key], "calibration": CALIBRATION[key],
    }
    print(f"{TASKS[key]['label']}: saved models (production = {SELECTED[key]})")


# %% 14. DELAY MINUTES: median and 80th percentile (flights delayed 15+ minutes only)
# These models predict HOW LATE a delayed flight will be. "Quantile" gradient boosting predicts a
# chosen percentile instead of an average: the 50th percentile is the median delay, and the 80th
# percentile is a "bad case" estimate (4 out of 5 delayed flights should be no later than this).
mask = df["ELIGIBLE_DELAY_REG"] == 1
d = df[mask].reset_index(drop=True)
train_flag = is_train[mask].values
tr_m = stride_sample(d[train_flag], MAX_TRAIN_ROWS).reset_index(drop=True)
te_m = d[~train_flag].reset_index(drop=True)
folds_m = date_folds(tr_m["date"])
y_m = te_m["ARR_DELAY"]
print(f"Delay minutes: train {len(tr_m):,} delayed flights | test {len(te_m):,}")

minute_metrics = {"baseline_train_median_MAE": float(
    mean_absolute_error(y_m, np.full(len(y_m), tr_m["ARR_DELAY"].median())))}   # "always guess the median"
minute_models = {}
for q, tag in ((0.5, "p50"), (0.8, "p80")):
    pipe = Pipeline([("pre", ordinal_pre()),
                     ("model", HistGradientBoostingRegressor(
                         loss="quantile", quantile=q, learning_rate=0.05, min_samples_leaf=100,
                         l2_regularization=1.0, categorical_features=CAT_MASK, early_stopping=False,
                         random_state=RANDOM_STATE))])
    search = GridSearchCV(pipe, {"model__max_iter": [100] if FAST else [100, 250],
                                 "model__max_depth": [3] if FAST else [3, 5]},
                          cv=folds_m, scoring=make_scorer(mean_pinball_loss, alpha=q, greater_is_better=False),
                          n_jobs=1, refit=True)
    search.fit(tr_m[fc.FEATURES], tr_m["ARR_DELAY"])
    pred = search.predict(te_m[fc.FEATURES])
    minute_models[tag] = search.best_estimator_
    minute_metrics[tag] = {
        "pinball_loss": float(mean_pinball_loss(y_m, pred, alpha=q)),
        "baseline_pinball_loss": float(mean_pinball_loss(y_m, np.full(len(y_m), tr_m["ARR_DELAY"].quantile(q)), alpha=q)),
        "coverage": float(np.mean(y_m <= pred)),        # share of real delays at or below the prediction
        "target_coverage": q, "MAE": float(mean_absolute_error(y_m, pred)),
        "cv_pinball_loss": float(-search.best_score_),
        "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()}}
    print(f"  {tag}: pinball {minute_metrics[tag]['pinball_loss']:.2f} "
          f"(baseline {minute_metrics[tag]['baseline_pinball_loss']:.2f}), "
          f"coverage {minute_metrics[tag]['coverage']:.0%} (target {q:.0%}), MAE {minute_metrics[tag]['MAE']:.1f} min")
print(f"  baseline (always the training median) MAE: {minute_metrics['baseline_train_median_MAE']:.1f} min")

joblib.dump(minute_models["p50"], fc.ARTIFACT_DIR / "production_minutes_p50.joblib")
joblib.dump(minute_models["p80"], fc.ARTIFACT_DIR / "production_minutes_p80.joblib")
out["tasks"]["minutes"] = {"label": "Delay minutes if delayed >= 15 min",
                           "train_rows": int(len(tr_m)), "test_rows": int(len(te_m)), "metrics": minute_metrics}


# %% 15. SAVE THE METADATA AND THE METRICS TABLE
# model_metadata.json holds the feature list, training dates, validation metrics and risk
# thresholds. The Streamlit app reads it to show model performance.
(fc.ARTIFACT_DIR / "model_metadata.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

rows = []
for key in ("cancel", "delay"):
    for n, m in out["tasks"][key]["test_metrics"].items():
        rows.append({"task": key, "model": n, **m, "selected": n == out["tasks"][key]["selected_model"]})
pd.DataFrame(rows).to_csv(fc.ARTIFACT_DIR / "validation_metrics.csv", index=False)

print("Saved models, explanatory trees, calibration charts, metadata and metrics to:")
print("  ", fc.ARTIFACT_DIR)
