# %% [markdown]
# # COMPARE THIS PROJECT'S MODELS WITH THE PARTNER'S MODELS
#
# Run train_models.py and refit_partner_models.py first. This file then scores BOTH sets of models on the
# same held-out test dates and prints the tables used in the final write-up.
#
# HOW TO USE THIS FILE IN VS CODE
#   * Every line that starts with `# %%` begins a "cell". Click "Run Cell" above it (or press
#     Shift+Enter) to run ONE cell at a time, in order, top to bottom.
#   * Or run everything at once:  python compare_partner_models.py


# %% 1. IMPORTS AND SETTINGS
import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

import flight_common as fc
import partner_models as pm

N_BOOTSTRAP = 1000          # resamples used to judge whether a difference is bigger than random noise
RNG = np.random.RandomState(0)
print("Artifact folder:", fc.ARTIFACT_DIR)


# %% 2. LOAD THE DATA AND ALL MODELS
meta = json.loads((fc.ARTIFACT_DIR / "model_metadata.json").read_text(encoding="utf-8"))
CUTOFF = pd.Timestamp(meta["test_date_range"][0])            # test dates start here (same cutoff for everyone)

path = fc.DATA_DIR / fc.INPUT_NAME
if not path.exists():
    path = sorted(fc.DATA_DIR.glob("*combined_sample*.csv"))[0]
data = fc.add_features(pd.read_csv(path, low_memory=False))
# The partner's column names (see partner_models.py)
data["departure_minutes"] = data["DEP_MINUTES"]
data["arrival_minutes"] = data["ARR_MINUTES"]
data["month"] = data["MONTH"]
data["day_of_week"] = data["dow"]

mine = {k: joblib.load(fc.ARTIFACT_DIR / f"production_{k}.joblib") for k in ("delay", "minutes_p50", "minutes_p80")}
bundle, message = pm.load()
assert bundle is not None, message                          # run refit_partner_models.py if this fails
gb, ridge = bundle["models"]["gb"], bundle["models"]["ridge"]

train, test = data[data["date"] < CUTOFF], data[data["date"] >= CUTOFF]
late = test[test["ELIGIBLE_DELAY_REG"] == 1].copy()          # test flights that were 15+ minutes late
completed = test[test["ELIGIBLE_DELAY_CLASS"] == 1].copy()   # every completed test flight
print(f"Test dates start {CUTOFF.date()}: {len(late):,} delayed flights, {len(completed):,} completed flights")


# %% 3. DELAY MINUTES, FOR FLIGHTS THAT WERE DELAYED 15+ MINUTES
# Four estimates of "how late, if delayed". MAE = average miss in minutes, RMSE punishes big misses more,
# bias = actual minus predicted on average (positive = the model runs low).
y = late["ARR_DELAY"].values
late["my_median"] = np.maximum(15.0, mine["minutes_p50"].predict(late[fc.FEATURES]))
late["my_p80"] = np.maximum(late["my_median"], mine["minutes_p80"].predict(late[fc.FEATURES]))
late["partner_ridge"] = np.maximum(15.0, ridge.predict(late[pm.RIDGE_FEATURES]))
late["partner_gb"] = np.maximum(15.0, gb.predict(late[pm.GB_FEATURES]))     # not built for this question
late["baseline_median"] = train.loc[train["ELIGIBLE_DELAY_REG"] == 1, "ARR_DELAY"].median()
late["blend_median_ridge"] = (late["my_median"] + late["partner_ridge"]) / 2

rows = []
for col in ["baseline_median", "my_median", "partner_ridge", "partner_gb", "blend_median_ridge", "my_p80"]:
    e = y - late[col].values
    rows.append({"estimate": col, "MAE": np.mean(np.abs(e)), "median_abs_error": np.median(np.abs(e)),
                 "RMSE": np.sqrt(np.mean(e ** 2)), "bias": e.mean()})
minutes_table = pd.DataFrame(rows).round(1)
print(minutes_table.to_string(index=False))
print(f"\nMy 80th percentile covered {np.mean(y <= late['my_p80']):.0%} of delayed test flights (target 80%)")


# %% 4. IS A DIFFERENCE BIGGER THAN RANDOM NOISE?
# Paired bootstrap on the same delayed test flights: how much better or worse is model A than model B
# in average miss, with a 95% range. If the range includes 0, the difference could be chance.
# (Flights on the same day are related, so these ranges are somewhat optimistic.)
def paired(a, b):
    diff = np.abs(y - late[a].values) - np.abs(y - late[b].values)
    picks = RNG.randint(0, len(diff), (N_BOOTSTRAP, len(diff)))
    means = diff[picks].mean(axis=1)
    return diff.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)

pair_rows = []
for a, b in [("partner_ridge", "my_median"), ("my_median", "baseline_median"), ("partner_ridge", "baseline_median")]:
    m, lo, hi = paired(a, b)
    pair_rows.append({"model A minus model B": f"{a} minus {b}", "difference (min)": m, "95% low": lo, "95% high": hi})
pair_table = pd.DataFrame(pair_rows).round(2)
print("Negative = model A has the smaller average miss:")
print(pair_table.to_string(index=False))


# %% 5. THE PARTNER'S GRADIENT BOOSTING ON EVERY COMPLETED FLIGHT
# This model answers a different question (typical arrival vs schedule, early or late), so it is compared
# with the simplest alternatives: always guessing the historical median or mean.
ya = completed["ARR_DELAY"].values
completed["partner_gb"] = gb.predict(completed[pm.GB_FEATURES])
hist = train.loc[train["ELIGIBLE_DELAY_CLASS"] == 1, "ARR_DELAY"]
rows = []
for label, pred in [("partner gradient boosting", completed["partner_gb"].values),
                    ("always the training median", np.full(len(ya), hist.median())),
                    ("always the training mean", np.full(len(ya), hist.mean()))]:
    e = ya - pred
    rows.append({"estimate": label, "MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e ** 2)), "bias": e.mean()})
all_table = pd.DataFrame(rows).round(1)
print(all_table.to_string(index=False))


# %% 6. CAN THE TWO APPROACHES BE BLENDED INTO A BETTER DELAY-RISK RANKING?
# Delay probability comes only from this project's classifier. Here we also try using the partner's expected
# minutes as a ranking score for "delayed 15+ min", and an equal blend of both rankings.
completed["my_p_delay"] = mine["delay"].predict_proba(completed[fc.FEATURES])[:, 1]
completed["rank_blend"] = (rankdata(completed["my_p_delay"]) + rankdata(completed["partner_gb"])) / 2
yc = completed["ARR_DEL15"].astype(int).values
rows = []
for label, score in [("this project's delay model", completed["my_p_delay"]),
                     ("partner gradient boosting (expected minutes)", completed["partner_gb"]),
                     ("equal rank blend of both", completed["rank_blend"])]:
    rows.append({"score": label, "ROC_AUC": roc_auc_score(yc, score), "PR_AUC": average_precision_score(yc, score)})
rank_table = pd.DataFrame(rows).round(4)
print(rank_table.to_string(index=False))
print(f"\nCorrelation between the two models' scores: {np.corrcoef(completed['my_p_delay'], completed['partner_gb'])[0, 1]:.2f}")

bands = meta["tasks"]["delay"]["risk_thresholds"]
completed["risk_band"] = pd.cut(completed["my_p_delay"], [-1, bands["moderate"], bands["high"], 2],
                                labels=["Low", "Moderate", "High"])
band_table = (completed.groupby("risk_band", observed=True)
              .agg(flights=("partner_gb", "size"), partner_expected_min=("partner_gb", "mean"),
                   actual_average_min=("ARR_DELAY", "mean"), actual_delay_rate=("ARR_DEL15", "mean")).round(2))
print("\nBy this project's delay-risk band:")
print(band_table.to_string())


# %% 7. SAVE THE TABLES
out_dir = fc.ARTIFACT_DIR / "partner_comparison"
out_dir.mkdir(exist_ok=True)
minutes_table.to_csv(out_dir / "delay_minutes_if_delayed.csv", index=False)
pair_table.to_csv(out_dir / "paired_differences.csv", index=False)
all_table.to_csv(out_dir / "partner_gb_all_completed.csv", index=False)
rank_table.to_csv(out_dir / "delay_risk_ranking.csv", index=False)
band_table.to_csv(out_dir / "by_risk_band.csv")
print("Saved tables to", out_dir)
