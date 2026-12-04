"""
Test the saved production models on specific flights (or a random set) whose real outcomes
are known, and compare them with a teammate's predictions.

Three ways to run it (from the folder with the other project files):

  1) Specific flights from a CSV (e.g. the "same-flight comparison cases" table):
        python compare_flights.py --cases comparison_cases.csv
     The CSV needs these columns: FL_DATE, OP_UNIQUE_CARRIER, OP_CARRIER_FL_NUM, ORIGIN, DEST.
     Any extra columns are carried through. If it has teammate_p_delay and/or teammate_p_cancel
     columns, they are scored against the real outcomes next to this project's models.

  2) A random set of flights from the held-out TEST dates (a fairer comparison than a few cases):
        python compare_flights.py --random 500
     Send the output file to your teammate, have them fill in teammate_p_delay (and
     teammate_p_cancel), then run option 3.

  3) Score a results file that now includes teammate predictions:
        python compare_flights.py --score comparison_results.csv

  No arguments: runs six built-in example flights.

Flights are looked up in the FULL filtered BTS files (the 3% sample will rarely contain them).
The weather columns come from the data row itself (the same 48-hour-ahead forecast used in
training), so no internet connection is needed.
"""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

import flight_common as fc

KEYS = ["FL_DATE", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST"]
CHUNK_ROWS = 500_000
OUT_FILE = fc.DATA_DIR / "comparison_results.csv"

DEFAULT_CASES = pd.DataFrame(
    [("2025-12-14", "AA", 2449, "ORD", "AUS"), ("2025-12-02", "AA", 1441, "PHX", "LAX"),
     ("2025-11-01", "DL", 728, "DTW", "SEA"), ("2025-10-03", "AS", 378, "SEA", "BWI"),
     ("2025-12-06", "DL", 2004, "LAX", "DEN"), ("2025-10-14", "AA", 2654, "PHX", "MIA")],
    columns=KEYS)


# --------------------------------------------------------------------------- data access
def source_files():
    full = [p for p in sorted(fc.DATA_DIR.glob("bts_weather_2024_2025_clean_exploratory_revised*.csv"))
            if "sample" not in p.name and "combined" not in p.name]
    if full:
        return full, False
    sample = sorted(fc.DATA_DIR.glob("*combined_sample*.csv"))
    if not sample:
        raise FileNotFoundError(f"No BTS files found in {fc.DATA_DIR}")
    print("NOTE: only the 3% sample was found, so most flights will not be in the data.")
    return sample[:1], True


def load_models():
    d = fc.ARTIFACT_DIR
    meta = json.loads((d / "model_metadata.json").read_text(encoding="utf-8"))
    return meta, {"cancel": joblib.load(d / "production_cancel.joblib"),
                  "delay": joblib.load(d / "production_delay.joblib"),
                  "p50": joblib.load(d / "production_minutes_p50.joblib"),
                  "p80": joblib.load(d / "production_minutes_p80.joblib")}


def find_flights(cases: pd.DataFrame) -> pd.DataFrame:
    cases = cases.copy()
    cases["FL_DATE"] = pd.to_datetime(cases["FL_DATE"]).dt.strftime("%Y-%m-%d")
    cases["OP_CARRIER_FL_NUM"] = cases["OP_CARRIER_FL_NUM"].astype(int)
    dates, found = set(cases["FL_DATE"]), []
    files, _ = source_files()
    for p in files:
        for chunk in pd.read_csv(p, chunksize=CHUNK_ROWS, low_memory=False):
            hit = chunk[chunk["FL_DATE"].isin(dates)]
            if len(hit):
                found.append(hit)
    if not found:
        return pd.DataFrame()
    data = pd.concat(found, ignore_index=True)
    data["OP_CARRIER_FL_NUM"] = data["OP_CARRIER_FL_NUM"].astype(int)
    merged = cases.merge(data, on=KEYS, how="left", suffixes=("_case", ""), indicator=True)
    missing = merged[merged["_merge"] == "left_only"]
    if len(missing):
        print(f"\n{len(missing)} flight(s) were NOT found in the data files:")
        print(missing[KEYS].to_string(index=False))
    return merged[merged["_merge"] == "both"].drop(columns="_merge")


def random_flights(n: int, test_start: str, seed: int = 42) -> pd.DataFrame:
    parts, files = [], source_files()[0]
    for p in files:
        for chunk in pd.read_csv(p, chunksize=CHUNK_ROWS, low_memory=False):
            chunk = chunk[chunk["FL_DATE"] >= test_start]
            if len(chunk):
                parts.append(chunk.sample(frac=min(1.0, 0.1), random_state=seed))
    data = pd.concat(parts, ignore_index=True)
    return data.sample(n=min(n, len(data)), random_state=seed).reset_index(drop=True)


# --------------------------------------------------------------------------- predictions
def predict(rows: pd.DataFrame, meta: dict, models: dict) -> pd.DataFrame:
    rows = fc.add_features(rows)
    X = rows[fc.FEATURES]
    out = rows[KEYS + ["CRS_DEP_TIME"]].copy() if "CRS_DEP_TIME" in rows else rows[KEYS].copy()
    out["my_p_cancel"] = models["cancel"].predict_proba(X)[:, 1]
    out["my_p_delay"] = models["delay"].predict_proba(X)[:, 1]
    p50 = np.maximum(15.0, models["p50"].predict(X))
    out["my_median_delay_min"] = p50
    out["my_p80_delay_min"] = np.maximum(p50, models["p80"].predict(X))

    cancelled = rows["CANCELLED"].astype(float) == 1
    diverted = rows["DIVERTED"].astype(float) == 1
    out["actual_cancelled"] = cancelled.astype(int)
    out["actual_diverted"] = diverted.astype(int)
    out["actual_arr_delay_min"] = rows["ARR_DELAY"]
    out["actual_delayed15"] = np.where(cancelled | diverted, np.nan,
                                       (rows["ARR_DELAY"] >= 15).astype(float))
    # Only meaningful for flights that really were 15+ minutes late (the minutes models are
    # trained on delayed flights): real delay minus the predicted median delay.
    out["median_error_min"] = np.where(out["actual_delayed15"] == 1,
                                       out["actual_arr_delay_min"] - out["my_median_delay_min"], np.nan)
    test_start = meta["test_date_range"][0]
    out["date_in_my_test_period"] = rows["FL_DATE"].astype(str) >= test_start
    # carry through anything the user supplied (teammate predictions, notes, ...)
    extra = [c for c in rows.columns if c.startswith("teammate_") or c.endswith("_case")]
    for c in extra:
        out[c] = rows[c].values
    return out


# --------------------------------------------------------------------------- scoring
def side_by_side(df: pd.DataFrame) -> None:
    pairs = [("delay", "actual_delayed15", "my_p_delay", "teammate_p_delay"),
             ("cancellation", "actual_cancelled", "my_p_cancel", "teammate_p_cancel")]
    rows = []
    for task, y_col, mine, theirs in pairs:
        if y_col not in df:
            continue
        for who, col in (("this project", mine), ("teammate", theirs)):
            if col not in df or df[col].notna().sum() == 0:
                continue
            d = df.dropna(subset=[y_col, col])
            y, p = d[y_col].astype(int), d[col].clip(1e-6, 1 - 1e-6)
            if y.nunique() < 2:
                continue
            rows.append({"task": task, "who": who, "flights": len(d),
                         "actual_rate": round(y.mean(), 4),
                         "ROC_AUC": round(roc_auc_score(y, p), 4),
                         "PR_AUC": round(average_precision_score(y, p), 4),
                         "Brier": round(brier_score_loss(y, p), 4),
                         "LogLoss": round(log_loss(y, p, labels=[0, 1]), 4)})
    if rows:
        print("\nSide-by-side scores (lower Brier / log loss is better; higher AUC is better):")
        print(pd.DataFrame(rows).to_string(index=False))
    else:
        print("\nNot enough data to score (need both outcomes present, and teammate_p_* columns "
              "for a side-by-side).")


def show(df: pd.DataFrame) -> None:
    view = df.copy()
    for c in ("my_p_cancel", "my_p_delay"):
        view[c] = (view[c] * 100).round(1).astype(str) + "%"
    for c in ("my_median_delay_min", "my_p80_delay_min", "median_error_min"):
        view[c] = view[c].round(0)
    cols = [c for c in ["FL_DATE", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST",
                        "my_p_cancel", "my_p_delay", "my_median_delay_min", "my_p80_delay_min",
                        "actual_cancelled", "actual_arr_delay_min", "actual_delayed15",
                        "median_error_min", "date_in_my_test_period"] if c in view]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(view[cols].to_string(index=False))


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--cases", help="CSV of flights to test")
    g.add_argument("--random", type=int, help="number of random held-out test flights")
    g.add_argument("--score", help="results CSV that includes teammate_p_delay / teammate_p_cancel")
    args = ap.parse_args()

    if args.score:
        side_by_side(pd.read_csv(args.score))
        return

    meta, models = load_models()
    print(f"Models trained on {meta['train_date_range'][0]} to {meta['train_date_range'][1]}; "
          f"held-out test dates start {meta['test_date_range'][0]}.")
    if args.random:
        rows = random_flights(args.random, meta["test_date_range"][0])
        print(f"Drew {len(rows):,} random flights from the held-out test dates.")
    else:
        cases = pd.read_csv(args.cases) if args.cases else DEFAULT_CASES
        rows = find_flights(cases)
        if rows.empty:
            print("\nNone of the flights were found. Point DATA_DIR at the FULL filtered files "
                  "(the 3% sample rarely contains specific flights).")
            return

    result = predict(rows, meta, models)
    show(result) if len(result) <= 40 else print(result.describe().round(3).T.to_string())
    outside = (~result["date_in_my_test_period"]).sum()
    if outside:
        print(f"\nWARNING: {outside} flight(s) are on dates my models trained on, so their results are "
              "optimistic. For a fair comparison use flights on or after the test start date, and make "
              "sure your teammate's model was not trained on them either.")
    result.to_csv(OUT_FILE, index=False)
    print(f"\nSaved {len(result)} rows to {OUT_FILE}")
    side_by_side(result)


if __name__ == "__main__":
    main()
