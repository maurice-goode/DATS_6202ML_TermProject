# %% [markdown]
# # BUILD THE SCHEDULE LOOKUP TABLE (used by the Streamlit app)
#
# WHY THIS FILE EXISTS
#   The BTS data is historical, so there is no live schedule to look up. When a user types a
#   carrier, flight number and date, the app needs to know the flight's origin, destination and
#   scheduled times. This file builds a small table from the MOST RECENT WEEKS of data:
#   "on this weekday, this carrier and flight number flew this route at these times".
#   Airlines repeat their schedules week after week, so this is a good estimate, but it is an
#   inference, not a live schedule.
#
# IMPORTANT
#   Use the FULL filtered files (not the 3% sample). The sample holds only about 3% of flights,
#   so most flights a user types in would not be found.
#
# HOW TO USE THIS FILE IN VS CODE
#   * Every line that starts with `# %%` begins a "cell". With the Python + Jupyter extensions,
#     click "Run Cell" above it (or press Shift+Enter) to run ONE cell at a time.
#   * Run the cells in order, top to bottom. Later cells use variables from earlier ones.
#   * You can also run everything at once:  python build_schedule.py


# %% 1. IMPORTS AND SETTINGS
import json
from datetime import date

import pandas as pd

import flight_common as fc          # shared file: folder paths and the airport table

# ---- Settings you may want to change ----
LOOKBACK_DAYS = 56      # use only the most recent 8 weeks of flights (56 days)
CHUNK_ROWS = 500_000    # the big files are read in pieces of this many rows to save memory
# Columns needed from the big files (reading only these keeps the process fast)
USECOLS = ["FL_DATE", "OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST",
           "DEP_MINUTES", "ARR_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"]
# If cell 2 cannot find your files automatically, list their EXACT names here (inside your Data
# folder). Example: ["bts_weather_2024_2025_clean_exploratory_revised.csv",
#                    "bts_weather_2024_2025_clean_exploratory_revised_batch2.csv"]
# Leave it as an empty list [] to search automatically.
SOURCE_FILES = []
# A "schedule row" is one unique combination of these columns
KEYS = ["OP_UNIQUE_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST", "dow",
        "DEP_MINUTES", "ARR_MINUTES", "CRS_ELAPSED_TIME", "DISTANCE"]
# ------------------------------------------

print("Data folder:", fc.DATA_DIR)
print("Output file:", fc.SCHEDULE_FILE)


# %% 2. FIND THE FILES TO READ
# Looks in your Data folder (set in flight_common.py as DATA_DIR) for the full filtered files from
# the airport-filtering step. Any CSV with "revised" in its name counts, except sample, combined
# and results files. If none are found it falls back to the 3% sample and warns you.
# If it cannot find ANY file, it prints the CSV files it can see so you can spot the problem.
def list_csvs():
    """Print every CSV in the data folder (helps diagnose a wrong folder or file name)."""
    print(f"Data folder: {fc.DATA_DIR}")
    print("Folder exists:", fc.DATA_DIR.exists())
    if fc.DATA_DIR.exists():
        csvs = sorted(fc.DATA_DIR.glob("*.csv"))
        print(f"CSV files found there ({len(csvs)}):")
        for p in csvs:
            print(f"   {p.name}   ({p.stat().st_size / 1e6:,.0f} MB)")


def find_sources():
    if SOURCE_FILES:                                         # you named the files yourself
        files = [fc.DATA_DIR / name for name in SOURCE_FILES]
        missing = [p.name for p in files if not p.exists()]
        if missing:
            list_csvs()
            raise FileNotFoundError(f"These SOURCE_FILES were not found in the data folder: {missing}")
        return files, False
    full = [p for p in sorted(fc.DATA_DIR.glob("*revised*.csv"))
            if not any(word in p.name.lower() for word in ("sample", "combined", "result"))]
    if full:
        return full, False                                   # (files, is_sample)
    sample = sorted(fc.DATA_DIR.glob("*combined_sample*.csv"))
    if sample:
        print("WARNING: using the 3% sample. Most flights will be missing from the lookup.\n"
              "         Make the FULL filtered files available in the data folder for the real app.")
        return sample[:1], True
    list_csvs()
    raise FileNotFoundError(
        "No usable BTS files found. Check that DATA_DIR in flight_common.py is your Data folder, "
        "or list the exact file names in SOURCE_FILES (cell 1).")


sources, is_sample = find_sources()
print("Reading:", ", ".join(p.name for p in sources))


# %% 3. FIND THE NEWEST FLIGHT DATE IN THE DATA
# First pass: read ONLY the date column (fast) to learn the latest date. The lookback window
# (the most recent 56 days) is counted back from this date, not from today's date.
latest = max(pd.to_datetime(chunk["FL_DATE"]).max()
             for p in sources
             for chunk in pd.read_csv(p, usecols=["FL_DATE"], chunksize=CHUNK_ROWS))

# For the sample, keep every row (it is already sparse). For full files, keep only recent weeks.
cutoff = pd.Timestamp.min if is_sample else latest - pd.Timedelta(days=LOOKBACK_DAYS)
print(f"Latest flight date in the data: {latest.date()}")
print("Keeping flights from:", "all dates (sample)" if is_sample else f"{cutoff.date()} onward")


# %% 4. READ THE RECENT FLIGHTS
# Second pass: read the needed columns in chunks and keep only flights on or after the cutoff.
# Also add `dow` = day of week (0 = Monday ... 6 = Sunday), because schedules repeat weekly.
parts = []
for p in sources:
    for chunk in pd.read_csv(p, usecols=USECOLS, chunksize=CHUNK_ROWS, low_memory=False):
        chunk["FL_DATE"] = pd.to_datetime(chunk["FL_DATE"])
        chunk = chunk[chunk["FL_DATE"] >= cutoff]
        chunk["dow"] = chunk["FL_DATE"].dt.dayofweek
        parts.append(chunk)
data = pd.concat(parts, ignore_index=True)
print(f"Recent flights kept: {len(data):,}")


# %% 5. COLLAPSE THE FLIGHTS INTO A SCHEDULE TABLE
# Many rows describe the same scheduled flight on different dates. Group them so there is one
# row per unique (carrier, flight number, route, weekday, scheduled times), and count how many
# times each one was seen. The app picks the most frequently seen version for a given weekday.
sched = (data.groupby(KEYS, as_index=False)
             .agg(times_seen=("FL_DATE", "size"), last_seen=("FL_DATE", "max")))
sched["last_seen"] = sched["last_seen"].dt.date.astype(str)
print(f"Schedule rows: {len(sched):,} | carriers: {sched['OP_UNIQUE_CARRIER'].nunique()} | "
      f"distinct flight numbers: {sched.groupby(['OP_UNIQUE_CARRIER', 'OP_CARRIER_FL_NUM']).ngroups:,}")

# Check: the app covers 25 airports. If some are missing, one of the filtered files is probably
# missing too (for example the second batch of airports was saved over the first).
found = set(sched["ORIGIN"])
missing_airports = sorted(set(fc.AIRPORTS) - found)
print(f"Origin airports in the schedule: {len(found)} of {len(fc.AIRPORTS)}")
if missing_airports:
    print("WARNING: no flights found for:", ", ".join(missing_airports),
          "\n         Make sure BOTH filtered files (12-airport and 13-airport batches) are in the data folder.")
sched.head()


# %% 6. SAVE THE TABLE AND ITS DETAILS
# schedule_lookup.csv is what the Streamlit app reads. schedule_meta.json records how recent
# the data is, so the app can tell users how old the inferred schedule is.
fc.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
sched.to_csv(fc.SCHEDULE_FILE, index=False)

meta = {"latest_data_date": str(latest.date()),
        "lookback_days": None if is_sample else LOOKBACK_DAYS,
        "source_files": [p.name for p in sources], "is_sample": is_sample,
        "built_on": str(date.today()), "rows": int(len(sched))}
(fc.ARTIFACT_DIR / "schedule_meta.json").write_text(json.dumps(meta, indent=2))

print(f"Wrote {len(sched):,} schedule rows to {fc.SCHEDULE_FILE}")
print(f"Latest flight date in the data: {latest.date()}")


# %% 7. OPTIONAL CHECK: LOOK UP ONE FLIGHT
# Change the carrier and flight number below to test the lookup, the same way the app does it.
# It shows each route that flight flies on the chosen weekday, with its scheduled local times.
CHECK_CARRIER = sched["OP_UNIQUE_CARRIER"].iloc[0]          # for example "DL" or "AA"
CHECK_NUMBER = int(sched["OP_CARRIER_FL_NUM"].iloc[0])      # for example 1332
CHECK_WEEKDAY = 2                                           # 0 = Monday ... 6 = Sunday

hits = sched[(sched["OP_UNIQUE_CARRIER"] == CHECK_CARRIER) &
             (sched["OP_CARRIER_FL_NUM"] == CHECK_NUMBER) & (sched["dow"] == CHECK_WEEKDAY)]
hits = hits.assign(departs=hits["DEP_MINUTES"].map(fc.fmt_clock),
                   arrives=hits["ARR_MINUTES"].map(fc.fmt_clock))
print(f"{CHECK_CARRIER}{CHECK_NUMBER} on weekday {CHECK_WEEKDAY}:")
print(hits[["ORIGIN", "DEST", "departs", "arrives", "times_seen", "last_seen"]].to_string(index=False)
      if len(hits) else "  not found for that weekday (try another CHECK_WEEKDAY)")
