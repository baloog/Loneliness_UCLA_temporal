import os
import pandas as pd
from collections import Counter

# =========================================================
# PATH
# =========================================================

DATASET_PATH = r"F:\PythonProject\prjoect4lonely\data\raw\Loneliness_Dataset_Nov10"

# =========================================================
# STORAGE VARIABLES
# =========================================================

participants_with_ema = []
participants_missing_ema = []

rows_per_participant = {}
missing_value_summary = {}
duplicate_date_summary = {}
date_range_summary = {}

all_lonely_values = []

participants_missing_ucla = []

# =========================================================
# LOOP THROUGH PARTICIPANTS
# =========================================================

participant_folders = sorted(os.listdir(DATASET_PATH))

print("\n=================================================")
print("TOTAL PARTICIPANT FOLDERS FOUND")
print("=================================================")
print(len(participant_folders))

for participant in participant_folders:

    participant_path = os.path.join(DATASET_PATH, participant)

    if not os.path.isdir(participant_path):
        continue

    surveys_path = os.path.join(participant_path, "Surveys")

    if not os.path.exists(surveys_path):
        continue

    # =====================================================
    # FIND EMA FILE
    # =====================================================

    ema_file = None

    for file in os.listdir(surveys_path):
        if "ema_data" in file.lower():
            ema_file = os.path.join(surveys_path, file)
            break

    if ema_file is None:
        participants_missing_ema.append(participant)
        continue

    participants_with_ema.append(participant)

    # =====================================================
    # LOAD EMA
    # =====================================================

    try:
        df = pd.read_csv(ema_file)

    except Exception as e:
        print(f"\nERROR READING {participant}")
        print(e)
        continue

    # =====================================================
    # BASIC INFO
    # =====================================================

    rows_per_participant[participant] = len(df)

    # =====================================================
    # TIMESTAMP CONVERSION
    # =====================================================

    if "timestamp" in df.columns:

        try:
            df["timestamp_converted"] = pd.to_datetime(
                df["timestamp"],
                unit="ms",
                errors="coerce"
            )

        except:
            df["timestamp_converted"] = pd.NaT

    # =====================================================
    # DATE CLEANING
    # =====================================================

    if "date" in df.columns:

        df["date"] = pd.to_datetime(df["date"], errors="coerce")

        duplicate_dates = df["date"].duplicated().sum()

        duplicate_date_summary[participant] = duplicate_dates

        date_range_summary[participant] = {
            "start": df["date"].min(),
            "end": df["date"].max()
        }

    # =====================================================
    # MISSING VALUES
    # =====================================================

    missing_value_summary[participant] = df.isnull().sum().to_dict()

    # =====================================================
    # UNIQUE LONELY VALUES
    # =====================================================

    if "lonely" in df.columns:

        lonely_values = df["lonely"].dropna().unique().tolist()

        all_lonely_values.extend(lonely_values)

    # =====================================================
    # CHECK UCLA END FILE
    # =====================================================

    ucla_found = False

    for file in os.listdir(surveys_path):

        if "ucla loneliness at the end" in file.lower():
            ucla_found = True
            break

    if not ucla_found:
        participants_missing_ucla.append(participant)

# =========================================================
# FINAL REPORT
# =========================================================

print("\n=================================================")
print("PARTICIPANTS WITH EMA")
print("=================================================")
print(len(participants_with_ema))

print("\n=================================================")
print("PARTICIPANTS MISSING EMA")
print("=================================================")
print(len(participants_missing_ema))

print("\n=================================================")
print("ROWS PER PARTICIPANT")
print("=================================================")

for k, v in rows_per_participant.items():
    print(f"{k}: {v}")

# =========================================================
# UNIQUE LONELY VALUES
# =========================================================

print("\n=================================================")
print("UNIQUE LONELY VALUES")
print("=================================================")

unique_lonely = sorted(list(set(all_lonely_values)))

print(unique_lonely)

# =========================================================
# DUPLICATE DATES
# =========================================================

print("\n=================================================")
print("DUPLICATE DATES")
print("=================================================")

for k, v in duplicate_date_summary.items():
    print(f"{k}: {v}")

# =========================================================
# DATE RANGES
# =========================================================

print("\n=================================================")
print("DATE RANGES")
print("=================================================")

for k, v in date_range_summary.items():

    print(
        f"{k}: "
        f"{v['start']} --> {v['end']}"
    )

# =========================================================
# MISSING UCLA
# =========================================================

print("\n=================================================")
print("PARTICIPANTS MISSING UCLA END")
print("=================================================")

print(participants_missing_ucla)

# =========================================================
# SUMMARY STATISTICS
# =========================================================

rows_list = list(rows_per_participant.values())

print("\n=================================================")
print("EMA RESPONSE STATISTICS")
print("=================================================")

print(f"Minimum EMA Rows : {min(rows_list)}")
print(f"Maximum EMA Rows : {max(rows_list)}")
print(f"Average EMA Rows : {sum(rows_list)/len(rows_list):.2f}")

print("\n=================================================")
print("AUDIT COMPLETE")
print("=================================================")