import os
import pandas as pd

# =========================================================
# PATHS
# =========================================================

RAW_DATASET_PATH = r"F:\PythonProject\prjoect4lonely\data\raw\Loneliness_Dataset_Nov10"

OUTPUT_DIR = r"F:\PythonProject\lonely_update\data\processed\ema"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "daily_loneliness_all_participants.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# STORAGE
# =========================================================

all_daily_loneliness = []

# =========================================================
# LOOP THROUGH PARTICIPANTS
# =========================================================

participant_folders = sorted(os.listdir(RAW_DATASET_PATH))

for participant in participant_folders:

    participant_path = os.path.join(RAW_DATASET_PATH, participant)

    if not os.path.isdir(participant_path):
        continue

    surveys_path = os.path.join(participant_path, "Surveys")

    if not os.path.exists(surveys_path):
        print(f"Skipping {participant}: No Surveys folder")
        continue

    # Find EMA file
    ema_file = None

    for file in os.listdir(surveys_path):
        if "ema_data" in file.lower() and file.endswith(".csv"):
            ema_file = os.path.join(surveys_path, file)
            break

    if ema_file is None:
        print(f"Skipping {participant}: No EMA file")
        continue

    # Read EMA file
    df = pd.read_csv(ema_file)

    # Required columns check
    required_columns = ["participant", "date", "lonely"]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        print(f"Skipping {participant}: Missing columns {missing_columns}")
        continue

    # Clean date and lonely
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["lonely"] = pd.to_numeric(df["lonely"], errors="coerce")

    # Remove invalid rows
    df = df.dropna(subset=["date", "lonely"])

    # Group multiple EMA responses per day
    daily_df = (
        df.groupby(["participant", "date"])
        .agg(
            daily_lonely_avg=("lonely", "mean"),
            lonely_count=("lonely", "count"),
            lonely_min=("lonely", "min"),
            lonely_max=("lonely", "max"),
            lonely_std=("lonely", "std")
        )
        .reset_index()
    )

    all_daily_loneliness.append(daily_df)

# =========================================================
# COMBINE ALL PARTICIPANTS
# =========================================================

final_df = pd.concat(all_daily_loneliness, ignore_index=True)

# Sort cleanly
final_df = final_df.sort_values(["participant", "date"])

# Save
final_df.to_csv(OUTPUT_FILE, index=False)

# =========================================================
# PRINT SUMMARY
# =========================================================

print("\n=================================================")
print("DAILY LONELINESS DATASET CREATED")
print("=================================================")

print(f"Output file saved at:")
print(OUTPUT_FILE)

print("\nShape:")
print(final_df.shape)

print("\nParticipants:")
print(final_df["participant"].nunique())

print("\nDate rows per participant:")
print(final_df.groupby("participant")["date"].count())

print("\nPreview:")
print(final_df.head(20))

print("\n=================================================")
print("DONE")
print("=================================================")