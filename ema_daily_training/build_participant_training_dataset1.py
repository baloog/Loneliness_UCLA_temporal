import os
import pandas as pd

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"/data/processed/ema/daily_loneliness_with_targets.csv"

OUTPUT_DIR = r"/data/processed/outputs"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "participant_training_dataset.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"], errors="coerce")

# =========================================================
# BUILD PARTICIPANT-LEVEL FEATURES
# =========================================================

training_rows = []

for participant, group in df.groupby("participant"):

    group = group.sort_values("date")

    daily_scores = group["daily_loneliness_score"]

    row = {
        "participant": participant,

        # 5 selected EMA features
        "days_recorded": len(group),
        "mean_daily_loneliness": daily_scores.mean(),
        "std_daily_loneliness": daily_scores.std(),
        "max_daily_loneliness": daily_scores.max(),
        "high_loneliness_day_ratio": group["daily_loneliness_label"].mean(),

        # target information
        "ucla_score": group["ucla_score"].iloc[0],
        "loneliness_label": group["loneliness_label"].iloc[0],
    }

    training_rows.append(row)

training_df = pd.DataFrame(training_rows)

# Standard deviation can become NaN if only one day exists
training_df["std_daily_loneliness"] = training_df["std_daily_loneliness"].fillna(0)

# Sort
training_df = training_df.sort_values("participant")

# Save
training_df.to_csv(OUTPUT_FILE, index=False)

# =========================================================
# SUMMARY
# =========================================================

print("\n=================================================")
print("PARTICIPANT TRAINING DATASET CREATED")
print("=================================================")

print("Output file:")
print(OUTPUT_FILE)

print("\nShape:")
print(training_df.shape)

print("\nColumns:")
print(training_df.columns.tolist())

print("\nTarget distribution:")
print(training_df["loneliness_label"].value_counts())

print("\nPreview:")
print(training_df.head())

print("\n=================================================")
print("DONE")
print("=================================================")