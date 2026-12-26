import os
import numpy as np
import pandas as pd

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"F:\PythonProject\lonely_update\data\processed\ema\daily_loneliness_with_targets.csv"

OUTPUT_DIR = r"F:\PythonProject\lonely_update\data\processed\outputs"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "participant_temporal_behavior_features.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# HELPER FUNCTIONS
# =========================================================

def longest_streak(binary_series):
    max_streak = 0
    current = 0

    for value in binary_series:
        if value == 1:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0

    return max_streak


def count_streaks(binary_series):
    streaks = 0
    in_streak = False

    for value in binary_series:
        if value == 1 and not in_streak:
            streaks += 1
            in_streak = True
        elif value == 0:
            in_streak = False

    return streaks


# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(INPUT_FILE)
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# =========================================================
# FEATURE ENGINEERING
# =========================================================

rows = []

for participant, group in df.groupby("participant"):

    group = group.sort_values("date")

    scores = group["daily_loneliness_score"].values.astype(float)

    if len(scores) < 2:
        continue

    n = len(scores)

    # Safe split into early, middle, late
    early, middle, late = np.array_split(scores, 3)

    early_mean = np.mean(early) if len(early) > 0 else np.nan
    middle_mean = np.mean(middle) if len(middle) > 0 else early_mean
    late_mean = np.mean(late) if len(late) > 0 else middle_mean

    binary_lonely = group["daily_loneliness_label"].astype(int).values

    # Trend slope
    x = np.arange(len(scores))
    slope = np.polyfit(x, scores, 1)[0]

    # Daily change / volatility
    daily_changes = np.diff(scores)

    row = {
        "participant": participant,

        "ucla_score": group["ucla_score"].iloc[0],
        "loneliness_label": group["loneliness_label"].iloc[0],

        "mean_loneliness": np.mean(scores),
        "median_loneliness": np.median(scores),
        "std_loneliness": np.std(scores),
        "min_loneliness": np.min(scores),
        "max_loneliness": np.max(scores),
        "range_loneliness": np.max(scores) - np.min(scores),

        "early_mean": early_mean,
        "middle_mean": middle_mean,
        "late_mean": late_mean,

        "late_minus_early": late_mean - early_mean,
        "trend_slope": slope,

        "high_loneliness_ratio": np.mean(binary_lonely),
        "longest_high_streak": longest_streak(binary_lonely),
        "number_of_high_streaks": count_streaks(binary_lonely),

        "mean_daily_change": np.mean(np.abs(daily_changes)) if len(daily_changes) > 0 else 0,
        "std_daily_change": np.std(daily_changes) if len(daily_changes) > 0 else 0,

        "days_recorded": n
    }

    rows.append(row)

# =========================================================
# FINAL DATASET
# =========================================================

feature_df = pd.DataFrame(rows)

# Safety check
missing_summary = feature_df.isnull().sum()

feature_df.to_csv(OUTPUT_FILE, index=False)

# =========================================================
# SUMMARY
# =========================================================

print("\n=================================================")
print("TEMPORAL BEHAVIOR FEATURE DATASET CREATED")
print("=================================================")

print("\nOutput:")
print(OUTPUT_FILE)

print("\nShape:")
print(feature_df.shape)

print("\nParticipants:")
print(len(feature_df))

print("\nMissing values:")
print(missing_summary[missing_summary > 0])

print("\nColumns:")
print(feature_df.columns.tolist())

print("\nPreview:")
print(feature_df.head())

print("\n=================================================")
print("DONE")
print("=================================================")