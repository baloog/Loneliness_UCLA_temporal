import pandas as pd
import os

# =========================================================
# PATHS
# =========================================================

DAILY_PATH = r"F:\PythonProject\lonely_update\data\processed\ema\daily_loneliness_all_participants_cleaned.csv"

TARGET_PATH = r"F:\PythonProject\lonely_update\data\processed\ema\ucla_targets.csv"

OUTPUT_PATH = r"F:\PythonProject\lonely_update\data\processed\ema\daily_loneliness_with_targets.csv"

# =========================================================
# LOAD FILES
# =========================================================

daily_df = pd.read_csv(DAILY_PATH)

target_df = pd.read_csv(TARGET_PATH)

# =========================================================
# KEEP ONLY REQUIRED TARGET COLUMNS
# =========================================================

target_df = target_df[
    [
        "participant",
        "ucla_score",
        "loneliness_label"
    ]
]

# =========================================================
# ROUND DAILY LONELINESS
# =========================================================

daily_df["daily_loneliness_score"] = (
    daily_df["daily_lonely_avg"]
    .round()
    .astype(int)
)

# =========================================================
# CREATE DAILY BINARY LABEL
# =========================================================

daily_df["daily_loneliness_label"] = (
    daily_df["daily_loneliness_score"]
    .apply(lambda x: 1 if x > 5 else 0)
)

# =========================================================
# DROP OLD FLOAT COLUMN
# =========================================================

daily_df = daily_df.drop(columns=["daily_lonely_avg"])

# =========================================================
# MERGE WITH TARGETS
# =========================================================

merged_df = pd.merge(
    daily_df,
    target_df,
    on="participant",
    how="inner"
)

# =========================================================
# SORT
# =========================================================

merged_df = merged_df.sort_values(
    by=["participant", "date"]
)

# =========================================================
# SAVE
# =========================================================

merged_df.to_csv(OUTPUT_PATH, index=False)

# =========================================================
# SUMMARY
# =========================================================

print("\n=================================================")
print("MERGE COMPLETE")
print("=================================================")

print(f"\nOutput File:")
print(OUTPUT_PATH)

print("\nShape:")
print(merged_df.shape)

print("\nColumns:")
print(merged_df.columns.tolist())

print("\nPreview:")
print(merged_df.head(20))

print("\n=================================================")
print("DAILY LONELINESS LABEL DISTRIBUTION")
print("=================================================")

print(
    merged_df["daily_loneliness_label"]
    .value_counts()
)

print("\n=================================================")
print("FINAL UCLA LABEL DISTRIBUTION")
print("=================================================")

print(
    merged_df["loneliness_label"]
    .value_counts()
)

print("\n=================================================")
print("DONE")
print("=================================================")