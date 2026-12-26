import os
import pandas as pd

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"F:\PythonProject\lonely_update\data\processed\ema\daily_loneliness_with_targets.csv"

OUTPUT_DIR = r"F:\PythonProject\lonely_update\data\processed\outputs"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "participant_temporal_matrix.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

# =========================================================
# BUILD TEMPORAL MATRIX
# =========================================================

rows = []

for participant, group in df.groupby("participant"):

    group = group.sort_values("date").reset_index(drop=True)

    row = {
        "participant": participant,
        "ucla_score": group["ucla_score"].iloc[0],
        "loneliness_label": group["loneliness_label"].iloc[0]
    }

    # create temporal sequence
    for idx, score in enumerate(group["daily_loneliness_score"]):

        day_number = idx + 1

        row[f"day_{day_number}"] = score

    rows.append(row)

# =========================================================
# FINAL DATAFRAME
# =========================================================

temporal_df = pd.DataFrame(rows)

# =========================================================
# SAVE
# =========================================================

temporal_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# =========================================================
# SUMMARY
# =========================================================

day_columns = [
    col for col in temporal_df.columns
    if col.startswith("day_")
]

print("\n=================================================")
print("TEMPORAL MATRIX CREATED")
print("=================================================")

print("\nOutput:")
print(OUTPUT_FILE)

print("\nShape:")
print(temporal_df.shape)

print("\nParticipants:")
print(len(temporal_df))

print("\nMaximum Days:")
print(len(day_columns))

print("\nMissing Values:")
print(temporal_df[day_columns].isna().sum().sum())

print("\nPreview:")
print(temporal_df.head())

print("\n=================================================")
print("DONE")
print("=================================================")