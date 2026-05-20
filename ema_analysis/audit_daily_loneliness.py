import pandas as pd

# =========================================================
# PATH
# =========================================================

DATA_PATH = r"F:\PythonProject\lonely_update\data\processed\ema\daily_loneliness_all_participants.csv"

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(DATA_PATH)

# =========================================================
# DATE CONVERSION
# =========================================================

df["date"] = pd.to_datetime(df["date"])

# =========================================================
# BASIC INFO
# =========================================================

print("\n=================================================")
print("DATASET SHAPE")
print("=================================================")

print(df.shape)

print("\n=================================================")
print("TOTAL PARTICIPANTS")
print("=================================================")

print(df["participant"].nunique())

# =========================================================
# PARTICIPANT DAY COUNTS
# =========================================================

participant_day_counts = (
    df.groupby("participant")["date"]
    .count()
    .sort_values()
)

print("\n=================================================")
print("DAYS PER PARTICIPANT")
print("=================================================")

print(participant_day_counts)

# =========================================================
# LOW DATA PARTICIPANTS
# =========================================================

print("\n=================================================")
print("PARTICIPANTS WITH < 7 DAYS")
print("=================================================")

print(participant_day_counts[participant_day_counts < 7])

print("\n=================================================")
print("PARTICIPANTS WITH < 14 DAYS")
print("=================================================")

print(participant_day_counts[participant_day_counts < 14])

print("\n=================================================")
print("PARTICIPANTS WITH < 20 DAYS")
print("=================================================")

print(participant_day_counts[participant_day_counts < 20])

# =========================================================
# MISSING VALUES
# =========================================================

print("\n=================================================")
print("MISSING VALUES")
print("=================================================")

print(df.isnull().sum())

# =========================================================
# DAILY LONELINESS RANGE
# =========================================================

print("\n=================================================")
print("DAILY LONELINESS STATISTICS")
print("=================================================")

print(df["daily_lonely_avg"].describe())

# =========================================================
# MIN/MAX VALUES
# =========================================================

print("\n=================================================")
print("MIN/MAX DAILY LONELINESS")
print("=================================================")

print("Minimum :", df["daily_lonely_avg"].min())
print("Maximum :", df["daily_lonely_avg"].max())

# =========================================================
# DATE GAPS
# =========================================================

print("\n=================================================")
print("DATE GAP ANALYSIS")
print("=================================================")

for participant in df["participant"].unique():

    participant_df = (
        df[df["participant"] == participant]
        .sort_values("date")
    )

    participant_df["date_diff"] = (
        participant_df["date"]
        .diff()
        .dt.days
    )

    max_gap = participant_df["date_diff"].max()

    print(f"{participant}: Largest gap = {max_gap} days")

# =========================================================
# STANDARD DEVIATION NaN CHECK
# =========================================================

print("\n=================================================")
print("LONELY_STD NaN COUNT")
print("=================================================")

nan_std_count = df["lonely_std"].isnull().sum()

print(nan_std_count)

# =========================================================
# OPTIONAL FIX
# =========================================================

df["lonely_std"] = df["lonely_std"].fillna(0)

# =========================================================
# SAVE CLEANED VERSION
# =========================================================

OUTPUT_PATH = r"F:\PythonProject\lonely_update\data\processed\ema\daily_loneliness_all_participants_cleaned.csv"

df.to_csv(OUTPUT_PATH, index=False)

print("\n=================================================")
print("CLEANED FILE SAVED")
print("=================================================")

print(OUTPUT_PATH)

print("\n=================================================")
print("AUDIT COMPLETE")
print("=================================================")