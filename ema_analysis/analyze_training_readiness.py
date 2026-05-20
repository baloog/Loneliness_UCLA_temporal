import os
import pandas as pd
import numpy as np

# =========================================================
# PATHS
# =========================================================

INPUT_PATH = r"F:\PythonProject\lonely_update\data\processed\ema\daily_loneliness_with_targets.csv"

OUTPUT_DIR = r"F:\PythonProject\lonely_update\data\processed\analyse"
os.makedirs(OUTPUT_DIR, exist_ok=True)

REPORT_PATH = os.path.join(OUTPUT_DIR, "training_readiness_report.txt")
PARTICIPANT_FEATURES_PATH = os.path.join(OUTPUT_DIR, "participant_level_loneliness_features.csv")
GROUP_SUMMARY_PATH = os.path.join(OUTPUT_DIR, "group_signal_summary.csv")

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_PATH)
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# =========================================================
# HELPER: SLOPE
# =========================================================

def compute_slope(values):
    values = values.dropna().values

    if len(values) < 2:
        return 0

    x = np.arange(len(values))
    slope = np.polyfit(x, values, 1)[0]
    return slope

# =========================================================
# PARTICIPANT-LEVEL FEATURES
# =========================================================

features = []

for participant, group in df.groupby("participant"):

    group = group.sort_values("date")

    loneliness_values = group["daily_loneliness_score"]

    days_recorded = len(group)

    early_n = max(1, int(days_recorded * 0.30))
    late_n = max(1, int(days_recorded * 0.30))

    early_mean = loneliness_values.head(early_n).mean()
    late_mean = loneliness_values.tail(late_n).mean()

    features.append({
        "participant": participant,
        "days_recorded": days_recorded,

        "mean_daily_loneliness": loneliness_values.mean(),
        "std_daily_loneliness": loneliness_values.std(),
        "min_daily_loneliness": loneliness_values.min(),
        "max_daily_loneliness": loneliness_values.max(),
        "median_daily_loneliness": loneliness_values.median(),

        "loneliness_trend_slope": compute_slope(loneliness_values),
        "early_loneliness_mean": early_mean,
        "late_loneliness_mean": late_mean,
        "late_minus_early_loneliness": late_mean - early_mean,

        "high_loneliness_day_count": group["daily_loneliness_label"].sum(),
        "high_loneliness_day_ratio": group["daily_loneliness_label"].mean(),

        "ucla_score": group["ucla_score"].iloc[0],
        "loneliness_label": group["loneliness_label"].iloc[0]
    })

features_df = pd.DataFrame(features)

features_df["std_daily_loneliness"] = features_df["std_daily_loneliness"].fillna(0)

# =========================================================
# CHECK 1: TARGET BALANCE
# =========================================================

target_balance = features_df["loneliness_label"].value_counts().sort_index()

# =========================================================
# CHECK 2: SIGNAL SEPARATION
# =========================================================

group_summary = (
    features_df
    .groupby("loneliness_label")
    .agg(
        participant_count=("participant", "count"),
        mean_daily_loneliness=("mean_daily_loneliness", "mean"),
        std_daily_loneliness=("std_daily_loneliness", "mean"),
        mean_trend_slope=("loneliness_trend_slope", "mean"),
        mean_late_minus_early=("late_minus_early_loneliness", "mean"),
        mean_high_day_ratio=("high_loneliness_day_ratio", "mean"),
        mean_ucla_score=("ucla_score", "mean")
    )
    .reset_index()
)

# =========================================================
# CHECK 3: WITHIN-PERSON CONSISTENCY
# =========================================================

within_person_summary = features_df["std_daily_loneliness"].describe()

# =========================================================
# CHECK 4: BETWEEN-PERSON VARIABILITY
# =========================================================

between_person_summary = features_df["mean_daily_loneliness"].describe()

# =========================================================
# CHECK 5: TEMPORAL RELATIONSHIP
# =========================================================

correlations = features_df[
    [
        "mean_daily_loneliness",
        "std_daily_loneliness",
        "loneliness_trend_slope",
        "late_minus_early_loneliness",
        "high_loneliness_day_ratio",
        "ucla_score"
    ]
].corr(numeric_only=True)["ucla_score"]

# =========================================================
# CHECK 6: FEATURE REDUNDANCY
# =========================================================

feature_corr = features_df[
    [
        "mean_daily_loneliness",
        "std_daily_loneliness",
        "min_daily_loneliness",
        "max_daily_loneliness",
        "median_daily_loneliness",
        "loneliness_trend_slope",
        "late_minus_early_loneliness",
        "high_loneliness_day_ratio"
    ]
].corr(numeric_only=True)

# =========================================================
# SAVE CSV FILES
# =========================================================

features_df.to_csv(PARTICIPANT_FEATURES_PATH, index=False)
group_summary.to_csv(GROUP_SUMMARY_PATH, index=False)
feature_corr.to_csv(os.path.join(OUTPUT_DIR, "feature_correlation_matrix.csv"))

# =========================================================
# WRITE TEXT REPORT
# =========================================================

with open(REPORT_PATH, "w", encoding="utf-8") as f:

    f.write("EMA LONELINESS TRAINING READINESS REPORT\n")
    f.write("=" * 60 + "\n\n")

    f.write("INPUT FILE\n")
    f.write(f"{INPUT_PATH}\n\n")

    f.write("OUTPUT FILES\n")
    f.write(f"Participant features: {PARTICIPANT_FEATURES_PATH}\n")
    f.write(f"Group summary: {GROUP_SUMMARY_PATH}\n\n")

    f.write("DATASET SHAPE\n")
    f.write(f"Daily rows: {df.shape[0]}\n")
    f.write(f"Daily columns: {df.shape[1]}\n")
    f.write(f"Participants in daily data: {df['participant'].nunique()}\n")
    f.write(f"Participants in feature data: {features_df.shape[0]}\n\n")

    f.write("CHECK 1: TARGET BALANCE\n")
    f.write(str(target_balance))
    f.write("\n\n")

    f.write("CHECK 2: SIGNAL SEPARATION BY FINAL UCLA LABEL\n")
    f.write(str(group_summary))
    f.write("\n\n")

    f.write("CHECK 3: WITHIN-PERSON CONSISTENCY\n")
    f.write(str(within_person_summary))
    f.write("\n\n")

    f.write("CHECK 4: BETWEEN-PERSON VARIABILITY\n")
    f.write(str(between_person_summary))
    f.write("\n\n")

    f.write("CHECK 5: TEMPORAL RELATIONSHIP WITH UCLA SCORE\n")
    f.write(str(correlations))
    f.write("\n\n")

    f.write("CHECK 6: FEATURE REDUNDANCY MATRIX\n")
    f.write(str(feature_corr))
    f.write("\n\n")

    f.write("TRAINING RECOMMENDATION\n")
    f.write("- Do NOT train using daily rows directly because labels are participant-level.\n")
    f.write("- Use participant_level_loneliness_features.csv for first model training.\n")
    f.write("- Use participant-level train/test split only.\n")
    f.write("- Start with Logistic Regression, Random Forest, and XGBoost.\n")
    f.write("- Avoid LSTM until baseline models are validated.\n")

# =========================================================
# PRINT SUMMARY
# =========================================================

print("\nDONE")
print("Report saved to:")
print(REPORT_PATH)

print("\nParticipant-level feature file saved to:")
print(PARTICIPANT_FEATURES_PATH)

print("\nGroup summary saved to:")
print(GROUP_SUMMARY_PATH)

print("\nTarget balance:")
print(target_balance)

print("\nGroup summary:")
print(group_summary)

print("\nCorrelations with UCLA score:")
print(correlations)