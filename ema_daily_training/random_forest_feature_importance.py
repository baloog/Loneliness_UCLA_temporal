import os
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"/data/processed/outputs/participant_training_dataset.csv"

OUTPUT_DIR = r"/data/processed/outputs"

IMPORTANCE_FILE = os.path.join(
    OUTPUT_DIR,
    "random_forest_feature_importance.csv"
)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

# =========================================================
# FEATURES
# =========================================================

FEATURES = [
    "days_recorded",
    "mean_daily_loneliness",
    "std_daily_loneliness",
    "max_daily_loneliness",
    "high_loneliness_day_ratio"
]

TARGET = "loneliness_label"

X = df[FEATURES]
y = df[TARGET]

# =========================================================
# RANDOM FOREST
# =========================================================

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=3,
    random_state=42
)

rf.fit(X, y)

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": rf.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

# =========================================================
# SAVE
# =========================================================

importance_df.to_csv(
    IMPORTANCE_FILE,
    index=False
)

# =========================================================
# PRINT RESULTS
# =========================================================

print("\n=================================================")
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=================================================")

print(importance_df)

print("\nSaved:")
print(IMPORTANCE_FILE)

print("\n=================================================")
print("DONE")
print("=================================================")