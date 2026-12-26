import os
import pandas as pd
import numpy as np

from xgboost import XGBRegressor

from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"F:\PythonProject\lonely_update\data\processed\outputs\participant_temporal_matrix.csv"

OUTPUT_DIR = r"F:\PythonProject\lonely_update\data\processed\outputs"

PREDICTIONS_FILE = os.path.join(
    OUTPUT_DIR,
    "xgboost_temporal_predictions.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "xgboost_temporal_regression_report.txt"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

# =========================================================
# FEATURES
# =========================================================

day_columns = [
    col for col in df.columns
    if col.startswith("day_")
]

X = df[day_columns]

y = df["ucla_score"]

# =========================================================
# MODEL
# =========================================================

model = XGBRegressor(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

# =========================================================
# CROSS VALIDATION
# =========================================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

predictions = cross_val_predict(
    model,
    X,
    y,
    cv=cv
)

# =========================================================
# METRICS
# =========================================================

mae = mean_absolute_error(y, predictions)

rmse = np.sqrt(
    mean_squared_error(y, predictions)
)

r2 = r2_score(
    y,
    predictions
)

# =========================================================
# SAVE PREDICTIONS
# =========================================================

results_df = df[
    [
        "participant",
        "ucla_score"
    ]
].copy()

results_df["predicted_ucla_score"] = predictions

results_df["absolute_error"] = (
    results_df["ucla_score"]
    -
    results_df["predicted_ucla_score"]
).abs()

results_df.to_csv(
    PREDICTIONS_FILE,
    index=False
)

# =========================================================
# REPORT
# =========================================================

with open(REPORT_FILE, "w") as f:

    f.write("XGBOOST TEMPORAL REGRESSION\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Participants: {len(df)}\n")
    f.write(f"Temporal Features: {len(day_columns)}\n\n")

    f.write(f"MAE  : {mae:.4f}\n")
    f.write(f"RMSE : {rmse:.4f}\n")
    f.write(f"R2   : {r2:.4f}\n")

# =========================================================
# PRINT
# =========================================================

print("\n=================================================")
print("XGBOOST TEMPORAL REGRESSION")
print("=================================================")

print(f"\nParticipants : {len(df)}")
print(f"Day Features : {len(day_columns)}")

print(f"\nMAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

print("\nSaved:")
print(PREDICTIONS_FILE)

print(REPORT_FILE)

print("\n=================================================")
print("DONE")
print("=================================================")