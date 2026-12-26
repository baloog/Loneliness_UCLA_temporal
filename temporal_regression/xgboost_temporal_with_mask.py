import os
import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"F:\PythonProject\lonely_update\data\processed\outputs\participant_temporal_matrix.csv"

OUTPUT_DIR = r"F:\PythonProject\lonely_update\data\processed\outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PREDICTIONS_FILE = os.path.join(
    OUTPUT_DIR,
    "xgboost_temporal_with_mask_predictions.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "xgboost_temporal_with_mask_report.txt"
)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

day_columns = [col for col in df.columns if col.startswith("day_")]

# =========================================================
# CREATE MASK FEATURES
# =========================================================

mask_df = df[day_columns].notna().astype(int)
mask_df.columns = [col + "_observed" for col in day_columns]

# =========================================================
# IMPUTE MISSING DAYS USING PARTICIPANT MEAN
# =========================================================

value_df = df[day_columns].copy()

participant_means = value_df.mean(axis=1)

for i in range(len(value_df)):
    value_df.iloc[i] = value_df.iloc[i].fillna(participant_means.iloc[i])

# fallback if a participant has all NaN, unlikely
value_df = value_df.fillna(value_df.stack().mean())

# =========================================================
# COMBINE VALUE + MASK
# =========================================================

X = pd.concat([value_df, mask_df], axis=1)
y = df["ucla_score"]

# =========================================================
# MODEL
# =========================================================

model = XGBRegressor(
    n_estimators=100,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=5.0,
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
rmse = np.sqrt(mean_squared_error(y, predictions))
r2 = r2_score(y, predictions)

# =========================================================
# SAVE PREDICTIONS
# =========================================================

results_df = df[["participant", "ucla_score"]].copy()
results_df["predicted_ucla_score"] = predictions
results_df["absolute_error"] = (
    results_df["ucla_score"] - results_df["predicted_ucla_score"]
).abs()

results_df.to_csv(PREDICTIONS_FILE, index=False)

# =========================================================
# SAVE REPORT
# =========================================================

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write("XGBOOST TEMPORAL REGRESSION WITH MASK FEATURES\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Participants: {len(df)}\n")
    f.write(f"Original day features: {len(day_columns)}\n")
    f.write(f"Total model features: {X.shape[1]}\n\n")
    f.write(f"MAE  : {mae:.4f}\n")
    f.write(f"RMSE : {rmse:.4f}\n")
    f.write(f"R2   : {r2:.4f}\n\n")
    f.write("Missing day values were filled using participant-level mean loneliness.\n")
    f.write("Observed-mask columns were added so the model knows which values were real.\n")

# =========================================================
# PRINT
# =========================================================

print("\n=================================================")
print("XGBOOST TEMPORAL REGRESSION WITH MASK FEATURES")
print("=================================================")

print(f"\nParticipants       : {len(df)}")
print(f"Original Days      : {len(day_columns)}")
print(f"Total Features     : {X.shape[1]}")

print(f"\nMAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

print("\nSaved:")
print(PREDICTIONS_FILE)
print(REPORT_FILE)

print("\n=================================================")
print("DONE")
print("=================================================")