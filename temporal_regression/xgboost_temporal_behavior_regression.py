import os
import pandas as pd
import numpy as np

from xgboost import XGBRegressor

from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"F:\PythonProject\lonely_update\data\processed\outputs\participant_temporal_behavior_features.csv"

OUTPUT_DIR = r"F:\PythonProject\lonely_update\data\processed\outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PREDICTIONS_FILE = os.path.join(
    OUTPUT_DIR,
    "xgboost_temporal_behavior_predictions.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "xgboost_temporal_behavior_regression_report.txt"
)

IMPORTANCE_FILE = os.path.join(
    OUTPUT_DIR,
    "xgboost_temporal_behavior_feature_importance.csv"
)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

# =========================================================
# FEATURES AND TARGET
# =========================================================

DROP_COLUMNS = [
    "participant",
    "ucla_score",
    "loneliness_label"
]

FEATURES = [
    col for col in df.columns
    if col not in DROP_COLUMNS
]

X = df[FEATURES]
y = df["ucla_score"]

# =========================================================
# MODEL
# =========================================================

model = XGBRegressor(
    n_estimators=150,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=8.0,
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
# FIT FINAL MODEL FOR FEATURE IMPORTANCE
# =========================================================

model.fit(X, y)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

# =========================================================
# SAVE OUTPUTS
# =========================================================

pred_df = df[["participant", "ucla_score", "loneliness_label"]].copy()
pred_df["predicted_ucla_score"] = predictions
pred_df["absolute_error"] = (
    pred_df["ucla_score"] - pred_df["predicted_ucla_score"]
).abs()

pred_df.to_csv(PREDICTIONS_FILE, index=False)
importance_df.to_csv(IMPORTANCE_FILE, index=False)

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    f.write("XGBOOST TEMPORAL BEHAVIOR REGRESSION REPORT\n")
    f.write("=" * 60 + "\n\n")

    f.write(f"Participants: {len(df)}\n")
    f.write(f"Features: {len(FEATURES)}\n\n")

    f.write("FEATURES USED\n")
    for feature in FEATURES:
        f.write(f"- {feature}\n")

    f.write("\nPERFORMANCE\n")
    f.write(f"MAE  : {mae:.4f}\n")
    f.write(f"RMSE : {rmse:.4f}\n")
    f.write(f"R2   : {r2:.4f}\n\n")

    f.write("FEATURE IMPORTANCE\n")
    f.write(str(importance_df))

# =========================================================
# PRINT
# =========================================================

print("\n=================================================")
print("XGBOOST TEMPORAL BEHAVIOR REGRESSION")
print("=================================================")

print(f"\nParticipants : {len(df)}")
print(f"Features     : {len(FEATURES)}")

print(f"\nMAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R2   : {r2:.4f}")

print("\nTop Feature Importance:")
print(importance_df.head(10))

print("\nSaved:")
print(PREDICTIONS_FILE)
print(REPORT_FILE)
print(IMPORTANCE_FILE)

print("\n=================================================")
print("DONE")
print("=================================================")