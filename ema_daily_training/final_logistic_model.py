import os
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"/data/processed/outputs/participant_training_dataset.csv"

OUTPUT_DIR = r"/data/processed/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PREDICTIONS_FILE = os.path.join(OUTPUT_DIR, "final_logistic_predictions.csv")
REPORT_FILE = os.path.join(OUTPUT_DIR, "final_logistic_report.txt")

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

FEATURES = [
    "mean_daily_loneliness",
    "high_loneliness_day_ratio"
]

TARGET = "loneliness_label"

X = df[FEATURES]
y = df[TARGET]

# =========================================================
# MODEL
# =========================================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# =========================================================
# CROSS-VALIDATED PREDICTIONS
# =========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

y_pred = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict"
)

y_prob = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict_proba"
)[:, 1]

# =========================================================
# METRICS
# =========================================================

accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred, zero_division=0)
recall = recall_score(y, y_pred, zero_division=0)
f1 = f1_score(y, y_pred, zero_division=0)
roc_auc = roc_auc_score(y, y_prob)

cm = confusion_matrix(y, y_pred)
class_report = classification_report(y, y_pred, zero_division=0)

# =========================================================
# FIT FINAL MODEL ON ALL DATA FOR COEFFICIENTS
# =========================================================

model.fit(X, y)

coef = model.named_steps["model"].coef_[0]
intercept = model.named_steps["model"].intercept_[0]

coef_df = pd.DataFrame({
    "feature": FEATURES,
    "coefficient": coef,
    "absolute_importance": np.abs(coef)
}).sort_values("absolute_importance", ascending=False)

# =========================================================
# SAVE PREDICTIONS
# =========================================================

pred_df = df[
    [
        "participant",
        "ucla_score",
        "loneliness_label"
    ]
].copy()

pred_df["predicted_label"] = y_pred
pred_df["predicted_probability_high_loneliness"] = y_prob

pred_df.to_csv(PREDICTIONS_FILE, index=False)

# =========================================================
# SAVE REPORT
# =========================================================

with open(REPORT_FILE, "w", encoding="utf-8") as f:

    f.write("FINAL LOGISTIC REGRESSION MODEL REPORT\n")
    f.write("=" * 60 + "\n\n")

    f.write("FEATURES USED\n")
    for feature in FEATURES:
        f.write(f"- {feature}\n")

    f.write("\nTARGET\n")
    f.write(f"- {TARGET}\n\n")

    f.write("CROSS-VALIDATED PERFORMANCE\n")
    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall   : {recall:.4f}\n")
    f.write(f"F1 Score : {f1:.4f}\n")
    f.write(f"ROC-AUC  : {roc_auc:.4f}\n\n")

    f.write("CONFUSION MATRIX\n")
    f.write(str(cm))
    f.write("\n\n")

    f.write("CLASSIFICATION REPORT\n")
    f.write(class_report)
    f.write("\n\n")

    f.write("FINAL MODEL COEFFICIENTS\n")
    f.write(str(coef_df))
    f.write("\n\n")

    f.write("MODEL INTERPRETATION\n")
    f.write(
        "Positive coefficients mean that higher feature values increase the probability "
        "of being classified as high final loneliness.\n"
    )

# =========================================================
# PRINT SUMMARY
# =========================================================

print("\n=================================================")
print("FINAL LOGISTIC MODEL COMPLETE")
print("=================================================")

print("\nFeatures used:")
print(FEATURES)

print("\nPerformance:")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nFeature Coefficients:")
print(coef_df)

print("\nSaved predictions:")
print(PREDICTIONS_FILE)

print("\nSaved report:")
print(REPORT_FILE)

print("\n=================================================")
print("DONE")
print("=================================================")