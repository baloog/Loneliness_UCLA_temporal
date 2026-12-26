import os
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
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

INPUT_FILE = r"F:\PythonProject\lonely_update\data\processed\outputs\participant_training_dataset.csv"

OUTPUT_DIR = r"F:\PythonProject\lonely_update\data\processed\outputs"

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "random_forest_final_report.txt"
)

PREDICTIONS_FILE = os.path.join(
    OUTPUT_DIR,
    "random_forest_predictions.csv"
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
# MODEL
# =========================================================

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=3,
    random_state=42
)

# =========================================================
# CROSS VALIDATION
# =========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_validate(
    rf,
    X,
    y,
    cv=cv,
    scoring=[
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc"
    ]
)

# =========================================================
# CROSS VALIDATED PREDICTIONS
# =========================================================

y_pred = cross_val_predict(
    rf,
    X,
    y,
    cv=cv,
    method="predict"
)

y_prob = cross_val_predict(
    rf,
    X,
    y,
    cv=cv,
    method="predict_proba"
)[:, 1]

# =========================================================
# FINAL METRICS
# =========================================================

accuracy = accuracy_score(y, y_pred)
precision = precision_score(y, y_pred, zero_division=0)
recall = recall_score(y, y_pred, zero_division=0)
f1 = f1_score(y, y_pred, zero_division=0)
roc_auc = roc_auc_score(y, y_prob)

cm = confusion_matrix(y, y_pred)

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

rf.fit(X, y)

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": rf.feature_importances_
}).sort_values(
    "importance",
    ascending=False
)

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
pred_df["predicted_probability"] = y_prob

pred_df.to_csv(
    PREDICTIONS_FILE,
    index=False
)

# =========================================================
# SAVE REPORT
# =========================================================

with open(REPORT_FILE, "w", encoding="utf-8") as f:

    f.write("RANDOM FOREST FINAL MODEL\n")
    f.write("=" * 60 + "\n\n")

    f.write("FEATURES USED\n")
    for feature in FEATURES:
        f.write(f"- {feature}\n")

    f.write("\n")

    f.write(f"Accuracy : {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall   : {recall:.4f}\n")
    f.write(f"F1 Score : {f1:.4f}\n")
    f.write(f"ROC-AUC  : {roc_auc:.4f}\n\n")

    f.write("Confusion Matrix\n")
    f.write(str(cm))
    f.write("\n\n")

    f.write("Classification Report\n")
    f.write(
        classification_report(
            y,
            y_pred,
            zero_division=0
        )
    )

    f.write("\n\nFeature Importance\n")
    f.write(str(importance_df))

# =========================================================
# PRINT RESULTS
# =========================================================

print("\n=================================================")
print("RANDOM FOREST FINAL MODEL")
print("=================================================")

print("\nFeatures:")
print(FEATURES)

print("\nCross Validation Means:")
print(f"Accuracy : {np.mean(scores['test_accuracy']):.4f}")
print(f"Precision: {np.mean(scores['test_precision']):.4f}")
print(f"Recall   : {np.mean(scores['test_recall']):.4f}")
print(f"F1 Score : {np.mean(scores['test_f1']):.4f}")
print(f"ROC-AUC  : {np.mean(scores['test_roc_auc']):.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nFeature Importance:")
print(importance_df)

print("\nSaved Report:")
print(REPORT_FILE)

print("\nSaved Predictions:")
print(PREDICTIONS_FILE)

print("\n=================================================")
print("DONE")
print("=================================================")