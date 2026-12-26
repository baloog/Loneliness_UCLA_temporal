import os
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"/data/processed/outputs/participant_training_dataset.csv"

# =========================================================
# LOAD
# =========================================================

df = pd.read_csv(INPUT_FILE)

# =========================================================
# FEATURES
# =========================================================

X = df[
    [
        "mean_daily_loneliness",
        "high_loneliness_day_ratio",
        "max_daily_loneliness"
    ]
]

y = df["loneliness_label"]

# =========================================================
# MODEL
# =========================================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# =========================================================
# CV
# =========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scores = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=[
        "accuracy",
        "f1",
        "roc_auc"
    ]
)

# =========================================================
# RESULTS
# =========================================================

print("\n=================================================")
print("FINAL FEATURE EXPERIMENT")
print("=================================================")

print(f"Accuracy : {np.mean(scores['test_accuracy']):.4f}")
print(f"F1 Score : {np.mean(scores['test_f1']):.4f}")
print(f"ROC AUC  : {np.mean(scores['test_roc_auc']):.4f}")

print("\nFeatures:")
print([
    "mean_daily_loneliness",
    "high_loneliness_day_ratio",
    "max_daily_loneliness"
])

print("\n=================================================")
print("DONE")
print("=================================================")