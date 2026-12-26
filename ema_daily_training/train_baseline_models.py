import os
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# =========================================================
# PATHS
# =========================================================

INPUT_FILE = r"/data/processed/outputs/participant_training_dataset.csv"

OUTPUT_DIR = r"/data/processed/outputs"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "baseline_model_results.csv")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

# =========================================================
# FEATURES AND TARGET
# =========================================================

feature_columns = [
    "days_recorded",
    "mean_daily_loneliness",
    "std_daily_loneliness",
    "max_daily_loneliness",
    "high_loneliness_day_ratio"
]

target_column = "loneliness_label"

X = df[feature_columns]
y = df[target_column]

# =========================================================
# MODELS
# =========================================================

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=3,
        random_state=42
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", probability=True, random_state=42))
    ])
}

# =========================================================
# CROSS VALIDATION
# =========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc"
}

results = []

for model_name, model in models.items():

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=False
    )

    results.append({
        "model": model_name,
        "accuracy_mean": np.mean(scores["test_accuracy"]),
        "accuracy_std": np.std(scores["test_accuracy"]),
        "precision_mean": np.mean(scores["test_precision"]),
        "recall_mean": np.mean(scores["test_recall"]),
        "f1_mean": np.mean(scores["test_f1"]),
        "roc_auc_mean": np.mean(scores["test_roc_auc"])
    })

results_df = pd.DataFrame(results)

# Save
results_df.to_csv(OUTPUT_FILE, index=False)

# =========================================================
# PRINT RESULTS
# =========================================================

print("\n=================================================")
print("BASELINE MODEL TRAINING COMPLETE")
print("=================================================")

print("\nFeatures used:")
print(feature_columns)

print("\nTarget:")
print(target_column)

print("\nResults:")
print(results_df)

print("\nOutput saved:")
print(OUTPUT_FILE)

print("\n=================================================")
print("DONE")
print("=================================================")