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

OUTPUT_DIR = r"/data/processed/outputs"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "feature_set_experiment_results.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE)

TARGET = "loneliness_label"

# =========================================================
# FEATURE SETS
# =========================================================

feature_sets = {

    "A_mean_only": [
        "mean_daily_loneliness"
    ],

    "B_mean_std": [
        "mean_daily_loneliness",
        "std_daily_loneliness"
    ],

    "C_mean_high_ratio": [
        "mean_daily_loneliness",
        "high_loneliness_day_ratio"
    ],

    "D_mean_std_days": [
        "mean_daily_loneliness",
        "std_daily_loneliness",
        "days_recorded"
    ],

    "E_all_5_features": [
        "days_recorded",
        "mean_daily_loneliness",
        "std_daily_loneliness",
        "max_daily_loneliness",
        "high_loneliness_day_ratio"
    ]
}

# =========================================================
# CV
# =========================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

# =========================================================
# RUN EXPERIMENTS
# =========================================================

for experiment_name, features in feature_sets.items():

    X = df[features]
    y = df[TARGET]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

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

    results.append({
        "experiment": experiment_name,
        "features_used": ", ".join(features),
        "accuracy_mean": np.mean(scores["test_accuracy"]),
        "accuracy_std": np.std(scores["test_accuracy"]),
        "f1_mean": np.mean(scores["test_f1"]),
        "roc_auc_mean": np.mean(scores["test_roc_auc"])
    })

# =========================================================
# SAVE
# =========================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "roc_auc_mean",
    ascending=False
)

results_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# =========================================================
# PRINT
# =========================================================

print("\n=================================================")
print("FEATURE SET EXPERIMENT RESULTS")
print("=================================================")

print(results_df)

print("\nSaved:")
print(OUTPUT_FILE)

print("\n=================================================")
print("DONE")
print("=================================================")