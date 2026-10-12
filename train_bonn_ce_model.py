
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------
# 1. Paths and dataset
# --------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "bonn" / "bonn_features.csv"

RESULT_DIR = ROOT / "results" / "bonn_ce"
MODEL_DIR = ROOT / "models" / "bonn"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)
df = df[df["group"].isin(["C", "E"])].copy()
df.reset_index(drop=True, inplace=True)

if set(df["group"].unique()) != {"C", "E"}:
    raise ValueError("Both groups C and E must be present.")

feature_cols = [
    c for c in df.columns if c not in ["filename", "group"]
]

X = df[feature_cols].replace([np.inf, -np.inf], np.nan)
y = df["group"].map({"C": 0, "E": 1})

if y.isna().any():
    raise ValueError("Unexpected group labels.")

print("=" * 60)
print("BONN EEG CLASSIFICATION: SET C vs SET E")
print("=" * 60)
print("Recordings:", len(df))
print("Features:", len(feature_cols))
print("Class counts:")
print(df["group"].value_counts().sort_index())

# --------------------------------------------------
# 2. Models and hyperparameter grids
# --------------------------------------------------
def make_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])

model_configs = {
    "SVM": (
        make_pipeline(SVC()),
        {
            "model__C": [0.1, 1, 10],
            "model__kernel": ["rbf", "linear"],
            "model__class_weight": [None, "balanced"],
        },
    ),
    "RandomForest": (
        make_pipeline(
            RandomForestClassifier(random_state=42, n_jobs=1)
        ),
        {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
        },
    ),
    "ExtraTrees": (
        make_pipeline(
            ExtraTreesClassifier(random_state=42, n_jobs=1)
        ),
        {
            "model__n_estimators": [100, 300],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
        },
    ),
}

# --------------------------------------------------
# 3. Nested cross-validation
# Outer folds evaluate generalization to held-out
# recordings; inner folds tune hyperparameters.
# --------------------------------------------------
outer_cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)
inner_cv = StratifiedKFold(
    n_splits=3, shuffle=True, random_state=123
)

oof_predictions = np.full(len(df), -1, dtype=int)
fold_results = []
selected_models = []

for fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(X, y), start=1
):
    print(f"\nOuter fold {fold}/5")

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    best_name = None
    best_search = None
    best_score = -1.0

    for name, (pipeline, param_grid) in model_configs.items():
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="f1",
            cv=inner_cv,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)

        print(
            f"  {name} inner CV F1: "
            f"{search.best_score_:.4f}"
        )

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_name = name
            best_search = search

    pred = best_search.predict(X_test)
    oof_predictions[test_idx] = pred
    selected_models.append(best_name)

    fold_results.append({
        "fold": fold,
        "selected_model": best_name,
        "inner_cv_f1": best_score,
        "outer_accuracy": accuracy_score(y_test, pred),
        "outer_precision": precision_score(
            y_test, pred, zero_division=0
        ),
        "outer_recall": recall_score(
            y_test, pred, zero_division=0
        ),
        "outer_f1": f1_score(
            y_test, pred, zero_division=0
        ),
    })

    print("  Selected model:", best_name)
    print(
        "  Outer-fold accuracy:",
        f"{accuracy_score(y_test, pred):.4f}"
    )

if (oof_predictions < 0).any():
    raise RuntimeError("Some recordings lack out-of-fold predictions.")

# --------------------------------------------------
# 4. Overall out-of-fold evaluation
# --------------------------------------------------
y_true = y.to_numpy()
cm = confusion_matrix(y_true, oof_predictions, labels=[0, 1])

summary = {
    "task": "Bonn Set C vs Set E",
    "evaluation": "5-fold nested stratified cross-validation",
    "recordings": int(len(df)),
    "features": int(len(feature_cols)),
    "oof_accuracy": float(
        accuracy_score(y_true, oof_predictions)
    ),
    "oof_precision": float(
        precision_score(y_true, oof_predictions, zero_division=0)
    ),
    "oof_recall": float(
        recall_score(y_true, oof_predictions, zero_division=0)
    ),
    "oof_f1": float(
        f1_score(y_true, oof_predictions, zero_division=0)
    ),
    "confusion_matrix": cm.tolist(),
    "selected_model_per_fold": selected_models,
}

fold_df = pd.DataFrame(fold_results)
fold_df.to_csv(RESULT_DIR / "nested_cv_folds.csv", index=False)

pred_df = pd.DataFrame({
    "filename": df["filename"],
    "actual_group": df["group"],
    "predicted_group": np.where(
        oof_predictions == 0, "C", "E"
    ),
})
pred_df.to_csv(RESULT_DIR / "oof_predictions.csv", index=False)

with open(RESULT_DIR / "nested_cv_metrics.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\n" + "=" * 60)
print("NESTED CROSS-VALIDATION RESULTS")
print("=" * 60)
print(f"OOF Accuracy : {summary['oof_accuracy']:.4f}")
print(f"OOF Precision: {summary['oof_precision']:.4f}")
print(f"OOF Recall   : {summary['oof_recall']:.4f}")
print(f"OOF F1-score : {summary['oof_f1']:.4f}")
print("\nClassification report:")
print(classification_report(
    y_true,
    oof_predictions,
    labels=[0, 1],
    target_names=["C (interictal)", "E (ictal)"],
    zero_division=0,
))
print("Pooled confusion matrix (true rows, predicted columns):")
print(cm)
print("Selected model by outer fold:", selected_models)

# --------------------------------------------------
# 5. Fit final deployment model on all C/E data
# This model is for future predictions, NOT for
# calculating the cross-validation performance.
# --------------------------------------------------
print("\nTuning final model using all available C/E data...")

final_cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=202
)

final_candidates = {}

for name, (pipeline, param_grid) in model_configs.items():
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="f1",
        cv=final_cv,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )
    search.fit(X, y)
    final_candidates[name] = search

    print(
        f"{name} full-data CV F1: "
        f"{search.best_score_:.4f}"
    )

final_name = max(
    final_candidates,
    key=lambda name: final_candidates[name].best_score_
)
final_search = final_candidates[final_name]
final_model = final_search.best_estimator_

joblib.dump(
    final_model,
    MODEL_DIR / "best_bonn_ce_model.joblib"
)

final_info = {
    "task": "Bonn C vs E",
    "final_model": final_name,
    "final_parameters": final_search.best_params_,
    "note": (
        "Model fitted on all C/E recordings for future predictions. "
        "Use nested cross-validation metrics for performance reporting."
    ),
}

with open(RESULT_DIR / "final_model_info.json", "w") as f:
    json.dump(final_info, f, indent=4)

print("\nFinal model:", final_name)
print("Saved model:", MODEL_DIR / "best_bonn_ce_model.joblib")
print("Saved evaluation results:", RESULT_DIR)
print("\nTraining and validation completed.")
