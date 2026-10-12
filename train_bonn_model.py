
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parent
FEATURE_FILE = ROOT / "data" / "processed" / "bonn" / "bonn_features.csv"
MODEL_DIR = ROOT / "models" / "bonn"
RESULT_DIR = ROOT / "results" / "bonn"

# Binary experiment: Group A vs Group E
LABELS = {"A": 0, "E": 1}


def main():
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(f"Feature file not found: {FEATURE_FILE}")

    df = pd.read_csv(FEATURE_FILE)
    df = df[df["group"].isin(LABELS)].copy()
    df["label"] = df["group"].map(LABELS)

    excluded = {"filename", "group", "label"}
    feature_cols = [c for c in df.columns if c not in excluded]

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = df["label"].astype(int)

    if X.empty or y.nunique() != 2:
        raise ValueError("Expected recordings from both groups A and E.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Features contain missing or infinite values. "
            "Fix feature extraction before training."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    candidates = {
        "SVM": (
            Pipeline([
                ("scale", StandardScaler()),
                ("model", SVC(class_weight="balanced")),
            ]),
            {
                "model__kernel": ["rbf", "linear"],
                "model__C": [0.1, 1, 10, 100],
                "model__gamma": ["scale", "auto"],
            },
        ),
        "RandomForest": (
            Pipeline([
                ("model", RandomForestClassifier(
                    random_state=42,
                    class_weight="balanced",
                )),
            ]),
            {
                "model__n_estimators": [100, 300],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 5],
            },
        ),
        "ExtraTrees": (
            Pipeline([
                ("model", ExtraTreesClassifier(
                    random_state=42,
                    class_weight="balanced",
                )),
            ]),
            {
                "model__n_estimators": [100, 300],
                "model__max_depth": [None, 10, 20],
                "model__min_samples_split": [2, 5],
            },
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    comparison = []
    searches = {}

    print("Task: Bonn Group A vs Group E")
    print("Training recordings:", len(X_train))
    print("Held-out test recordings:", len(X_test))
    print("\nStarting cross-validated hyperparameter search...\n")

    for name, (pipeline, params) in candidates.items():
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=params,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )

        search.fit(X_train, y_train)
        searches[name] = search

        comparison.append({
            "model": name,
            "best_cv_f1": search.best_score_,
            "best_params": json.dumps(search.best_params_),
        })

        print(f"{name}: best CV F1 = {search.best_score_:.4f}")
        print("Best parameters:", search.best_params_, "\n")

    # Choose by cross-validation F1, not test-set performance.
    best_name = max(searches, key=lambda name: searches[name].best_score_)
    best_search = searches[best_name]
    best_model = best_search.best_estimator_

    predictions = best_model.predict(X_test)

    metrics = {
        "task": "A_vs_E",
        "best_model": best_name,
        "best_cv_f1": float(best_search.best_score_),
        "test_accuracy": float(accuracy_score(y_test, predictions)),
        "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
        "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
        "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
        "best_params": best_search.best_params_,
        "features": feature_cols,
        "random_state": 42,
        "test_size": 0.20,
    }

    print("\n========== BEST MODEL ==========")
    print("Model:", best_name)
    print("Parameters:", best_search.best_params_)
    print(f"CV F1: {metrics['best_cv_f1']:.4f}")
    print(f"Test accuracy: {metrics['test_accuracy'] * 100:.2f}%")
    print(f"Test precision: {metrics['test_precision']:.4f}")
    print(f"Test recall: {metrics['test_recall']:.4f}")
    print(f"Test F1: {metrics['test_f1']:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Group A", "Group E"],
        zero_division=0,
    ))

    print("Confusion matrix (true rows, predicted columns):")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    # Save the fitted pipeline and metadata.
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "feature_columns": feature_cols,
            "label_mapping": LABELS,
        },
        MODEL_DIR / "best_bonn_model.joblib",
    )

    pd.DataFrame(comparison).sort_values(
        "best_cv_f1", ascending=False
    ).to_csv(RESULT_DIR / "model_comparison.csv", index=False)

    with (RESULT_DIR / "best_model_metrics.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(metrics, f, indent=4)

    pd.DataFrame({
        "true_label": y_test.to_numpy(),
        "predicted_label": predictions,
    }).to_csv(RESULT_DIR / "test_predictions.csv", index=False)

    print("\nSaved best model:", MODEL_DIR / "best_bonn_model.joblib")
    print("Saved comparison:", RESULT_DIR / "model_comparison.csv")
    print("Saved metrics:", RESULT_DIR / "best_model_metrics.json")


if __name__ == "__main__":
    main()
