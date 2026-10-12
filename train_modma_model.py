
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import StratifiedGroupKFold, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# =========================================================
# PATHS AND SETTINGS
# =========================================================

ROOT = Path(__file__).resolve().parent
FEATURE_FILE = ROOT / "data" / "processed" / "modma" / "modma_features.csv"
RESULT_DIR = ROOT / "results" / "modma"
MODEL_DIR = ROOT / "models" / "modma"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 3


# =========================================================
# LOAD AND VALIDATE DATA
# =========================================================

def load_data():
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURE_FILE}"
        )

    df = pd.read_csv(FEATURE_FILE)

    required = {
        "participant_id",
        "diagnosis",
        "filename",
        "window_id",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    df["participant_id"] = (
        df["participant_id"].astype(str).str.strip()
    )
    df["diagnosis"] = (
        df["diagnosis"].astype(str).str.strip().str.upper()
    )

    df = df[df["diagnosis"].isin(["HC", "MDD"])].copy()

    if df.empty:
        raise ValueError("No HC or MDD records found.")

    # Every participant must have exactly one diagnosis.
    labels_per_participant = (
        df.groupby("participant_id")["diagnosis"].nunique()
    )

    if (labels_per_participant != 1).any():
        raise ValueError(
            "A participant has conflicting diagnosis labels."
        )

    # Metadata and segmentation positions are not model features.
    excluded_columns = {
        "participant_id",
        "diagnosis",
        "filename",
        "window_id",
        "start_sample",
        "end_sample",
    }

    feature_columns = [
        col
        for col in df.columns
        if col not in excluded_columns
        and pd.api.types.is_numeric_dtype(df[col])
    ]

    if not feature_columns:
        raise ValueError("No numeric EEG feature columns found.")

    X = df[feature_columns].copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    # Remove columns containing no usable values.
    feature_columns = [
        col for col in X.columns if X[col].notna().any()
    ]
    X = X[feature_columns]

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain.")

    # Remove rows where every feature is missing.
    valid_rows = X.notna().any(axis=1)
    removed_rows = int((~valid_rows).sum())

    df = df.loc[valid_rows].reset_index(drop=True)
    X = X.loc[valid_rows].reset_index(drop=True)

    y = df["diagnosis"].map({"HC": 0, "MDD": 1}).astype(int)
    groups = df["participant_id"].reset_index(drop=True)

    participants = df[
        ["participant_id", "diagnosis"]
    ].drop_duplicates()

    participant_counts = participants["diagnosis"].value_counts()

    if set(participant_counts.index) != {"HC", "MDD"}:
        raise ValueError(
            "Both HC and MDD participants are required."
        )

    if participant_counts.min() < OUTER_SPLITS:
        raise ValueError(
            "Insufficient participants for the selected CV folds."
        )

    print("=" * 60)
    print("MODMA DATASET")
    print("=" * 60)
    print("Feature file:", FEATURE_FILE)
    print("Windows:", len(df))
    print("Unique participants:", groups.nunique())
    print("EEG features:", len(feature_columns))
    print("Rows removed (all features missing):", removed_rows)
    print("\nParticipants by diagnosis:")
    print(participant_counts.to_string())
    print("\nLabel mapping: HC = 0, MDD = 1")
    print("Participant-level evaluation will be used.")

    return df, X, y, groups, feature_columns


# =========================================================
# MODEL CANDIDATES
# =========================================================

def get_models():
    return {
        "SVM": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", SVC(class_weight="balanced")),
            ]),
            {
                "model__C": [0.1, 1, 10],
                "model__gamma": ["scale", 0.01],
            },
        ),

        "RandomForest": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1,
                )),
            ]),
            {
                "model__n_estimators": [150],
                "model__max_depth": [None, 20],
                "model__min_samples_leaf": [1, 3],
                "model__max_features": ["sqrt"],
            },
        ),

        "ExtraTrees": (
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("model", ExtraTreesClassifier(
                    random_state=RANDOM_STATE,
                    class_weight="balanced",
                    n_jobs=-1,
                )),
            ]),
            {
                "model__n_estimators": [150],
                "model__max_depth": [None, 20],
                "model__min_samples_leaf": [1, 3],
                "model__max_features": ["sqrt"],
            },
        ),
    }


# =========================================================
# PARTICIPANT-BALANCED TRAINING WEIGHTS
# =========================================================

def participant_sample_weights(participant_ids):
    """
    Give each participant approximately equal total weight,
    regardless of how many windows that participant has.
    """
    ids = pd.Series(
        np.asarray(participant_ids).astype(str)
    )

    counts = ids.value_counts()

    weights = ids.map(
        lambda participant: 1.0 / counts[participant]
    ).to_numpy(dtype=float, copy=True)

    weights *= len(weights) / weights.sum()

    return weights


def fit_weighted(estimator, X, y, groups):
    weights = participant_sample_weights(groups)

    estimator.fit(
        X,
        y,
        model__sample_weight=weights,
    )

    return estimator


# =========================================================
# CONVERT WINDOW PREDICTIONS TO PARTICIPANT PREDICTIONS
# =========================================================

def aggregate_predictions(participant_ids, y_true, y_pred):
    frame = pd.DataFrame({
        "participant_id": np.asarray(
            participant_ids
        ).astype(str),
        "true_label": np.asarray(y_true, dtype=int),
        "predicted_window": np.asarray(y_pred, dtype=int),
    })

    # Verify diagnosis consistency.
    label_counts = (
        frame.groupby("participant_id")["true_label"].nunique()
    )

    if (label_counts > 1).any():
        raise ValueError(
            "Conflicting labels found for a participant."
        )

    result = (
        frame.groupby("participant_id")
        .agg(
            true_label=("true_label", "first"),
            predicted_mdd_fraction=("predicted_window", "mean"),
            number_of_windows=("predicted_window", "size"),
        )
        .reset_index()
    )

    # Prespecified decision rule:
    # at least 50% of a participant's windows predict MDD.
    result["predicted_label"] = (
        result["predicted_mdd_fraction"] >= 0.5
    ).astype(int)

    return result


def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).tolist(),
    }


# =========================================================
# INNER GROUPED MODEL SELECTION
# =========================================================

def select_model(X, y, groups, candidates, seed):
    """
    Tune each candidate only within the current training set.
    Validation participants never appear in the corresponding
    inner training fold.
    """
    inner_cv = StratifiedGroupKFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=seed,
    )

    splits = list(inner_cv.split(X, y, groups))
    results = []

    for model_name, (pipeline, grid) in candidates.items():
        configurations = list(ParameterGrid(grid))

        for params in configurations:
            fold_scores = []

            for train_idx, valid_idx in splits:
                X_train = X.iloc[train_idx]
                X_valid = X.iloc[valid_idx]

                y_train = y.iloc[train_idx]
                y_valid = y.iloc[valid_idx]

                g_train = groups.iloc[train_idx]
                g_valid = groups.iloc[valid_idx]

                # Explicit participant leakage check.
                if set(g_train) & set(g_valid):
                    raise RuntimeError(
                        "Participant leakage detected in inner CV."
                    )

                estimator = clone(pipeline).set_params(**params)

                fit_weighted(
                    estimator,
                    X_train,
                    y_train,
                    g_train,
                )

                window_predictions = estimator.predict(X_valid)

                participant_predictions = aggregate_predictions(
                    g_valid,
                    y_valid,
                    window_predictions,
                )

                score = f1_score(
                    participant_predictions["true_label"],
                    participant_predictions["predicted_label"],
                    zero_division=0,
                )

                fold_scores.append(score)

            results.append({
                "model": model_name,
                "params": params,
                "mean_f1": float(np.mean(fold_scores)),
                "std_f1": float(np.std(fold_scores)),
            })

        print(
            f"Finished {model_name}: "
            f"{len(configurations)} configurations tested"
        )

    results.sort(
        key=lambda item: item["mean_f1"],
        reverse=True,
    )

    best = results[0]

    best_pipeline = clone(
        candidates[best["model"]][0]
    ).set_params(**best["params"])

    return (
        best["model"],
        best_pipeline,
        best["params"],
        best["mean_f1"],
        results,
    )


# =========================================================
# MAIN TRAINING AND NESTED CROSS-VALIDATION
# =========================================================

def main():
    df, X, y, groups, feature_columns = load_data()
    candidates = get_models()

    outer_cv = StratifiedGroupKFold(
        n_splits=OUTER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    window_records = []
    fold_records = []
    search_records = []

    # Each participant is held out from training in one outer fold.
    for fold, (train_idx, test_idx) in enumerate(
        outer_cv.split(X, y, groups),
        start=1,
    ):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        g_train = groups.iloc[train_idx]
        g_test = groups.iloc[test_idx]

        if set(g_train) & set(g_test):
            raise RuntimeError(
                f"Participant leakage detected in outer fold {fold}."
            )

        print(f"\nOuter fold {fold}/{OUTER_SPLITS}")
        print("Training participants:", g_train.nunique())
        print("Testing participants:", g_test.nunique())
        print("Tuning models using inner participant-level F1...")

        (
            best_name,
            best_pipeline,
            best_params,
            best_inner_f1,
            search_results,
        ) = select_model(
            X_train,
            y_train,
            g_train,
            candidates,
            RANDOM_STATE + fold,
        )

        for result in search_results:
            search_records.append({
                "outer_fold": fold,
                "model": result["model"],
                "parameters": json.dumps(
                    result["params"], default=str
                ),
                "inner_mean_f1": result["mean_f1"],
                "inner_std_f1": result["std_f1"],
            })

        # Refit the chosen pipeline on this outer training fold.
        fit_weighted(
            best_pipeline,
            X_train,
            y_train,
            g_train,
        )

        window_predictions = best_pipeline.predict(X_test)

        participant_predictions = aggregate_predictions(
            g_test,
            y_test,
            window_predictions,
        )

        metrics = calculate_metrics(
            participant_predictions["true_label"],
            participant_predictions["predicted_label"],
        )

        print("Selected model:", best_name)
        print("Inner participant F1:", round(best_inner_f1, 4))
        print(
            "Outer participant accuracy:",
            round(metrics["accuracy"], 4),
        )
        print(
            "Outer participant F1:",
            round(metrics["f1"], 4),
        )

        for idx, actual, predicted in zip(
            test_idx,
            y_test.to_numpy(),
            window_predictions,
        ):
            window_records.append({
                "participant_id": groups.iloc[idx],
                "filename": df.iloc[idx]["filename"],
                "window_id": int(df.iloc[idx]["window_id"]),
                "true_label": int(actual),
                "predicted_label": int(predicted),
                "outer_fold": fold,
                "selected_model": best_name,
            })

        fold_records.append({
            "fold": fold,
            "selected_model": best_name,
            "inner_participant_f1": best_inner_f1,
            "participant_accuracy": metrics["accuracy"],
            "participant_precision": metrics["precision"],
            "participant_recall": metrics["recall"],
            "participant_f1": metrics["f1"],
            "confusion_matrix": json.dumps(
                metrics["confusion_matrix"]
            ),
            "train_participants": int(g_train.nunique()),
            "test_participants": int(g_test.nunique()),
            "best_parameters": json.dumps(
                best_params, default=str
            ),
        })

    # =====================================================
    # POOLED OUT-OF-FOLD RESULTS
    # =====================================================

    windows = pd.DataFrame(window_records)

    if windows.empty:
        raise RuntimeError("No out-of-fold predictions were generated.")

    # Every window prediction here comes from a model that did not
    # train on that window's participant.
    participants = aggregate_predictions(
        windows["participant_id"],
        windows["true_label"],
        windows["predicted_label"],
    )

    participant_metrics = calculate_metrics(
        participants["true_label"],
        participants["predicted_label"],
    )

    window_metrics = calculate_metrics(
        windows["true_label"],
        windows["predicted_label"],
    )

    metrics_output = {
        "evaluation": (
            "Nested stratified participant-grouped cross-validation"
        ),
        "positive_class": "MDD",
        "negative_class": "HC",
        "outer_folds": OUTER_SPLITS,
        "inner_folds": INNER_SPLITS,
        "participants": int(
            participants["participant_id"].nunique()
        ),
        "windows": int(len(windows)),
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "participant_level_metrics": participant_metrics,
        "window_level_metrics": window_metrics,
        "participant_decision_rule": (
            "MDD if at least 50% of participant windows predict MDD"
        ),
        "limitation": (
            "Participant-grouped internal evaluation only. "
            "Results do not constitute independent external or "
            "clinical validation."
        ),
    }

    windows.to_csv(
        RESULT_DIR / "oof_predictions.csv",
        index=False,
    )

    participants.to_csv(
        RESULT_DIR / "participant_predictions.csv",
        index=False,
    )

    pd.DataFrame(fold_records).to_csv(
        RESULT_DIR / "nested_cv_folds.csv",
        index=False,
    )

    pd.DataFrame(search_records).to_csv(
        RESULT_DIR / "inner_search_results.csv",
        index=False,
    )

    with (RESULT_DIR / "nested_cv_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics_output, file, indent=2)

    print("\n" + "=" * 60)
    print("PARTICIPANT-LEVEL OUT-OF-FOLD RESULTS")
    print("=" * 60)

    print(classification_report(
        participants["true_label"],
        participants["predicted_label"],
        labels=[0, 1],
        target_names=["HC", "MDD"],
        zero_division=0,
    ))

    print("Participant confusion matrix:")
    print(participant_metrics["confusion_matrix"])

    print("\nWINDOW-LEVEL RESULTS (SECONDARY)")
    print("=" * 60)

    print(classification_report(
        windows["true_label"],
        windows["predicted_label"],
        labels=[0, 1],
        target_names=["HC", "MDD"],
        zero_division=0,
    ))

    # =====================================================
    # FINAL MODEL FOR FUTURE PREDICTIONS
    # =====================================================
    # This final model is fitted on all available participants.
    # Its inner selection score is NOT the unbiased performance
    # estimate. Use pooled outer-fold participant metrics above.

    print("\nSelecting final model using all participants...")

    (
        final_name,
        final_pipeline,
        final_params,
        final_score,
        _,
    ) = select_model(
        X,
        y,
        groups,
        candidates,
        RANDOM_STATE + 100,
    )

    fit_weighted(final_pipeline, X, y, groups)

    model_path = MODEL_DIR / "best_modma_model.joblib"
    joblib.dump(final_pipeline, model_path)

    final_info = {
        "model_name": final_name,
        "best_parameters": final_params,
        "inner_participant_f1_for_selection": final_score,
        "feature_columns": feature_columns,
        "classes": {"HC": 0, "MDD": 1},
        "model_path": str(model_path),
        "note": (
            "Fitted on all available participants for future predictions. "
            "Use nested outer-fold participant-level metrics as the "
            "primary performance estimate."
        ),
    }

    with (MODEL_DIR / "final_model_info.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(final_info, file, indent=2, default=str)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED")
    print("=" * 60)
    print("Final selected model:", final_name)
    print(
        "Participant-level accuracy:",
        round(participant_metrics["accuracy"], 4),
    )
    print(
        "Participant-level F1:",
        round(participant_metrics["f1"], 4),
    )
    print("Model saved to:", model_path)
    print(
        "Metrics saved to:",
        RESULT_DIR / "nested_cv_metrics.json",
    )
    print(
        "Participant predictions saved to:",
        RESULT_DIR / "participant_predictions.csv",
    )


if __name__ == "__main__":
    main()
