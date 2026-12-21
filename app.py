
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from extract_bonn_features import (
    extract_features,
    FEATURE_NAMES,
    FS
)

from extract_modma_features import (
    get_features,
    WINDOW_SAMPLES,
    STEP_SAMPLES
)


# =====================================================
# PATHS
# =====================================================

ROOT = Path(__file__).resolve().parent

BONN_FEATURE_FILE = (
    ROOT / "data" / "processed" / "bonn" / "bonn_features.csv"
)

FOUR_CLASS_MODEL_FILE = (
    ROOT / "models" / "four_class" / "best_four_class_model.joblib"
)

FOUR_CLASS_SCALER_FILE = (
    ROOT / "models" / "four_class" / "feature_scaler.joblib"
)

MODMA_MODEL_FILE = (
    ROOT / "models" / "modma_depression"
    / "optimized_8feature_model.joblib"
)

MODMA_FEATURE_FILE = (
    ROOT / "models" / "modma_depression"
    / "optimized_8feature_list.joblib"
)


# =====================================================
# FOUR-CLASS FEATURE CONFIGURATION
# =====================================================

FOUR_CLASS_FEATURES = [
    "mean",
    "std",
    "variance",
    "rms",
    "peak_to_peak",
    "skewness",
    "kurtosis",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power"
]

CLASS_LABELS = {
    0: "Epileptic",
    1: "Depressed",
    2: "Healthy",
    3: "Experimental Comorbidity"
}

MODMA_FEATURE_MAPPING = {
    "mean": "mean_mean",
    "std": "std_mean",
    "variance": "variance_mean",
    "rms": "rms_mean",
    "peak_to_peak": "peak_to_peak_mean",
    "skewness": "skewness_mean",
    "kurtosis": "kurtosis_mean",
    "hjorth_activity": "hjorth_activity_mean",
    "hjorth_mobility": "hjorth_mobility_mean",
    "hjorth_complexity": "hjorth_complexity_mean",
    "delta_power": "delta_power_mean",
    "theta_power": "theta_power_mean",
    "alpha_power": "alpha_power_mean",
    "beta_power": "beta_power_mean",
    "gamma_power": "gamma_power_mean"
}


# =====================================================
# STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="EEG Detection System",
    page_icon="🧠",
    layout="wide"
)


# =====================================================
# LOAD FOUR-CLASS MODEL
# =====================================================

@st.cache_resource
def load_four_class_model():

    if not FOUR_CLASS_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Four-class model not found: {FOUR_CLASS_MODEL_FILE}"
        )

    if not FOUR_CLASS_SCALER_FILE.exists():
        raise FileNotFoundError(
            f"Four-class scaler not found: {FOUR_CLASS_SCALER_FILE}"
        )

    model = joblib.load(FOUR_CLASS_MODEL_FILE)
    scaler = joblib.load(FOUR_CLASS_SCALER_FILE)

    if len(FOUR_CLASS_FEATURES) != 15:
        raise ValueError("Expected 15 features.")

    if getattr(scaler, "n_features_in_", 15) != 15:
        raise ValueError("Four-class scaler does not match 15 features.")

    return model, scaler


# =====================================================
# LOAD MODMA MODEL
# =====================================================

@st.cache_resource
def load_modma_model():

    if not MODMA_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"MODMA model not found: {MODMA_MODEL_FILE}"
        )

    if not MODMA_FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"MODMA feature list not found: {MODMA_FEATURE_FILE}"
        )

    model = joblib.load(MODMA_MODEL_FILE)
    feature_columns = joblib.load(MODMA_FEATURE_FILE)

    if len(feature_columns) != 8:
        raise ValueError("Expected 8 MODMA features.")

    return model, feature_columns


# =====================================================
# TRAIN BONN BINARY MODEL
# =====================================================

@st.cache_resource
def train_bonn_model():

    if not BONN_FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Bonn feature file not found: {BONN_FEATURE_FILE}"
        )

    df = pd.read_csv(BONN_FEATURE_FILE)

    required = ["group"] + list(FEATURE_NAMES)

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing Bonn columns: {missing}")

    df = df[df["group"].isin(["C", "E"])].copy()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURE_NAMES)

    X = df[FEATURE_NAMES]

    y = df["group"].map({
        "C": 0,
        "E": 1
    })

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    report = classification_report(
        y_test,
        predictions,
        target_names=["Interictal", "Ictal"],
        output_dict=True,
        zero_division=0
    )

    final_model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    )

    final_model.fit(X, y)

    return final_model, accuracy, matrix, report, len(df)


# =====================================================
# EXTRACT FOUR-CLASS FEATURES
# =====================================================

def extract_four_class_features(signal, source):

    if source == "Bonn":

        if signal.ndim != 1:
            raise ValueError(
                "Bonn EEG must be a one-dimensional signal."
            )

        features = extract_features(signal, FS)

        row = {
            name: features[name]
            for name in FOUR_CLASS_FEATURES
        }

        return pd.DataFrame([row], columns=FOUR_CLASS_FEATURES)

    elif source == "MODMA":

        if signal.ndim != 2:
            raise ValueError(
                "MODMA EEG must have shape (channels, samples)."
            )

        if signal.shape[1] < WINDOW_SAMPLES:
            raise ValueError(
                "MODMA EEG recording is too short."
            )

        rows = []

        for start in range(
            0,
            signal.shape[1] - WINDOW_SAMPLES + 1,
            STEP_SAMPLES
        ):

            window = signal[
                :,
                start:start + WINDOW_SAMPLES
            ]

            extracted = get_features(window)

            row = {}

            for feature in FOUR_CLASS_FEATURES:

                source_name = MODMA_FEATURE_MAPPING[feature]

                row[feature] = extracted[source_name]

            rows.append(row)

        if not rows:
            raise ValueError("No valid MODMA windows extracted.")

        return pd.DataFrame(
            rows,
            columns=FOUR_CLASS_FEATURES
        )

    raise ValueError("Unknown EEG dataset source.")


# =====================================================
# APPLICATION HEADER
# =====================================================

st.title("🧠 EEG-Based Detection System")

st.write(
    "EEG research application for epilepsy and depression "
    "classification using Bonn and MODMA datasets."
)

st.warning(
    "Research use only. This system is not a medical diagnostic tool."
)


# =====================================================
# SIDEBAR
# =====================================================

choice = st.sidebar.radio(
    "Select Detection System",
    [
        "Four-Class EEG Classification",
        "Bonn - Epilepsy Detection",
        "MODMA - Depression Detection"
    ]
)


# =====================================================
# FOUR-CLASS CLASSIFICATION
# =====================================================

if choice == "Four-Class EEG Classification":

    st.header("Four-Class EEG Classification")

    st.write(
        "Classifies EEG features into four experimental categories."
    )

    st.info(
        "Select the dataset format corresponding to your uploaded EEG file."
    )

    source = st.selectbox(
        "Select EEG Dataset",
        ["Bonn", "MODMA"]
    )

    try:

        model, scaler = load_four_class_model()

        st.success("Four-class model and scaler loaded successfully.")

        col1, col2 = st.columns(2)

        col1.metric("Model", "Extra Trees")
        col2.metric("Features", "15")

        uploaded_file = st.file_uploader(
            "Upload EEG recording (.npy)",
            type=["npy"],
            key="four_class_upload"
        )

        if uploaded_file is not None:

            signal = np.load(
                uploaded_file,
                allow_pickle=False
            )

            if not np.isfinite(signal).all():

                st.error("EEG file contains invalid values.")

            else:

                feature_df = extract_four_class_features(
                    signal,
                    source
                )

                feature_df = feature_df.replace(
                    [np.inf, -np.inf],
                    np.nan
                ).dropna()

                if feature_df.empty:

                    st.error("No valid EEG features extracted.")

                else:

                    # Apply the scaler used during model training
                    scaled_features = scaler.transform(feature_df)

                    # Predict each window
                    predictions = model.predict(scaled_features)

                    probabilities = model.predict_proba(
                        scaled_features
                    )

                    # Average probabilities for recording-level result
                    average_probabilities = np.mean(
                        probabilities,
                        axis=0
                    )

                    model_classes = list(model.classes_)

                    predicted_class = model_classes[
                        int(np.argmax(average_probabilities))
                    ]

                    if isinstance(predicted_class, (int, np.integer)):
                        predicted_label = CLASS_LABELS.get(
                            int(predicted_class),
                            str(predicted_class)
                        )
                    else:
                        predicted_label = str(predicted_class)

                    confidence = float(
                        np.max(average_probabilities)
                    )

                    st.divider()

                    st.subheader("Four-Class Prediction Result")

                    if predicted_label == "Healthy":
                        st.success(
                            f"Predicted Class: {predicted_label}"
                        )

                    elif predicted_label == "Experimental Comorbidity":
                        st.warning(
                            f"Predicted Class: {predicted_label}"
                        )

                    else:
                        st.error(
                            f"Predicted Class: {predicted_label}"
                        )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Model Score",
                        f"{confidence * 100:.2f}%"
                    )

                    col2.metric(
                        "EEG Windows Analysed",
                        len(feature_df)
                    )

                    st.subheader("Class Scores")

                    score_rows = []

                    for index, class_id in enumerate(model_classes):

                        if isinstance(class_id, (int, np.integer)):
                            label = CLASS_LABELS.get(
                                int(class_id),
                                str(class_id)
                            )
                        else:
                            label = str(class_id)

                        score_rows.append({
                            "Class": label,
                            "Score": float(
                                average_probabilities[index]
                            )
                        })

                    score_df = pd.DataFrame(score_rows)

                    st.bar_chart(
                        score_df.set_index("Class")
                    )

                    st.dataframe(
                        score_df,
                        use_container_width=True
                    )

                    st.subheader("Extracted EEG Features")

                    st.dataframe(
                        feature_df,
                        use_container_width=True
                    )

                    with st.expander("Individual window predictions"):

                        window_labels = []

                        for prediction in predictions:

                            if isinstance(prediction, (int, np.integer)):
                                window_labels.append(
                                    CLASS_LABELS.get(
                                        int(prediction),
                                        str(prediction)
                                    )
                                )
                            else:
                                window_labels.append(str(prediction))

                        window_df = pd.DataFrame({
                            "Window": np.arange(
                                1,
                                len(predictions) + 1
                            ),
                            "Predicted Class": window_labels
                        })

                        st.dataframe(
                            window_df,
                            use_container_width=True
                        )

                    st.caption(
                        "The comorbidity class is experimental and "
                        "was generated using synthetic feature interpolation. "
                        "It is not validated clinical comorbidity detection."
                    )

    except Exception as e:

        st.error(f"Four-class detection error: {str(e)}")


# =====================================================
# BONN EPILEPSY DETECTION
# =====================================================

elif choice == "Bonn - Epilepsy Detection":

    st.header("Bonn EEG - Epilepsy Detection")

    try:

        model, accuracy, matrix, report, total = train_bonn_model()

        st.success("Bonn model loaded successfully.")

        st.metric("Holdout Accuracy", f"{accuracy * 100:.2f}%")

        uploaded_file = st.file_uploader(
            "Upload Bonn EEG (.npy)",
            type=["npy"],
            key="bonn_upload"
        )

        if uploaded_file is not None:

            signal = np.load(uploaded_file, allow_pickle=False)

            if signal.ndim != 1 or not np.isfinite(signal).all():

                st.error("Invalid Bonn EEG signal.")

            else:

                features = extract_features(signal, FS)

                input_df = pd.DataFrame(
                    [features],
                    columns=FEATURE_NAMES
                )

                prediction = int(model.predict(input_df)[0])

                probabilities = model.predict_proba(input_df)[0]

                classes = list(model.classes_)

                if prediction == 1:
                    st.error("Predicted Class: Ictal (Seizure)")
                else:
                    st.success("Predicted Class: Interictal")

                st.metric(
                    "Model Confidence",
                    f"{probabilities[classes.index(prediction)] * 100:.2f}%"
                )

                with st.expander("Extracted Features"):
                    st.dataframe(input_df)

        with st.expander("Model Evaluation"):

            st.write("Confusion Matrix")

            st.dataframe(
                pd.DataFrame(
                    matrix,
                    index=["Actual Interictal", "Actual Ictal"],
                    columns=["Predicted Interictal", "Predicted Ictal"]
                )
            )

            st.dataframe(
                pd.DataFrame(report).transpose()
            )

    except Exception as e:

        st.error(f"Bonn detection error: {str(e)}")


# =====================================================
# MODMA DEPRESSION DETECTION
# =====================================================

elif choice == "MODMA - Depression Detection":

    st.header("MODMA EEG - Depression Detection")

    try:

        model, feature_columns = load_modma_model()

        st.success("Optimized MODMA model loaded successfully.")

        st.metric("Selected Features", len(feature_columns))

        uploaded_file = st.file_uploader(
            "Upload MODMA EEG (.npy)",
            type=["npy"],
            key="modma_upload"
        )

        if uploaded_file is not None:

            signal = np.load(uploaded_file, allow_pickle=False)

            if signal.ndim != 2 or not np.isfinite(signal).all():

                st.error(
                    "MODMA EEG must be a valid 2D channels-by-samples array."
                )

            elif signal.shape[1] < WINDOW_SAMPLES:

                st.error("Recording is too short.")

            else:

                rows = []

                for start in range(
                    0,
                    signal.shape[1] - WINDOW_SAMPLES + 1,
                    STEP_SAMPLES
                ):

                    window = signal[
                        :,
                        start:start + WINDOW_SAMPLES
                    ]

                    extracted = get_features(window)

                    row = {
                        feature: extracted[
                            MODMA_FEATURE_MAPPING[feature]
                        ]
                        for feature in feature_columns
                    }

                    rows.append(row)

                input_df = pd.DataFrame(
                    rows,
                    columns=feature_columns
                )

                predictions = model.predict(input_df)

                probabilities = model.predict_proba(input_df)

                classes = list(model.classes_)

                average_probabilities = np.mean(
                    probabilities,
                    axis=0
                )

                final_index = int(
                    np.argmax(average_probabilities)
                )

                final_prediction = classes[final_index]

                if final_prediction == "Depressed":
                    st.error("Predicted Class: Depressed")
                else:
                    st.success("Predicted Class: Healthy")

                st.metric(
                    "Model Score",
                    f"{average_probabilities[final_index] * 100:.2f}%"
                )

                st.metric(
                    "EEG Windows",
                    len(input_df)
                )

                with st.expander("Extracted Features"):
                    st.dataframe(input_df)

    except Exception as e:

        st.error(f"MODMA detection error: {str(e)}")


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "EEG-Based Detection System | Academic Major Project"
)
