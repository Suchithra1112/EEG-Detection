
from pathlib import Path
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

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
# PREPROCESSING SETTINGS
# Must match preprocess_modma.py
# =====================================================

MODMA_LOW_CUT_HZ = 0.5
MODMA_HIGH_CUT_HZ = 40.0
MODMA_FILTER_ORDER = 4
MODMA_MIN_CHANNELS = 100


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
# BONN TXT FILE LOADER
# =====================================================

def load_bonn_txt(uploaded_file):

    try:
        signal = np.loadtxt(
            BytesIO(uploaded_file.getvalue()),
            dtype=np.float64
        )

    except Exception as error:
        raise ValueError(
            f"Could not read Bonn TXT file: {error}"
        )

    signal = np.asarray(signal, dtype=np.float64).reshape(-1)

    if signal.size != 4097:
        raise ValueError(
            f"Invalid Bonn recording. Expected 4097 samples, "
            f"but received {signal.size}."
        )

    if not np.isfinite(signal).all():
        raise ValueError(
            "Bonn EEG contains NaN or infinite values."
        )

    return signal


# =====================================================
# MODMA MAT FILE LOADER AND PREPROCESSING
# =====================================================

def load_modma_mat(uploaded_file):

    try:
        mat_data = loadmat(
            BytesIO(uploaded_file.getvalue())
        )

    except Exception as error:
        raise ValueError(
            f"Could not read MODMA MAT file: {error}"
        )

    # -----------------------------------------------
    # Read sampling rate
    # -----------------------------------------------

    if "samplingRate" not in mat_data:
        raise ValueError(
            "MODMA MAT file does not contain samplingRate."
        )

    fs_values = np.asarray(
        mat_data["samplingRate"],
        dtype=np.float64
    ).ravel()

    if fs_values.size != 1:
        raise ValueError(
            "Invalid samplingRate value in MAT file."
        )

    fs = float(fs_values[0])

    if not np.isfinite(fs) or fs <= 2 * MODMA_HIGH_CUT_HZ:
        raise ValueError(
            f"Invalid sampling rate: {fs} Hz."
        )

    # -----------------------------------------------
    # Find EEG signal variable
    # Same identification logic as preprocess_modma.py
    # -----------------------------------------------

    candidates = []

    for name, value in mat_data.items():

        if name.startswith("__"):
            continue

        if name.lower().startswith("impedances"):
            continue

        array = np.asarray(value)

        if (
            array.ndim == 2
            and array.shape[0] >= MODMA_MIN_CHANNELS
            and np.issubdtype(array.dtype, np.number)
        ):
            candidates.append((name, array))

    if len(candidates) != 1:
        candidate_names = [
            name for name, _ in candidates
        ]

        raise ValueError(
            "Could not uniquely identify the EEG signal. "
            f"Found candidates: {candidate_names}"
        )

    variable_name, signal = candidates[0]

    signal = np.asarray(
        signal,
        dtype=np.float64
    )

    # -----------------------------------------------
    # Validate signal
    # -----------------------------------------------

    if signal.ndim != 2:
        raise ValueError(
            "MODMA EEG must be a 2D channels-by-samples array."
        )

    if signal.shape[0] < MODMA_MIN_CHANNELS:
        raise ValueError(
            f"Expected at least {MODMA_MIN_CHANNELS} channels. "
            f"Found {signal.shape[0]}."
        )

    if signal.shape[1] < WINDOW_SAMPLES:
        raise ValueError(
            "MODMA recording is shorter than four seconds."
        )

    if not np.isfinite(signal).all():
        raise ValueError(
            "MODMA EEG contains NaN or infinite values."
        )

    # -----------------------------------------------
    # Apply the exact training preprocessing
    # Fourth-order Butterworth bandpass: 0.5-40 Hz
    # -----------------------------------------------

    sos = butter(
        MODMA_FILTER_ORDER,
        [MODMA_LOW_CUT_HZ, MODMA_HIGH_CUT_HZ],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    filtered_signal = sosfiltfilt(
        sos,
        signal,
        axis=1
    )

    return filtered_signal, fs, variable_name


# =====================================================
# EXTRACT MODMA WINDOW FEATURES
# =====================================================

def extract_modma_feature_rows(signal, feature_columns):

    if signal.ndim != 2:
        raise ValueError(
            "MODMA EEG must have channels-by-samples shape."
        )

    if signal.shape[0] < MODMA_MIN_CHANNELS:
        raise ValueError(
            f"Expected at least {MODMA_MIN_CHANNELS} channels."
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

        for feature in feature_columns:

            if feature not in extracted:
                raise ValueError(
                    f"Required MODMA feature missing: {feature}"
                )

            row[feature] = extracted[feature]

        rows.append(row)

    if not rows:
        raise ValueError(
            "No valid MODMA windows were extracted."
        )

    feature_df = pd.DataFrame(
        rows,
        columns=feature_columns
    )

    feature_df = feature_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    if feature_df.isna().any().any():
        raise ValueError(
            "Extracted MODMA features contain invalid values."
        )

    return feature_df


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
        raise ValueError(
            "Expected 15 four-class features."
        )

    if getattr(scaler, "n_features_in_", 15) != 15:
        raise ValueError(
            "Four-class scaler does not match 15 features."
        )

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

    feature_columns = joblib.load(
        MODMA_FEATURE_FILE
    )

    if len(feature_columns) != 8:
        raise ValueError(
            "Expected 8 MODMA features."
        )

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
        raise ValueError(
            f"Missing Bonn columns: {missing}"
        )

    df = df[
        df["group"].isin(["C", "E"])
    ].copy()

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=FEATURE_NAMES
    )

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

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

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

    final_model.fit(
        X,
        y
    )

    return (
        final_model,
        accuracy,
        matrix,
        report,
        len(df)
    )


# =====================================================
# EXTRACT FOUR-CLASS FEATURES
# =====================================================

def extract_four_class_features(signal, source):

    if source == "Bonn":

        if signal.ndim != 1:
            raise ValueError(
                "Bonn EEG must be a one-dimensional signal."
            )

        features = extract_features(
            signal,
            FS
        )

        row = {
            name: features[name]
            for name in FOUR_CLASS_FEATURES
        }

        return pd.DataFrame(
            [row],
            columns=FOUR_CLASS_FEATURES
        )

    elif source == "MODMA":

        if signal.ndim != 2:
            raise ValueError(
                "MODMA EEG must have channels-by-samples shape."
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
            raise ValueError(
                "No valid MODMA windows extracted."
            )

        return pd.DataFrame(
            rows,
            columns=FOUR_CLASS_FEATURES
        )

    raise ValueError(
        "Unknown EEG dataset source."
    )


# =====================================================
# APPLICATION HEADER
# =====================================================

st.title(
    "🧠 EEG-Based Detection System"
)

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

    st.header(
        "Four-Class EEG Classification"
    )

    st.write(
        "Classifies EEG features into four experimental categories."
    )

    source = st.selectbox(
        "Select EEG Dataset",
        ["Bonn", "MODMA"]
    )

    if source == "Bonn":

        accepted_type = ["txt"]
        upload_label = "Upload Bonn EEG recording (.txt)"

    else:

        accepted_type = ["mat"]
        upload_label = "Upload MODMA EEG recording (.mat)"

    st.info(
        f"Selected dataset: {source}. "
        f"Accepted file format: .{accepted_type[0]}"
    )

    try:

        model, scaler = load_four_class_model()

        st.success(
            "Four-class model and scaler loaded successfully."
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Model",
            "Extra Trees"
        )

        col2.metric(
            "Features",
            "15"
        )

        uploaded_file = st.file_uploader(
            upload_label,
            type=accepted_type,
            key="four_class_upload"
        )

        if uploaded_file is not None:

            if source == "Bonn":

                signal = load_bonn_txt(
                    uploaded_file
                )

            else:

                signal, fs, variable_name = load_modma_mat(
                    uploaded_file
                )

                st.success(
                    f"MODMA signal loaded: {variable_name}"
                )

                st.caption(
                    f"Sampling rate: {fs} Hz | "
                    f"Channels: {signal.shape[0]} | "
                    f"Samples: {signal.shape[1]}"
                )

            if not np.isfinite(signal).all():

                st.error(
                    "EEG file contains invalid values."
                )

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

                    st.error(
                        "No valid EEG features extracted."
                    )

                else:

                    scaled_features = scaler.transform(
                        feature_df[FOUR_CLASS_FEATURES]
                    )

                    predictions = model.predict(
                        scaled_features
                    )

                    probabilities = model.predict_proba(
                        scaled_features
                    )

                    average_probabilities = np.mean(
                        probabilities,
                        axis=0
                    )

                    model_classes = list(
                        model.classes_
                    )

                    predicted_class = model_classes[
                        int(np.argmax(average_probabilities))
                    ]

                    if isinstance(
                        predicted_class,
                        (int, np.integer)
                    ):

                        predicted_label = CLASS_LABELS.get(
                            int(predicted_class),
                            str(predicted_class)
                        )

                    else:

                        predicted_label = str(
                            predicted_class
                        )

                    confidence = float(
                        np.max(average_probabilities)
                    )

                    st.divider()

                    st.subheader(
                        "Four-Class Prediction Result"
                    )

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

                    st.subheader(
                        "Class Scores"
                    )

                    score_rows = []

                    for index, class_id in enumerate(model_classes):

                        if isinstance(
                            class_id,
                            (int, np.integer)
                        ):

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

                    score_df = pd.DataFrame(
                        score_rows
                    )

                    st.bar_chart(
                        score_df.set_index("Class")
                    )

                    st.dataframe(
                        score_df,
                        use_container_width=True
                    )

                    st.subheader(
                        "Extracted EEG Features"
                    )

                    st.dataframe(
                        feature_df,
                        use_container_width=True
                    )

                    with st.expander(
                        "Individual window predictions"
                    ):

                        window_labels = []

                        for prediction in predictions:

                            if isinstance(
                                prediction,
                                (int, np.integer)
                            ):

                                window_labels.append(
                                    CLASS_LABELS.get(
                                        int(prediction),
                                        str(prediction)
                                    )
                                )

                            else:

                                window_labels.append(
                                    str(prediction)
                                )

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

        st.error(
            f"Four-class detection error: {str(e)}"
        )


# =====================================================
# BONN EPILEPSY DETECTION
# =====================================================

elif choice == "Bonn - Epilepsy Detection":

    st.header(
        "Bonn EEG - Epilepsy Detection"
    )

    try:

        model, accuracy, matrix, report, total = train_bonn_model()

        st.success(
            "Bonn model loaded successfully."
        )

        st.metric(
            "Holdout Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        uploaded_file = st.file_uploader(
            "Upload Bonn EEG recording (.txt)",
            type=["txt"],
            key="bonn_upload"
        )

        if uploaded_file is not None:

            signal = load_bonn_txt(
                uploaded_file
            )

            features = extract_features(
                signal,
                FS
            )

            input_df = pd.DataFrame(
                [features],
                columns=FEATURE_NAMES
            )

            prediction = int(
                model.predict(input_df)[0]
            )

            probabilities = model.predict_proba(
                input_df
            )[0]

            classes = list(
                model.classes_
            )

            if prediction == 1:

                st.error(
                    "Predicted Class: Ictal (Seizure)"
                )

            else:

                st.success(
                    "Predicted Class: Interictal"
                )

            st.metric(
                "Model Confidence",
                f"{probabilities[classes.index(prediction)] * 100:.2f}%"
            )

            with st.expander(
                "Extracted Features"
            ):

                st.dataframe(
                    input_df
                )

        with st.expander(
            "Model Evaluation"
        ):

            st.write(
                "Confusion Matrix"
            )

            st.dataframe(
                pd.DataFrame(
                    matrix,
                    index=[
                        "Actual Interictal",
                        "Actual Ictal"
                    ],
                    columns=[
                        "Predicted Interictal",
                        "Predicted Ictal"
                    ]
                )
            )

            st.dataframe(
                pd.DataFrame(report).transpose()
            )

    except Exception as e:

        st.error(
            f"Bonn detection error: {str(e)}"
        )


# =====================================================
# MODMA DEPRESSION DETECTION
# =====================================================

elif choice == "MODMA - Depression Detection":

    st.header(
        "MODMA EEG - Depression Detection"
    )

    try:

        model, feature_columns = load_modma_model()

        st.success(
            "Optimized MODMA model loaded successfully."
        )

        st.metric(
            "Selected Features",
            len(feature_columns)
        )

        uploaded_file = st.file_uploader(
            "Upload MODMA EEG recording (.mat)",
            type=["mat"],
            key="modma_upload"
        )

        if uploaded_file is not None:

            signal, fs, variable_name = load_modma_mat(
                uploaded_file
            )

            st.success(
                f"MODMA signal loaded: {variable_name}"
            )

            st.caption(
                f"Sampling rate: {fs} Hz | "
                f"Channels: {signal.shape[0]} | "
                f"Samples: {signal.shape[1]}"
            )

            input_df = extract_modma_feature_rows(
                signal,
                feature_columns
            )

            predictions = model.predict(
                input_df
            )

            probabilities = model.predict_proba(
                input_df
            )

            classes = list(
                model.classes_
            )

            average_probabilities = np.mean(
                probabilities,
                axis=0
            )

            final_index = int(
                np.argmax(average_probabilities)
            )

            final_prediction = classes[
                final_index
            ]

            if final_prediction == "Depressed":

                st.error(
                    "Predicted Class: Depressed"
                )

            else:

                st.success(
                    "Predicted Class: Healthy"
                )

            st.metric(
                "Model Score",
                f"{average_probabilities[final_index] * 100:.2f}%"
            )

            st.metric(
                "EEG Windows",
                len(input_df)
            )

            with st.expander(
                "Extracted Features"
            ):

                st.dataframe(
                    input_df,
                    use_container_width=True
                )

    except Exception as e:

        st.error(
            f"MODMA detection error: {str(e)}"
        )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "EEG-Based Detection System | Academic Major Project"
)
