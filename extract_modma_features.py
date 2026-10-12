
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import skew, kurtosis


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "modma"
DATA_DIR = ROOT / "data" / "processed" / "modma"

METADATA_NAME = (
    "subjects_information_EEG_128channels_resting_lanzhou_2015.xlsx"
)

FS = 250.0
LOW_CUT_HZ = 0.5
HIGH_CUT_HZ = 40.0

WINDOW_SECONDS = 4
OVERLAP = 0.5

WINDOW_SAMPLES = int(FS * WINDOW_SECONDS)
STEP_SAMPLES = int(WINDOW_SAMPLES * (1 - OVERLAP))


# --------------------------------------------------
# PARTICIPANT ID HANDLING
# --------------------------------------------------

def normalize_id(value):
    """Normalize participant IDs to eight digits."""
    if pd.isna(value):
        return None

    text = str(value).strip()

    if text.endswith(".0"):
        text = text[:-2]

    if not text.isdigit():
        return None

    return text.zfill(8)


def get_participant_id(filename):
    """Extract the eight-digit participant ID from a filename."""
    match = re.search(r"(?<!\d)(\d{8})(?!\d)", filename)
    return match.group(1) if match else None


# --------------------------------------------------
# LOAD PARTICIPANT DIAGNOSES
# --------------------------------------------------

def load_labels():
    """Load MDD and HC labels from the MODMA metadata."""
    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"MODMA raw directory not found: {RAW_DIR}"
        )

    metadata_files = list(RAW_DIR.rglob(METADATA_NAME))

    if not metadata_files:
        raise FileNotFoundError(
            f"Metadata workbook not found: {METADATA_NAME}"
        )

    metadata_file = metadata_files[0]

    metadata = pd.read_excel(
        metadata_file,
        sheet_name="Sheet1"
    )

    metadata.columns = (
        metadata.columns.astype(str).str.strip().str.lower()
    )

    if "subject id" not in metadata.columns or "type" not in metadata.columns:
        raise ValueError(
            "Required columns 'subject id' and 'type' are missing. "
            f"Available columns: {metadata.columns.tolist()}"
        )

    metadata = metadata[["subject id", "type"]].dropna().copy()

    metadata["participant_id"] = (
        metadata["subject id"].apply(normalize_id)
    )

    metadata["diagnosis"] = (
        metadata["type"].astype(str).str.strip().str.upper()
    )

    metadata = metadata[
        metadata["participant_id"].notna()
        & metadata["diagnosis"].isin(["MDD", "HC"])
    ].copy()

    # Check whether any participant has conflicting labels.
    conflicts = (
        metadata.groupby("participant_id")["diagnosis"].nunique()
    )
    conflicts = conflicts[conflicts > 1]

    if not conflicts.empty:
        raise ValueError(
            "Conflicting diagnosis labels for participant IDs: "
            f"{conflicts.index.tolist()}"
        )

    metadata = metadata.drop_duplicates(
        subset=["participant_id"]
    )

    label_map = dict(
        zip(metadata["participant_id"], metadata["diagnosis"])
    )

    print("Metadata file:", metadata_file)
    print("Participants with labels:", len(label_map))
    print("\nParticipant counts by diagnosis:")
    print(metadata["diagnosis"].value_counts().to_string())

    return label_map


# --------------------------------------------------
# FEATURE EXTRACTION
# --------------------------------------------------

def get_features(window):
    """
    Extract 30 features from a window.

    Input shape: channels x samples.
    Fifteen feature types are calculated per channel.
    Their mean and standard deviation across channels
    produce 30 features per window.
    """
    window = np.asarray(window, dtype=np.float64)

    if window.ndim != 2:
        raise ValueError("EEG window must be a 2D array.")

    if not np.isfinite(window).all():
        raise ValueError("EEG window contains non-finite values.")

    # Statistical features.
    mean = np.mean(window, axis=1)
    std = np.std(window, axis=1)
    variance = np.var(window, axis=1)
    rms = np.sqrt(np.mean(window ** 2, axis=1))
    peak_to_peak = np.ptp(window, axis=1)

    skewness = np.nan_to_num(
        skew(window, axis=1, bias=False),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    kurt = np.nan_to_num(
        kurtosis(window, axis=1, bias=False),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    # Hjorth features.
    first_diff = np.diff(window, axis=1)
    second_diff = np.diff(first_diff, axis=1)

    variance_first = np.var(first_diff, axis=1)
    variance_second = np.var(second_diff, axis=1)

    mobility = np.sqrt(
        np.divide(
            variance_first,
            variance,
            out=np.zeros_like(variance),
            where=variance > 0
        )
    )

    mobility_first = np.sqrt(
        np.divide(
            variance_second,
            variance_first,
            out=np.zeros_like(variance_first),
            where=variance_first > 0
        )
    )

    complexity = np.divide(
        mobility_first,
        mobility,
        out=np.zeros_like(mobility),
        where=mobility > 0
    )

    # Welch power spectral density.
    frequencies, psd = welch(
        window,
        fs=FS,
        axis=1,
        nperseg=min(512, window.shape[1])
    )

    def band_power(low, high):
        mask = (frequencies >= low) & (frequencies < high)

        if mask.sum() < 2:
            return np.zeros(window.shape[0], dtype=float)

        return np.trapezoid(
            psd[:, mask],
            frequencies[mask],
            axis=1
        )

    channel_features = {
        "mean": mean,
        "std": std,
        "variance": variance,
        "rms": rms,
        "peak_to_peak": peak_to_peak,
        "skewness": skewness,
        "kurtosis": kurt,
        "hjorth_activity": variance,
        "hjorth_mobility": mobility,
        "hjorth_complexity": complexity,
        "delta_power": band_power(0.5, 4.0),
        "theta_power": band_power(4.0, 8.0),
        "alpha_power": band_power(8.0, 13.0),
        "beta_power": band_power(13.0, 30.0),
        "gamma_power": band_power(30.0, 40.0),
    }

    # Aggregate channel features into mean and standard deviation.
    result = {}

    for feature_name, values in channel_features.items():
        result[f"{feature_name}_mean"] = float(np.mean(values))
        result[f"{feature_name}_std"] = float(np.std(values))

    return result


# --------------------------------------------------
# MAIN FEATURE EXTRACTION
# --------------------------------------------------

def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Processed EEG directory not found: {DATA_DIR}"
        )

    label_map = load_labels()

    files = sorted(DATA_DIR.rglob("*.npy"))

    if not files:
        raise FileNotFoundError(
            f"No processed .npy recordings found in {DATA_DIR}"
        )

    rows = []
    skipped = []
    matched_recordings = 0

    for index, file in enumerate(files, start=1):
        participant_id = get_participant_id(file.stem)

        if participant_id is None:
            skipped.append(
                (file.name, "Could not find an eight-digit participant ID")
            )
            continue

        diagnosis = label_map.get(participant_id)

        if diagnosis not in {"MDD", "HC"}:
            skipped.append(
                (file.name, f"No diagnosis found for ID {participant_id}")
            )
            continue

        try:
            signal = np.load(
                file,
                mmap_mode="r",
                allow_pickle=False
            )

            # Expected layout: channels x samples.
            if signal.ndim != 2 or signal.shape[0] < 100:
                raise ValueError(
                    f"Unexpected signal shape: {signal.shape}"
                )

            if signal.shape[1] < WINDOW_SAMPLES:
                raise ValueError(
                    "Recording is shorter than four seconds."
                )

            if not np.isfinite(signal).all():
                raise ValueError(
                    "Recording contains non-finite values."
                )

            matched_recordings += 1
            window_id = 0

            for start in range(
                0,
                signal.shape[1] - WINDOW_SAMPLES + 1,
                STEP_SAMPLES
            ):
                window = np.asarray(
                    signal[:, start:start + WINDOW_SAMPLES],
                    dtype=np.float64
                )

                features = get_features(window)

                features.update({
                    "participant_id": participant_id,
                    "diagnosis": diagnosis,
                    "filename": file.name,
                    "window_id": window_id,
                    "start_sample": start,
                })

                rows.append(features)
                window_id += 1

        except Exception as error:
            skipped.append((file.name, str(error)))

        if index % 10 == 0 or index == len(files):
            print(f"Processed {index}/{len(files)} recordings")

    if not rows:
        print("\nNo feature windows were extracted.")
        print("First skipped files:", skipped[:10])

        raise RuntimeError(
            "No features extracted. Check participant ID mapping, "
            "recording filenames, and file paths."
        )

    df = pd.DataFrame(rows)

    # Place identifying columns first.
    first_columns = [
        "participant_id",
        "diagnosis",
        "filename",
        "window_id",
        "start_sample"
    ]

    df = df[
        first_columns
        + [
            column for column in df.columns
            if column not in first_columns
        ]
    ]

    # Check feature values for NaN and infinity.
    feature_columns = [
        column for column in df.columns
        if column not in first_columns
    ]

    numeric_features = df[feature_columns].to_numpy(dtype=float)
    non_finite_count = int(
        (~np.isfinite(numeric_features)).sum()
    )

    output_file = DATA_DIR / "modma_features.csv"
    df.to_csv(output_file, index=False)

    print("\nMODMA FEATURE EXTRACTION SUMMARY")
    print("=" * 42)
    print("Recordings found:", len(files))
    print("Recordings matched to metadata:", matched_recordings)
    print("Extracted windows:", len(df))
    print("Unique participants:", df["participant_id"].nunique())
    print("Features per window:", len(feature_columns))
    print("Non-finite feature values:", non_finite_count)

    print("\nParticipant counts by diagnosis:")
    print(
        df[["participant_id", "diagnosis"]]
        .drop_duplicates()["diagnosis"]
        .value_counts()
        .to_string()
    )

    print("\nWindow counts by diagnosis:")
    print(df["diagnosis"].value_counts().to_string())

    print("\nSkipped recordings:", len(skipped))

    if skipped:
        print("\nFirst skipped examples:")
        for filename, reason in skipped[:10]:
            print(f"  {filename}: {reason}")

    print("\nFeature CSV saved to:")
    print(output_file)


if __name__ == "__main__":
    main()
