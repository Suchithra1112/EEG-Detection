
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import skew, kurtosis

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed" / "bonn"
OUTPUT_FILE = DATA_DIR / "bonn_features.csv"
REPORT_FILE = DATA_DIR / "feature_extraction_report.json"

FS = 173.61
EXPECTED_GROUPS = ["A", "B", "C", "D", "E"]
EXPECTED_SAMPLES = 4097
N_PER_SEG = 512

FEATURE_NAMES = [
    "mean", "std", "variance", "rms", "peak_to_peak",
    "skewness", "kurtosis",
    "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
    "total_power", "dominant_frequency",
    "delta_power", "theta_power", "alpha_power",
    "beta_power", "gamma_power",
]


def integrate_band(freq, psd, low, high):
    """Integrate PSD between exact band boundaries."""
    if low < freq[0] or high > freq[-1] or low >= high:
        raise ValueError(f"Invalid frequency band: {low}-{high} Hz")

    inside = (freq > low) & (freq < high)
    band_freq = np.concatenate(([low], freq[inside], [high]))
    band_psd = np.interp(band_freq, freq, psd)

    return float(np.trapezoid(band_psd, band_freq))


def extract_features(signal, fs):
    signal = np.asarray(signal, dtype=float).reshape(-1)

    if signal.size != EXPECTED_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_SAMPLES} samples, got {signal.size}"
        )
    if not np.all(np.isfinite(signal)):
        raise ValueError("Signal contains NaN or infinite values")

    variance = float(np.var(signal))
    first_diff = np.diff(signal)
    second_diff = np.diff(first_diff)
    diff_variance = float(np.var(first_diff))

    activity = variance
    mobility = (
        np.sqrt(diff_variance / variance) if variance > 0 else 0.0
    )

    mobility_diff = (
        np.sqrt(np.var(second_diff) / diff_variance)
        if diff_variance > 0 else 0.0
    )
    complexity = (
        mobility_diff / mobility if mobility > 0 else 0.0
    )

    # Welch PSD: frequency-bin spacing is fs / N_PER_SEG.
    frequencies, psd = welch(
        signal,
        fs=fs,
        nperseg=min(N_PER_SEG, signal.size),
        detrend="constant",
        scaling="density",
    )

    features = {
        "mean": float(np.mean(signal)),
        "std": float(np.std(signal)),
        "variance": variance,
        "rms": float(np.sqrt(np.mean(signal ** 2))),
        "peak_to_peak": float(np.ptp(signal)),
        "skewness": float(skew(signal)),
        "kurtosis": float(kurtosis(signal)),
        "hjorth_activity": activity,
        "hjorth_mobility": float(mobility),
        "hjorth_complexity": float(complexity),
        "total_power": float(np.trapezoid(psd, frequencies)),
        "dominant_frequency": float(
            frequencies[np.argmax(psd)]
        ),
        "delta_power": integrate_band(frequencies, psd, 0.5, 4),
        "theta_power": integrate_band(frequencies, psd, 4, 8),
        "alpha_power": integrate_band(frequencies, psd, 8, 13),
        "beta_power": integrate_band(frequencies, psd, 13, 30),
        "gamma_power": integrate_band(frequencies, psd, 30, 40),
    }

    if not np.all(np.isfinite(list(features.values()))):
        raise ValueError("Extracted features contain NaN or infinity")

    return features


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Processed data folder not found: {DATA_DIR}")

    rows = []
    failures = []
    group_counts = {}

    for group in EXPECTED_GROUPS:
        group_dir = DATA_DIR / group

        if not group_dir.exists():
            failures.append({
                "group": group,
                "filename": "",
                "error": "Missing group folder",
            })
            group_counts[group] = 0
            continue

        files = sorted(group_dir.glob("*.npy"))
        group_counts[group] = len(files)

        for file in files:
            try:
                signal = np.load(file, allow_pickle=False)
                features = extract_features(signal, FS)
                features["filename"] = file.stem
                features["group"] = group
                rows.append(features)
            except Exception as error:
                failures.append({
                    "group": group,
                    "filename": file.name,
                    "error": str(error),
                })

    if not rows:
        raise RuntimeError("No valid feature rows were extracted.")

    df = pd.DataFrame(rows)
    df = df[["filename", "group"] + FEATURE_NAMES]

    if df.duplicated(["group", "filename"]).any():
        raise RuntimeError("Duplicate group/filename entries found.")

    if not np.isfinite(df[FEATURE_NAMES].to_numpy(dtype=float)).all():
        raise RuntimeError("Non-finite values remain in the feature table.")

    df.to_csv(OUTPUT_FILE, index=False)

    report = {
        "sampling_rate_hz": FS,
        "expected_samples_per_recording": EXPECTED_SAMPLES,
        "welch_nperseg": N_PER_SEG,
        "welch_frequency_bin_spacing_hz": FS / N_PER_SEG,
        "feature_count": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
        "group_input_counts": group_counts,
        "successful_recordings": len(df),
        "failed_items": failures,
        "output_file": str(OUTPUT_FILE),
    }

    with REPORT_FILE.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nFEATURE EXTRACTION SUMMARY")
    print("=" * 45)
    print("Successful recordings:", len(df))
    print("Numeric features:", len(FEATURE_NAMES))
    print("Failed items:", len(failures))
    print("Frequency-bin spacing:", f"{FS / N_PER_SEG:.4f} Hz")
    print("Output:", OUTPUT_FILE)
    print("Report:", REPORT_FILE)
    print("\nSuccessful recordings per group:")
    print(df["group"].value_counts().reindex(EXPECTED_GROUPS, fill_value=0))

    if failures:
        print("\nFirst failures:")
        for item in failures[:10]:
            print(item)
        raise RuntimeError(
            "Feature extraction had failures. Review the report before training."
        )

    if len(df) != 500 or any(group_counts[g] != 100 for g in EXPECTED_GROUPS):
        raise RuntimeError(
            "Expected 500 recordings (100 per group). "
            "Check dataset completeness before training."
        )

    print("\nAll feature checks passed.")


if __name__ == "__main__":
    main()
