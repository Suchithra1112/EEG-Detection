
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt


# ==================================================
# 1. PROJECT AND DATASET PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "bonn" / "Bonn"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "bonn"

# Commonly reported Bonn EEG sampling frequency.
# Confirm this using your dataset documentation.
FS = 173.61

LOWCUT = 0.5
HIGHCUT = 40.0
NOTCH_FREQ = 50.0


# ==================================================
# 2. BAND-PASS FILTER
# ==================================================

def bandpass_filter(signal, fs):
    nyquist = fs / 2

    if not (0 < LOWCUT < HIGHCUT < nyquist):
        raise ValueError(
            "Invalid filter cutoffs for the sampling frequency."
        )

    sos = butter(
        4,
        [LOWCUT, HIGHCUT],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    return sosfiltfilt(sos, signal)


# ==================================================
# 3. NOTCH FILTER
# ==================================================

def notch_filter(signal, fs):
    # Apply only when the notch frequency is below Nyquist.
    if NOTCH_FREQ >= fs / 2:
        print("Skipping 50 Hz notch: above Nyquist frequency.")
        return signal.copy()

    b, a = iirnotch(NOTCH_FREQ, Q=30, fs=fs)
    return filtfilt(b, a, signal)


# ==================================================
# 4. LOAD EEG RECORDING
# ==================================================

def load_eeg_file(file_path):
    signal = np.loadtxt(file_path, dtype=float)
    signal = np.asarray(signal).reshape(-1)

    if signal.size == 0:
        raise ValueError("EEG recording is empty.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("EEG contains NaN or infinite values.")

    return signal


# ==================================================
# 5. PREPROCESS, VALIDATE AND SAVE
# ==================================================

def main():
    print("=" * 55)
    print("BONN EEG PREPROCESSING")
    print("=" * 55)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_PATH}"
        )

    # Find actual TXT files without assuming a filename.
    files = sorted(DATASET_PATH.rglob("*.txt"))

    if not files:
        raise FileNotFoundError(
            f"No TXT recordings found in {DATASET_PATH}"
        )

    # First recording only: validation stage.
    file_path = files[0]

    print("Dataset path:", DATASET_PATH)
    print("Recording:", file_path.relative_to(DATASET_PATH))

    raw_signal = load_eeg_file(file_path)

    # Filtering
    notched_signal = notch_filter(raw_signal, FS)
    filtered_signal = bandpass_filter(notched_signal, FS)

    # Validate output
    if len(raw_signal) != len(filtered_signal):
        raise ValueError("Signal length changed unexpectedly.")

    if not np.all(np.isfinite(filtered_signal)):
        raise ValueError("Filtered signal contains invalid values.")

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save numerical signal
    output_path = OUTPUT_DIR / f"{file_path.stem}_filtered.npy"
    np.save(output_path, filtered_signal)

    # Save a copy as text for convenient inspection
    text_path = OUTPUT_DIR / f"{file_path.stem}_filtered.txt"
    np.savetxt(text_path, filtered_signal, fmt="%.8f")

    # Print statistics
    print("\nRAW SIGNAL")
    print("Samples:", len(raw_signal))
    print("Minimum:", np.min(raw_signal))
    print("Maximum:", np.max(raw_signal))
    print("Mean:", np.mean(raw_signal))
    print("Standard deviation:", np.std(raw_signal))

    print("\nFILTERED SIGNAL")
    print("Samples:", len(filtered_signal))
    print("Minimum:", np.min(filtered_signal))
    print("Maximum:", np.max(filtered_signal))
    print("Mean:", np.mean(filtered_signal))
    print("Standard deviation:", np.std(filtered_signal))
    print("Missing or invalid values:", 
          np.sum(~np.isfinite(filtered_signal)))

    print("\nSampling frequency used:", FS, "Hz")
    print("Duration:", round(len(raw_signal) / FS, 2), "seconds")
    print("Saved NumPy file:", output_path)
    print("Saved text file:", text_path)

    # Plot raw and filtered signals
    time = np.arange(len(raw_signal)) / FS

    fig, axes = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True
    )

    axes[0].plot(time, raw_signal, linewidth=0.7)
    axes[0].set_title("Raw Bonn EEG")
    axes[0].set_ylabel("Amplitude")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time, filtered_signal, linewidth=0.7)
    axes[1].set_title("Preprocessed Bonn EEG (0.5–40 Hz)")
    axes[1].set_xlabel("Time (seconds)")
    axes[1].set_ylabel("Amplitude")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print("\nPreprocessing validation completed.")


if __name__ == "__main__":
    main()
