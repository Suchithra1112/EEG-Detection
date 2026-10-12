
from pathlib import Path
import csv

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw" / "modma"
OUT_DIR = ROOT / "data" / "processed" / "modma"

LOW_CUT_HZ = 0.5
HIGH_CUT_HZ = 40.0
FILTER_ORDER = 4


def find_signal_variable(mat_data):
    """Find the 2D EEG array with at least 100 rows."""
    candidates = []

    for name, value in mat_data.items():
        if name.startswith("__") or name.lower().startswith("impedances"):
            continue

        array = np.asarray(value)

        if array.ndim == 2 and array.shape[0] >= 100:
            if np.issubdtype(array.dtype, np.number):
                candidates.append((name, array))

    if len(candidates) != 1:
        raise ValueError(
            f"Expected one EEG array; found "
            f"{[name for name, _ in candidates]}"
        )

    return candidates[0]


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"MODMA folder not found: {RAW_DIR}")

    files = sorted(RAW_DIR.rglob("*.mat"))

    if not files:
        raise FileNotFoundError(f"No .mat files found in {RAW_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = []

    for index, file in enumerate(files, start=1):
        try:
            mat_data = loadmat(file)

            if "samplingRate" not in mat_data:
                raise ValueError("Missing samplingRate variable")

            fs_values = np.asarray(
                mat_data["samplingRate"], dtype=float
            ).ravel()

            if fs_values.size != 1:
                raise ValueError("Invalid samplingRate value")

            fs = float(fs_values[0])

            if not np.isfinite(fs) or fs <= 2 * HIGH_CUT_HZ:
                raise ValueError(f"Invalid sampling rate: {fs}")

            variable_name, signal = find_signal_variable(mat_data)
            signal = np.asarray(signal, dtype=np.float64)

            if signal.shape[1] < 4:
                raise ValueError("Signal is too short")

            if not np.isfinite(signal).all():
                raise ValueError("Signal contains non-finite values")

            sos = butter(
                FILTER_ORDER,
                [LOW_CUT_HZ, HIGH_CUT_HZ],
                btype="bandpass",
                fs=fs,
                output="sos",
            )

            filtered = sosfiltfilt(sos, signal, axis=1)

            relative_path = file.relative_to(RAW_DIR)
            output_file = OUT_DIR / relative_path.with_suffix(".npy")
            output_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(output_file, filtered, allow_pickle=False)

            report.append({
                "filename": file.name,
                "relative_path": str(relative_path),
                "signal_variable": variable_name,
                "channels_or_rows": signal.shape[0],
                "samples": signal.shape[1],
                "sampling_rate_hz": fs,
                "status": "success",
                "error": "",
            })

        except Exception as error:
            report.append({
                "filename": file.name,
                "relative_path": str(file.relative_to(RAW_DIR)),
                "signal_variable": "",
                "channels_or_rows": "",
                "samples": "",
                "sampling_rate_hz": "",
                "status": "failed",
                "error": str(error),
            })

        if index % 10 == 0 or index == len(files):
            print(f"Processed {index}/{len(files)} files")

    report_path = OUT_DIR / "preprocessing_report.csv"

    with report_path.open(
        "w", newline="", encoding="utf-8"
    ) as file_handle:
        writer = csv.DictWriter(
            file_handle,
            fieldnames=[
                "filename",
                "relative_path",
                "signal_variable",
                "channels_or_rows",
                "samples",
                "sampling_rate_hz",
                "status",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(report)

    successful = sum(row["status"] == "success" for row in report)
    failed = len(report) - successful

    print("\nMODMA PREPROCESSING SUMMARY")
    print("=" * 40)
    print("Files found:", len(files))
    print("Successful:", successful)
    print("Failed:", failed)
    print("Report:", report_path)
    print("Output folder:", OUT_DIR)

    if failed:
        print("\nFirst failures:")
        for row in report:
            if row["status"] == "failed":
                print(row["filename"], "->", row["error"])


if __name__ == "__main__":
    main()
