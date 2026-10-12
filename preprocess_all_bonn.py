
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
import csv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "bonn" / "Bonn"
OUT = ROOT / "data" / "processed" / "bonn"
FS = 173.61  # Verify against your dataset documentation

def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    # 0.5–40 Hz band-pass filter
    sos = butter(
        4, [0.5, 40.0],
        btype="bandpass",
        fs=FS,
        output="sos"
    )

    OUT.mkdir(parents=True, exist_ok=True)
    report = []
    successful = 0
    failed = 0

    for group in ["A", "B", "C", "D", "E"]:
        group_dir = DATA / group

        if not group_dir.exists():
            print(f"WARNING: Missing group {group}")
            continue

        output_dir = OUT / group
        output_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(group_dir.glob("*.txt"))

        for file in files:
            try:
                signal = np.loadtxt(file, dtype=float).reshape(-1)

                if signal.size == 0 or not np.all(np.isfinite(signal)):
                    raise ValueError("Empty or invalid signal")

                filtered = sosfiltfilt(sos, signal)

                # Save while preserving group and filename
                np.save(output_dir / f"{file.stem}.npy", filtered)

                report.append({
                    "group": group,
                    "filename": file.name,
                    "samples": len(signal),
                    "status": "success"
                })
                successful += 1

            except Exception as error:
                report.append({
                    "group": group,
                    "filename": file.name,
                    "samples": "",
                    "status": f"failed: {error}"
                })
                failed += 1

        print(f"Group {group}: processed {len(files)} files")

    report_path = OUT / "preprocessing_report.csv"

    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["group", "filename", "samples", "status"]
        )
        writer.writeheader()
        writer.writerows(report)

    print("\n===== PREPROCESSING SUMMARY =====")
    print("Successfully processed:", successful)
    print("Failed:", failed)
    print("Report:", report_path)
    print("Output folder:", OUT)

if __name__ == "__main__":
    main()
