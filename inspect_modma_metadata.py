
from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "modma"
OUTPUT_FILE = ROOT / "data" / "processed" / "modma" / "metadata_inspection.csv"


def main():
    files = sorted(DATA_DIR.rglob("*.mat"))
    if not files:
        raise FileNotFoundError(f"No MAT files found in {DATA_DIR}")

    rows = []

    for file in files:
        try:
            data = loadmat(file)
            signal_keys = [
                k for k, v in data.items()
                if not k.startswith("__")
                and isinstance(v, np.ndarray)
                and v.ndim == 2
                and np.issubdtype(v.dtype, np.number)
                and v.shape[0] >= 32
                and v.shape[1] >= 1000
            ]

            rate = data.get("samplingRate")
            sampling_rate = (
                float(np.asarray(rate).squeeze())
                if rate is not None else np.nan
            )

            rows.append({
                "filename": file.name,
                "relative_path": str(file.relative_to(DATA_DIR)),
                "file_size_mb": round(file.stat().st_size / (1024 ** 2), 2),
                "signal_variable": signal_keys[0] if signal_keys else "",
                "signal_shape": str(data[signal_keys[0]].shape)
                    if signal_keys else "",
                "sampling_rate_hz": sampling_rate,
                "status": "ok" if signal_keys and np.isfinite(sampling_rate)
                    and sampling_rate > 0 else "check_required",
            })

        except Exception as error:
            rows.append({
                "filename": file.name,
                "relative_path": str(file.relative_to(DATA_DIR)),
                "file_size_mb": round(file.stat().st_size / (1024 ** 2), 2),
                "signal_variable": "",
                "signal_shape": "",
                "sampling_rate_hz": np.nan,
                "status": f"error: {error}",
            })

    report = pd.DataFrame(rows)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT_FILE, index=False)

    print("MODMA METADATA SUMMARY")
    print("=" * 40)
    print("Files found:", len(report))
    print("Status counts:")
    print(report["status"].value_counts(dropna=False))
    print("\nSampling rates:")
    print(report["sampling_rate_hz"].value_counts(dropna=False).sort_index())
    print("\nFirst 15 files:")
    print(report.head(15).to_string(index=False))
    print("\nReport saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
