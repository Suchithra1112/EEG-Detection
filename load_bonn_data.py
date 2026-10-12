
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Project root is the folder containing this script
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "bonn" / "Bonn"


def main():
    print("Dataset path:", DATASET_PATH)
    print("Path exists:", DATASET_PATH.exists())

    if not DATASET_PATH.exists():
        print("\nBonn folder not found.")
        print("Checking available files under data/raw/bonn ...")

        alternative = PROJECT_ROOT / "data" / "raw" / "bonn"
        if alternative.exists():
            for path in list(alternative.rglob("*.txt"))[:10]:
                print(path)
        return

    files = sorted(DATASET_PATH.rglob("*.txt"))

    if not files:
        print("No .txt recordings found.")
        return

    file_path = files[0]
    print("\nLoading:", file_path.relative_to(DATASET_PATH))

    try:
        signal = np.loadtxt(file_path, dtype=float)
        signal = np.asarray(signal).flatten()
    except (ValueError, OSError) as error:
        print("Could not load this recording:", error)
        print("Please share the file format before proceeding.")
        return

    if signal.size == 0:
        print("The recording is empty.")
        return

    print("\nEEG SIGNAL SUMMARY")
    print("Number of samples:", len(signal))
    print("Minimum:", np.min(signal))
    print("Maximum:", np.max(signal))
    print("Mean:", np.mean(signal))
    print("Standard deviation:", np.std(signal))
    print("Missing values:", np.isnan(signal).sum())

    plt.figure(figsize=(12, 4))
    plt.plot(signal, linewidth=0.7)
    plt.title(f"Raw Bonn EEG: {file_path.name}")
    plt.xlabel("Sample index")
    plt.ylabel("Recorded amplitude")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
