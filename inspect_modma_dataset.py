
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw" / "modma"


def inspect_mat_file(file):
    print(f"\nFile: {file.name}")
    print(f"Path: {file.relative_to(DATA_DIR)}")
    print(f"Size: {file.stat().st_size / (1024 * 1024):.2f} MB")

    try:
        from scipy.io import loadmat

        data = loadmat(file)

        for key, value in data.items():
            if key.startswith("__"):
                continue

            if isinstance(value, np.ndarray):
                print(
                    f"  Variable: {key} | "
                    f"Shape: {value.shape} | "
                    f"Type: {value.dtype}"
                )
            else:
                print(f"  Variable: {key} | Type: {type(value).__name__}")

    except (NotImplementedError, ValueError, OSError):
        # MATLAB v7.3 files may require h5py.
        try:
            import h5py

            with h5py.File(file, "r") as data:
                for key, value in data.items():
                    if isinstance(value, h5py.Dataset):
                        print(
                            f"  Variable: {key} | "
                            f"Shape: {value.shape} | "
                            f"Type: {value.dtype}"
                        )
                    else:
                        print(f"  Group: {key}")
        except Exception as error:
            print(f"Could not inspect file: {error}")

    except Exception as error:
        print(f"Inspection error: {error}")


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"MODMA folder not found: {DATA_DIR}")

    files = sorted(DATA_DIR.rglob("*.mat"))

    print("MODMA DATASET INSPECTION")
    print("=" * 50)
    print("Dataset folder:", DATA_DIR)
    print("MAT files found:", len(files))

    if not files:
        print("No .mat files found. Check the dataset folder.")
        return

    print("\nFirst 5 MATLAB files:")
    for file in files[:5]:
        inspect_mat_file(file)


if __name__ == "__main__":
    main()
