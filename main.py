
from pathlib import Path

# Update this path if your Bonn folder is located elsewhere.
DATASET_PATH = Path("data/raw/bonn")

def inspect_dataset():
    if not DATASET_PATH.exists():
        print(f"ERROR: Dataset folder not found: {DATASET_PATH.resolve()}")
        print("Check the folder name and location.")
        return

    print("BONN EEG DATASET INSPECTION")
    print("=" * 45)
    print(f"Dataset path: {DATASET_PATH.resolve()}")

    files = [p for p in DATASET_PATH.rglob("*") if p.is_file()]
    folders = [p for p in DATASET_PATH.rglob("*") if p.is_dir()]

    print(f"\nNumber of files: {len(files)}")
    print(f"Number of subfolders: {len(folders)}")

    print("\nSubfolders:")
    for folder in folders[:50]:
        print(f"  {folder.relative_to(DATASET_PATH)}")

    print("\nFiles (first 50):")
    for file in files[:50]:
        print(
            f"  {file.relative_to(DATASET_PATH)} "
            f"({file.stat().st_size:,} bytes)"
        )

    if len(files) > 50:
        print(f"  ... and {len(files) - 50} more files")

if __name__ == "__main__":
    inspect_dataset()
