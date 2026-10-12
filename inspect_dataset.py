
from pathlib import Path

DATASET_PATH = Path("data/raw/bonn")

def inspect_dataset():
    if not DATASET_PATH.exists():
        print("Dataset folder not found!")
        print("Expected location:", DATASET_PATH.resolve())
        return

    print("BONN EEG DATASET INSPECTION")
    print("=" * 40)
    print("Dataset path:", DATASET_PATH.resolve())

    files = [p for p in DATASET_PATH.rglob("*") if p.is_file()]
    folders = [p for p in DATASET_PATH.rglob("*") if p.is_dir()]

    print("Total files:", len(files))
    print("Total subfolders:", len(folders))

    print("\nFolders:")
    for folder in folders:
        print(folder.relative_to(DATASET_PATH))

    print("\nFiles:")
    for file in files[:50]:
        print(file.relative_to(DATASET_PATH))

    if len(files) > 50:
        print("Additional files:", len(files) - 50)

if __name__ == "__main__":
    inspect_dataset()
