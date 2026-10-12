
from pathlib import Path
from collections import Counter

# Correct path based on your terminal output
DATASET_PATH = Path("data/raw/bonn/Bonn")

def main():
    if not DATASET_PATH.exists():
        print("ERROR: Folder not found:", DATASET_PATH.resolve())
        return

    counts = Counter()

    for file in DATASET_PATH.rglob("*.txt"):
        relative = file.relative_to(DATASET_PATH)

        if len(relative.parts) > 1:
            group = relative.parts[0]
        else:
            group = "Files directly in Bonn"

        counts[group] += 1

    print("\nBONN EEG DATASET SUMMARY")
    print("-" * 35)
    print("Dataset path:", DATASET_PATH.resolve())
    print("Total TXT files:", sum(counts.values()))
    print("\nFiles per group:")

    for group, count in sorted(counts.items()):
        print(f"{group}: {count}")

    print("\nFirst 5 files:")
    for file in sorted(DATASET_PATH.rglob("*.txt"))[:5]:
        print(file.relative_to(DATASET_PATH))

if __name__ == "__main__":
    main()
