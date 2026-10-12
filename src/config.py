from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

BONN_RAW_DIR = RAW_DATA_DIR / "bonn"
MODMA_RAW_DIR = RAW_DATA_DIR / "modma"

BONN_PROCESSED_DIR = PROCESSED_DATA_DIR / "bonn"
MODMA_PROCESSED_DIR = PROCESSED_DATA_DIR / "modma"
