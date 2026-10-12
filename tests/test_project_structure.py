from src.config import (
    PROJECT_ROOT,
    BONN_RAW_DIR,
    MODMA_RAW_DIR
)

def test_project_directories_exist():
    assert PROJECT_ROOT.exists()
    assert BONN_RAW_DIR.exists()
    assert MODMA_RAW_DIR.exists()
