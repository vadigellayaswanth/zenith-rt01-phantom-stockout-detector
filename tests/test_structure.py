"""Initial sanity tests for project structure, imports, and configuration."""

from pathlib import Path

from src.config import load_config
from src.data_processing import load_raw_data, preprocess_data
from src.demand_estimation import estimate_demand
from src.detection import compute_streak_score, detect_phantom_stockouts
from src.evaluation import precision_at_k, recall_score
from src.ranking import compute_risk_score, filter_snoozed_skus, get_top_k_per_store


def test_config_loads_defaults() -> None:
    """Verify that config/config.yaml loads expected project sections."""
    config = load_config()
    assert config["project"]["track"] == "RT-01"
    assert config["ranking"]["top_k_per_store"] == 20
    assert config["evaluation"]["k"] == 20


def test_required_directories_exist() -> None:
    """Verify the expected top-level project directories are present."""
    root = Path(__file__).resolve().parent.parent
    expected_dirs = [
        "data/raw",
        "data/processed",
        "src/data_processing",
        "src/demand_estimation",
        "src/detection",
        "src/ranking",
        "src/evaluation",
        "dashboard",
        "tests",
        "config",
        "notebooks",
    ]
    for rel_path in expected_dirs:
        assert (root / rel_path).is_dir(), f"Missing directory: {rel_path}"


def test_module_stubs_are_importable() -> None:
    """Verify all public stub functions are importable."""
    assert callable(load_raw_data)
    assert callable(preprocess_data)
    assert callable(estimate_demand)
    assert callable(compute_streak_score)
    assert callable(detect_phantom_stockouts)
    assert callable(compute_risk_score)
    assert callable(filter_snoozed_skus)
    assert callable(get_top_k_per_store)
    assert callable(precision_at_k)
    assert callable(recall_score)
