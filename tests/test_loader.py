"""Functional tests for src/data_processing/loader.py using small in-memory fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_processing.loader import load_raw_data, preprocess_data


@pytest.fixture
def sample_raw_data() -> dict[str, pd.DataFrame]:
    """Return a minimal valid in-memory dataset dictionary matching the organiser schema."""
    daily_sales_inventory = pd.DataFrame(
        {
            "date": ["2026-06-01", "2026-06-02", "2026-06-03"],
            "store_id": ["STR-001", "STR-001", "STR-001"],
            "sku_id": ["SKU-001", "SKU-001", "SKU-002"],
            "units_sold": [3, 0, 1],
            "on_hand_eod": [10.0, np.nan, 5.0],
            "on_promo": [0, 0, 1],
        }
    )
    sku_master = pd.DataFrame(
        {
            "sku_id": ["SKU-001", "SKU-002"],
            "sku_name": ["Sample Item A", "Sample Item B"],
            "unit_price_inr": [120.0, 250.5],
        }
    )
    store_master = pd.DataFrame(
        {
            "store_id": ["STR-001"],
            "store_name": ["Sample Store"],
            "opening_date": ["2022-03-21"],
        }
    )
    promotion_calendar = pd.DataFrame(
        {
            "promo_id": ["PRM-001"],
            "promo_name": ["Weekend Deal"],
            "start_date": ["2026-06-01"],
            "end_date": ["2026-06-05"],
        }
    )
    holiday_calendar = pd.DataFrame(
        {
            "date": ["2026-01-26"],
            "holiday_name": ["Republic Day"],
        }
    )
    return {
        "daily_sales_inventory": daily_sales_inventory,
        "sku_master": sku_master,
        "store_master": store_master,
        "promotion_calendar": promotion_calendar,
        "holiday_calendar": holiday_calendar,
    }


def test_load_raw_data_missing_directory_raises(tmp_path: Path) -> None:
    """load_raw_data raises FileNotFoundError when source_path does not exist."""
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        load_raw_data(missing_dir)


def test_load_raw_data_file_path_raises(tmp_path: Path) -> None:
    """load_raw_data raises NotADirectoryError when source_path is a file."""
    file_path = tmp_path / "not_a_directory.txt"
    file_path.write_text("placeholder", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        load_raw_data(file_path)


def test_preprocess_data_missing_dataset_key_raises(
    sample_raw_data: dict[str, pd.DataFrame],
) -> None:
    """preprocess_data raises KeyError when any required dataset key is missing."""
    incomplete = {k: v for k, v in sample_raw_data.items() if k != "holiday_calendar"}
    with pytest.raises(KeyError, match="holiday_calendar"):
        preprocess_data(incomplete)


def test_preprocess_data_missing_required_column_raises(
    sample_raw_data: dict[str, pd.DataFrame],
) -> None:
    """preprocess_data raises ValueError when a required column is missing."""
    sample_raw_data["sku_master"] = sample_raw_data["sku_master"].drop(
        columns=["unit_price_inr"]
    )
    with pytest.raises(ValueError, match="unit_price_inr"):
        preprocess_data(sample_raw_data)


def test_preprocess_data_converts_date_columns(
    sample_raw_data: dict[str, pd.DataFrame],
) -> None:
    """All configured date columns are converted to pandas datetime64 dtypes."""
    processed = preprocess_data(sample_raw_data)

    assert pd.api.types.is_datetime64_any_dtype(
        processed["daily_sales_inventory"]["date"]
    )
    assert pd.api.types.is_datetime64_any_dtype(
        processed["store_master"]["opening_date"]
    )
    assert pd.api.types.is_datetime64_any_dtype(
        processed["promotion_calendar"]["start_date"]
    )
    assert pd.api.types.is_datetime64_any_dtype(
        processed["promotion_calendar"]["end_date"]
    )
    assert pd.api.types.is_datetime64_any_dtype(processed["holiday_calendar"]["date"])


@pytest.mark.parametrize(
    ("dataset_key", "column_name", "bad_value"),
    [
        ("daily_sales_inventory", "units_sold", "invalid_qty"),
        ("daily_sales_inventory", "on_hand_eod", "invalid_stock"),
        ("sku_master", "unit_price_inr", "not_a_price"),
        ("sku_master", "unit_price_inr", -10.0),
    ],
)
def test_preprocess_data_validates_numeric_fields(
    sample_raw_data: dict[str, pd.DataFrame],
    dataset_key: str,
    column_name: str,
    bad_value: object,
) -> None:
    """Invalid numeric sales, inventory, or negative SKU price values raise ValueError."""
    df = sample_raw_data[dataset_key].copy()
    df[column_name] = df[column_name].astype(object)
    df.iloc[0, df.columns.get_loc(column_name)] = bad_value
    sample_raw_data[dataset_key] = df

    with pytest.raises(ValueError, match=column_name):
        preprocess_data(sample_raw_data)


def test_preprocess_data_preserves_missing_inventory_and_rows(
    sample_raw_data: dict[str, pd.DataFrame],
) -> None:
    """Missing on_hand_eod remains NaN (not 0) and rows with missing values are kept."""
    original_row_count = len(sample_raw_data["daily_sales_inventory"])
    processed = preprocess_data(sample_raw_data)
    sales_inv = processed["daily_sales_inventory"]

    assert len(sales_inv) == original_row_count
    assert pd.isna(sales_inv.loc[1, "on_hand_eod"])
    assert sales_inv.loc[1, "on_hand_eod"] != 0


def test_preprocess_data_does_not_mutate_inputs(
    sample_raw_data: dict[str, pd.DataFrame],
) -> None:
    """preprocess_data copies inputs and leaves original DataFrames untouched."""
    raw_snapshots = {k: v.copy(deep=True) for k, v in sample_raw_data.items()}

    _ = preprocess_data(sample_raw_data)

    for key, original_df in raw_snapshots.items():
        pd.testing.assert_frame_equal(sample_raw_data[key], original_df)
