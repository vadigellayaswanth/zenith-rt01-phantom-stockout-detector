"""Data loading and preprocessing for RT-01 Phantom Stock-Out Detector."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

DATASET_FILES: dict[str, str] = {
    "daily_sales_inventory": "daily_sales_inventory.parquet",
    "sku_master": "sku_master.csv",
    "store_master": "store_master.csv",
    "promotion_calendar": "promotion_calendar.csv",
    "holiday_calendar": "holiday_calendar.csv",
}

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "daily_sales_inventory": (
        "date",
        "store_id",
        "sku_id",
        "units_sold",
        "on_hand_eod",
    ),
    "sku_master": (
        "sku_id",
        "unit_price_inr",
    ),
    "store_master": (
        "store_id",
        "opening_date",
    ),
    "promotion_calendar": (
        "promo_id",
        "start_date",
        "end_date",
    ),
    "holiday_calendar": (
        "date",
        "holiday_name",
    ),
}

DATE_COLUMNS: dict[str, tuple[str, ...]] = {
    "daily_sales_inventory": ("date",),
    "sku_master": (),
    "store_master": ("opening_date",),
    "promotion_calendar": ("start_date", "end_date"),
    "holiday_calendar": ("date",),
}

REQUIRED_NUMERIC_COLUMNS: dict[str, tuple[str, ...]] = {
    "daily_sales_inventory": ("units_sold", "on_hand_eod"),
    "sku_master": ("unit_price_inr",),
    "store_master": (),
    "promotion_calendar": (),
    "holiday_calendar": (),
}

OPTIONAL_NUMERIC_COLUMNS: dict[str, tuple[str, ...]] = {
    "daily_sales_inventory": ("on_promo",),
    "sku_master": ("unit_cost_inr", "unit_margin_inr", "case_pack"),
    "store_master": ("size_sqft",),
    "promotion_calendar": ("discount_pct",),
    "holiday_calendar": (),
}


def load_raw_data(source_path: str | Path) -> dict[str, pd.DataFrame]:
    """Load the organiser's raw Parquet and supporting CSV datasets.

    Parameters
    ----------
    source_path:
        Directory containing ``daily_sales_inventory.parquet`` and the four
        supporting CSV files (``sku_master.csv``, ``store_master.csv``,
        ``promotion_calendar.csv``, ``holiday_calendar.csv``).

    Returns
    -------
    dict[str, pd.DataFrame]
        Dictionary keyed by dataset name. Hidden test labels and
        ``dev_truth.csv`` are never loaded.
    """
    base_dir = Path(source_path)
    if not base_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {base_dir}")
    if not base_dir.is_dir():
        raise NotADirectoryError(f"Expected a directory for source_path, got: {base_dir}")

    missing_files = [
        filename
        for filename in DATASET_FILES.values()
        if not (base_dir / filename).is_file()
    ]
    if missing_files:
        missing_list = ", ".join(missing_files)
        raise FileNotFoundError(
            f"Missing required dataset file(s) in {base_dir}: {missing_list}"
        )

    raw_data: dict[str, pd.DataFrame] = {}
    for key, filename in DATASET_FILES.items():
        file_path = base_dir / filename
        if file_path.suffix.lower() == ".parquet":
            raw_data[key] = pd.read_parquet(file_path)
        else:
            raw_data[key] = pd.read_csv(file_path)

    return raw_data


def _validate_required_columns(
    df: pd.DataFrame,
    dataset_name: str,
    required_columns: tuple[str, ...],
) -> None:
    """Ensure all required columns are present in ``df``."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset '{dataset_name}' is missing required column(s): {', '.join(missing)}"
        )


def _convert_date_columns(
    df: pd.DataFrame,
    dataset_name: str,
    date_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Convert configured date columns to pandas datetime without dropping rows."""
    for col in date_columns:
        try:
            df[col] = pd.to_datetime(df[col], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"Dataset '{dataset_name}' has invalid date values in column '{col}'."
            ) from exc
    return df


def _validate_numeric_columns(
    df: pd.DataFrame,
    dataset_name: str,
    numeric_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Validate and coerce numeric columns while preserving missing values (NaN)."""
    for col in numeric_columns:
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            raise ValueError(
                f"Dataset '{dataset_name}' column '{col}' must be numeric, got boolean."
            )

        if not pd.api.types.is_numeric_dtype(series):
            non_null_mask = series.notna()
            converted = pd.to_numeric(series, errors="coerce")
            invalid_mask = non_null_mask & converted.isna()
            if invalid_mask.any():
                bad_count = int(invalid_mask.sum())
                raise ValueError(
                    f"Dataset '{dataset_name}' column '{col}' contains {bad_count} "
                    "non-numeric value(s)."
                )
            series = converted

        finite_check = series.dropna()
        if not np.isfinite(finite_check.to_numpy(dtype=np.float64)).all():
            raise ValueError(
                f"Dataset '{dataset_name}' column '{col}' contains infinite values."
            )

        df[col] = series
    return df


def preprocess_data(raw_data: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Validate schemas, parse datetimes, and validate numeric fields.

    Missing inventory values (``on_hand_eod``) are preserved as ``NaN`` and no
    rows are dropped due to missing values. Input DataFrames are copied so the
    caller's raw dictionary is not mutated.
    """
    if not isinstance(raw_data, Mapping):
        raise TypeError(
            f"Expected raw_data to be a mapping of dataset names to DataFrames, got {type(raw_data).__name__}."
        )

    missing_keys = [key for key in DATASET_FILES if key not in raw_data]
    if missing_keys:
        raise KeyError(
            f"raw_data is missing required dataset key(s): {', '.join(missing_keys)}"
        )

    processed: dict[str, pd.DataFrame] = {}
    for key in DATASET_FILES:
        df = raw_data[key]
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"Dataset '{key}' must be a pandas DataFrame, got {type(df).__name__}."
            )

        df_clean = df.copy()
        _validate_required_columns(df_clean, key, REQUIRED_COLUMNS[key])
        df_clean = _convert_date_columns(df_clean, key, DATE_COLUMNS[key])

        optional_present = tuple(
            col for col in OPTIONAL_NUMERIC_COLUMNS[key] if col in df_clean.columns
        )
        numeric_cols = REQUIRED_NUMERIC_COLUMNS[key] + optional_present
        df_clean = _validate_numeric_columns(df_clean, key, numeric_cols)

        if key == "sku_master":
            negative_prices = df_clean["unit_price_inr"].dropna() < 0
            if negative_prices.any():
                raise ValueError(
                    "Dataset 'sku_master' column 'unit_price_inr' contains negative values."
                )

        processed[key] = df_clean

    return processed
