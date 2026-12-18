"""Benchmark script for src/demand_estimation/estimator.py on ~100k representative rows."""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.demand_estimation.estimator import estimate_demand  # noqa: E402

DATASET_REL_PATH = Path(
    "data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data/daily_sales_inventory.parquet"
)
TARGET_ROWS = 500_000
MAX_STORES = 25
LOOKBACK_WINDOW_DAYS = 28


def select_representative_sample(
    df: pd.DataFrame,
    target_rows: int = TARGET_ROWS,
    max_stores: int = MAX_STORES,
) -> pd.DataFrame:
    """Select ~target_rows across multiple stores and SKUs while preserving full date coverage.

    Selecting complete (store_id, sku_id) time series rather than a head slice
    ensures every sampled pair retains its full chronological history.
    """
    stores = sorted(df["store_id"].dropna().unique())[:max_stores]
    subset = df[df["store_id"].isin(stores)]

    pair_counts = (
        subset.groupby(["sku_id", "store_id"], sort=True, observed=True)
        .size()
        .reset_index(name="n_rows")
    )
    pair_counts["cum_rows"] = pair_counts["n_rows"].cumsum()

    cutoff_idx = pair_counts.index[pair_counts["cum_rows"] >= target_rows]
    if len(cutoff_idx) > 0:
        selected_pairs = pair_counts.loc[: cutoff_idx[0], ["store_id", "sku_id"]]
    else:
        selected_pairs = pair_counts[["store_id", "sku_id"]]

    sample = subset.merge(selected_pairs, on=["store_id", "sku_id"], how="inner")
    return sample.sort_values(["date", "store_id", "sku_id"], kind="mergesort").reset_index(
        drop=True
    )


def main() -> None:
    """Load the project Parquet dataset, sample ~100k rows, and benchmark estimate_demand."""
    dataset_path = PROJECT_ROOT / DATASET_REL_PATH
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset not found at: {dataset_path}")

    df = pd.read_parquet(dataset_path)
    sample_df = select_representative_sample(df)

    input_rows = len(sample_df)
    unique_stores = int(sample_df["store_id"].nunique())
    unique_skus = int(sample_df["sku_id"].nunique())

    tracemalloc.start()
    start_time = time.perf_counter()
    result_df = estimate_demand(sample_df, lookback_window_days=LOOKBACK_WINDOW_DAYS)
    elapsed_sec = time.perf_counter() - start_time
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    output_rows = len(result_df)
    non_null_expected = int(result_df["expected_demand"].notna().sum())
    non_null_std = int(result_df["demand_std"].notna().sum())

    print("=== Demand Estimator Benchmark ===")
    print(f"Dataset path          : {DATASET_REL_PATH}")
    print(f"Input rows            : {input_rows:,}")
    print(f"Unique stores         : {unique_stores:,}")
    print(f"Unique SKUs           : {unique_skus:,}")
    print(f"Execution time (s)    : {elapsed_sec:.3f}")
    print(f"Peak traced memory    : {peak_bytes / (1024 * 1024):.2f} MiB")
    print(f"Output rows           : {output_rows:,}")
    print(f"Non-null expected_demand: {non_null_expected:,}")
    print(f"Non-null demand_std   : {non_null_std:,}")


if __name__ == "__main__":
    main()
