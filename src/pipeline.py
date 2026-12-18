"""End-to-end RT-01 Phantom Stock-Out Detector pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_processing.loader import load_raw_data, preprocess_data
from src.demand_estimation.estimator import (
    PROMO_COLUMN_CANDIDATES,
    estimate_frozen_pre_streak_demand,
)
from src.detection.phantom_detector import detect_phantom_stockouts
from src.ranking.ranker import rank_phantom_stockouts

DEMAND_LOOKBACK_DAYS = 28
MIN_HISTORY_DAYS = 7
MIN_STREAK_DAYS = 5
CROSS_STORE_WINDOW_DAYS = 3
CROSS_STORE_ZERO_THRESHOLD = 0.90
SUBMISSION_COLUMNS: list[str] = [
    "date",
    "store_id",
    "sku_id",
    "rank",
    "confidence",
    "reason",
]


def _parse_window_bound(value: str | pd.Timestamp, name: str) -> pd.Timestamp:
    """Parse and validate a pipeline date boundary."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a valid date string or Timestamp.")
    try:
        ts = pd.to_datetime(value, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {name} value: {value!r}") from exc
    if pd.isna(ts):
        raise ValueError(f"{name} must not be missing (NaT).")
    return pd.Timestamp(ts).normalize()


def run_detection_pipeline(
    data_dir: str | Path,
    start_date: str | pd.Timestamp,
    end_date: str | pd.Timestamp,
    output_path: str | Path | None = None,
    top_n: int = 20,
) -> pd.DataFrame:
    """Execute the end-to-end RT-01 phantom stock-out detection pipeline.

    Parameters
    ----------
    data_dir:
        Directory containing the five permitted organiser datasets
        (``daily_sales_inventory.parquet``, ``sku_master.csv``,
        ``store_master.csv``, ``promotion_calendar.csv``,
        ``holiday_calendar.csv``). Hidden test labels and ``dev_truth.csv``
        are never loaded.
    start_date:
        Inclusive start date of the prediction/alert window.
    end_date:
        Inclusive end date of the prediction/alert window.
    output_path:
        Optional CSV file path to write the final submission DataFrame.
    top_n:
        Maximum number of recommendations per ``(date, store_id)``.
        Defaults to 20.

    Returns
    -------
    pd.DataFrame
        Submission DataFrame with columns ``date`` (``YYYY-MM-DD`` string),
        ``store_id``, ``sku_id``, ``rank``, ``confidence``, and ``reason``.
    """
    start_ts = _parse_window_bound(start_date, "start_date")
    end_ts = _parse_window_bound(end_date, "end_date")
    if start_ts > end_ts:
        raise ValueError(
            f"start_date ({start_ts.strftime('%Y-%m-%d')}) must not be after "
            f"end_date ({end_ts.strftime('%Y-%m-%d')})."
        )

    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError(f"top_n must be an integer, got {type(top_n).__name__}.")
    if top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}.")

    raw_data = load_raw_data(data_dir)
    clean_data = preprocess_data(raw_data)

    # Preserve complete sales/inventory history up to end_ts so streaks crossing
    # start_date stay intact without touching any post-window dates.
    sales_inventory_full = clean_data["daily_sales_inventory"]
    sales_to_end = sales_inventory_full.loc[
        sales_inventory_full["date"] <= end_ts
    ].copy()

    # Estimate frozen pre-streak overall demand (>= 7 valid historical days before S),
    # including inline promotion indicators if present.
    demand_cols = ["date", "store_id", "sku_id", "units_sold"]
    for promo_col in PROMO_COLUMN_CANDIDATES:
        if promo_col in sales_to_end.columns:
            demand_cols.append(promo_col)
            break

    demand_estimates = estimate_frozen_pre_streak_demand(
        sales_to_end[demand_cols],
        lookback_window_days=DEMAND_LOOKBACK_DAYS,
        min_history_days=MIN_HISTORY_DAYS,
    )

    # Run D-1 phantom detection with min_streak=5 and 3-day rolling cross-store
    # 90% downweighting, then filter to [start_ts, end_ts].
    candidates_all = detect_phantom_stockouts(
        sales_to_end,
        demand_estimates,
        min_streak=MIN_STREAK_DAYS,
        cross_store_window_days=CROSS_STORE_WINDOW_DAYS,
        cross_store_zero_threshold=CROSS_STORE_ZERO_THRESHOLD,
    )
    in_alert_window = (candidates_all["date"] >= start_ts) & (
        candidates_all["date"] <= end_ts
    )
    window_candidates = candidates_all.loc[in_alert_window].copy()

    ranked = rank_phantom_stockouts(
        window_candidates,
        clean_data["sku_master"],
        top_n=top_n,
        ranking_mode="raw_stat",
    )

    if ranked.empty:
        submission = pd.DataFrame(columns=SUBMISSION_COLUMNS)
    else:
        submission = pd.DataFrame(
            {
                "date": ranked["date"].dt.strftime("%Y-%m-%d"),
                "store_id": ranked["store_id"],
                "sku_id": ranked["sku_id"],
                "rank": ranked["rank"],
                "confidence": ranked["confidence"].round(4),
                "reason": ranked["reason"],
            }
        )[SUBMISSION_COLUMNS].reset_index(drop=True)

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(out_file, index=False)

    return submission
