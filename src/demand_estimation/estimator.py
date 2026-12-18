"""Historical demand estimation for RT-01 Phantom Stock-Out Detector."""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = ("date", "store_id", "sku_id", "units_sold")
PROMO_COLUMN_CANDIDATES: tuple[str, ...] = ("on_promo", "is_promo", "promo_flag")
OUTPUT_COLUMNS: list[str] = [
    "date",
    "store_id",
    "sku_id",
    "expected_demand",
    "demand_std",
    "history_days",
]


def _find_promo_column(df: pd.DataFrame) -> str | None:
    """Return the first recognized promotion indicator column if present."""
    for col in PROMO_COLUMN_CANDIDATES:
        if col in df.columns:
            return col
    return None


def _parse_promo_indicator(series: pd.Series, col_name: str) -> pd.Series:
    """Validate and normalize a promotion indicator column to boolean.

    Supports boolean values, numeric 0/1 indicators, and string values
    ``"true"``, ``"false"``, ``"1"``, and ``"0"`` (case-insensitive). Missing
    values are treated as non-promotion (``False``). Unrecognized non-null
    values raise a descriptive ``ValueError``.
    """
    if pd.api.types.is_bool_dtype(series):
        return series.eq(True)

    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        if not non_null.isin([0, 1]).all():
            raise ValueError(
                f"sales_history promotion column '{col_name}' contains invalid numeric "
                "values; expected 0 or 1."
            )
        return series.eq(1)

    valid_map: dict[object, bool] = {
        True: True,
        False: False,
        1: True,
        0: False,
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }
    resolved_map: dict[object, bool] = {}
    for val in series.dropna().unique():
        key = val.strip().lower() if isinstance(val, str) else val
        if key not in valid_map:
            raise ValueError(
                f"sales_history promotion column '{col_name}' contains unrecognized "
                f"value {val!r}; expected boolean, 0/1, or 'true'/'false'/'1'/'0'."
            )
        resolved_map[val] = valid_map[key]

    return series.astype(object).map(resolved_map).eq(True)


def estimate_demand(
    sales_history: pd.DataFrame,
    lookback_window_days: int = 28,
) -> pd.DataFrame:
    """Estimate expected daily demand per store-SKU from preceding calendar days.

    Parameters
    ----------
    sales_history:
        DataFrame containing at least ``date``, ``store_id``, ``sku_id``, and
        ``units_sold``, with at most one row per ``(store_id, sku_id, date)``.
        If an inline promotion indicator column (``on_promo``, ``is_promo``,
        or ``promo_flag``) is present, promotional days are excluded from
        normal-demand estimation. Integration of the separate organiser
        ``promotion_calendar`` dataset is a separate preprocessing
        responsibility and is not assumed or performed here.
    lookback_window_days:
        Width of the strictly preceding calendar-day lookback window
        ``[date - lookback_window_days, date)`` used to compute baseline demand
        statistics. Defaults to 28.

    Returns
    -------
    pd.DataFrame
        DataFrame aligned to ``sales_history`` with columns ``date``,
        ``store_id``, ``sku_id``, ``expected_demand``, ``demand_std``, and
        ``history_days``. Here ``history_days`` always represents the total
        number of valid, non-promotion sales observations in the overall
        calendar lookback window (it is not the weekday-specific observation
        count). Rows with zero usable historical observations return ``NaN``
        for ``expected_demand`` and ``demand_std``, and ``0`` for
        ``history_days``.
    """
    if not isinstance(sales_history, pd.DataFrame):
        raise TypeError(
            f"Expected sales_history to be a pandas DataFrame, got {type(sales_history).__name__}."
        )
    if isinstance(lookback_window_days, bool) or not isinstance(lookback_window_days, int):
        raise TypeError(
            f"lookback_window_days must be an integer, got {type(lookback_window_days).__name__}."
        )
    if lookback_window_days < 1:
        raise ValueError(
            f"lookback_window_days must be at least 1, got {lookback_window_days}."
        )

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in sales_history.columns]
    if missing_cols:
        raise ValueError(
            f"sales_history is missing required column(s): {', '.join(missing_cols)}"
        )

    if sales_history.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    promo_col = _find_promo_column(sales_history)
    selected_cols = list(REQUIRED_COLUMNS) + ([promo_col] if promo_col else [])

    # Work on a copy of only required columns so the caller's DataFrame is never mutated.
    work = sales_history[selected_cols].copy()
    work["_orig_order"] = np.arange(len(work), dtype=np.int64)

    for id_col in ("store_id", "sku_id"):
        if work[id_col].isna().any():
            raise ValueError(
                f"sales_history column '{id_col}' contains missing values."
            )

    if not pd.api.types.is_datetime64_any_dtype(work["date"]):
        try:
            work["date"] = pd.to_datetime(work["date"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError("sales_history contains invalid values in 'date'.") from exc

    if work["date"].isna().any():
        raise ValueError("sales_history column 'date' contains missing (NaT) values.")

    if work.duplicated(subset=["store_id", "sku_id", "date"]).any():
        raise ValueError(
            "sales_history contains duplicate (store_id, sku_id, date) rows; "
            "aggregate or deduplicate before calling estimate_demand."
        )

    if pd.api.types.is_bool_dtype(work["units_sold"]):
        raise ValueError("sales_history column 'units_sold' must be numeric, got boolean.")

    if not pd.api.types.is_numeric_dtype(work["units_sold"]):
        non_null = work["units_sold"].notna()
        converted = pd.to_numeric(work["units_sold"], errors="coerce")
        if (non_null & converted.isna()).any():
            raise ValueError("sales_history column 'units_sold' contains non-numeric values.")
        work["units_sold"] = converted

    valid_sales = work["units_sold"].dropna()
    if not np.isfinite(valid_sales.to_numpy(dtype=np.float64)).all():
        raise ValueError("sales_history column 'units_sold' contains infinite values.")

    # Preserve missing sales as NaN (never fill with 0). Exclude promotion days from
    # historical normal-demand observations by masking them to NaN as well.
    obs_sales = work["units_sold"].astype(np.float64)
    if promo_col is not None:
        is_promo = _parse_promo_indicator(work[promo_col], promo_col)
        obs_sales = obs_sales.where(~is_promo, np.nan)
    work["_obs_sales"] = obs_sales

    # Sort chronologically within each (store_id, sku_id).
    # NO-LOOK-AHEAD & CALENDAR-DAY RULE:
    # Using a time-based rolling window of f"{lookback_window_days}D" with closed="left"
    # evaluates [date - lookback_window_days, date) for each target date. Because the
    # right endpoint is open (closed="left"), observations on the target date itself and
    # any future dates are strictly excluded, and calendar gaps are respected.
    work = work.sort_values(["store_id", "sku_id", "date"], kind="mergesort").reset_index(
        drop=True
    )
    window_spec = f"{lookback_window_days}D"

    overall_rolled = work.groupby(
        ["store_id", "sku_id"], sort=False, observed=True
    ).rolling(
        window_spec, on="date", closed="left"
    )["_obs_sales"]

    overall_count = overall_rolled.count().fillna(0).to_numpy(dtype=np.int64)
    overall_mean = overall_rolled.mean().to_numpy(dtype=np.float64)
    overall_std = overall_rolled.std(ddof=1).to_numpy(dtype=np.float64)

    # Weekday-specific estimation within the same calendar-day lookback horizon.
    # NO-LOOK-AHEAD RULE:
    # Sorting by (store_id, sku_id, weekday, date) and rolling with closed="left"
    # restricts each weekday estimate to strictly preceding occurrences of that same
    # weekday within [date - lookback_window_days, date).
    work["_weekday"] = work["date"].dt.day_of_week
    work["_sorted_pos"] = np.arange(len(work), dtype=np.int64)
    weekday_window_capacity = max(1, lookback_window_days // 7)
    min_weekday_obs = min(3, weekday_window_capacity)

    wd_work = work[
        ["store_id", "sku_id", "_weekday", "date", "_obs_sales", "_sorted_pos"]
    ].sort_values(["store_id", "sku_id", "_weekday", "date"], kind="mergesort")

    wd_rolled = wd_work.groupby(
        ["store_id", "sku_id", "_weekday"], sort=False, observed=True
    ).rolling(window_spec, on="date", closed="left")["_obs_sales"]

    wd_pos = wd_work["_sorted_pos"].to_numpy()
    n_rows = len(work)
    wd_count = np.zeros(n_rows, dtype=np.int64)
    wd_mean = np.full(n_rows, np.nan, dtype=np.float64)
    wd_std = np.full(n_rows, np.nan, dtype=np.float64)

    wd_count[wd_pos] = wd_rolled.count().fillna(0).to_numpy(dtype=np.int64)
    wd_mean[wd_pos] = wd_rolled.mean().to_numpy(dtype=np.float64)
    wd_std[wd_pos] = wd_rolled.std(ddof=1).to_numpy(dtype=np.float64)

    # Fall back to overall historical estimate when weekday history is insufficient,
    # and fall back to overall_std if weekday std is NaN while overall_std is valid.
    use_weekday = wd_count >= min_weekday_obs
    expected_demand = np.where(use_weekday, wd_mean, overall_mean)
    demand_std = np.where(use_weekday & np.isfinite(wd_std), wd_std, overall_std)

    # Keep NaN when no usable historical observations exist (do not replace with 0.0),
    # while still preventing negative demand estimates on valid observations.
    expected_demand = np.where(
        np.isfinite(expected_demand), np.maximum(expected_demand, 0.0), np.nan
    )
    demand_std = np.where(
        np.isfinite(demand_std), np.maximum(demand_std, 0.0), np.nan
    )

    result = pd.DataFrame(
        {
            "date": work["date"],
            "store_id": work["store_id"],
            "sku_id": work["sku_id"],
            "expected_demand": expected_demand,
            "demand_std": demand_std,
            "history_days": overall_count,
            "_orig_order": work["_orig_order"],
        }
    )

    result = result.sort_values("_orig_order", kind="mergesort").drop(columns=["_orig_order"])
    return result.reset_index(drop=True)


def estimate_frozen_pre_streak_demand(
    sales_history: pd.DataFrame,
    lookback_window_days: int = 28,
    min_history_days: int = 7,
) -> pd.DataFrame:
    """Estimate overall demand frozen from [S - lookback_window_days, S) before each zero-sales streak.

    Matches the winning R5 demand configuration:
      - Uses overall historical mean and std (no weekday split) over the
        strictly preceding calendar window ``[date - lookback_window_days, date)``.
      - Requires at least ``min_history_days`` valid non-promotion observations at
        the streak start ``S`` (otherwise ``expected_demand`` and ``demand_std``
        are ``NaN``).
      - Freezes the pre-streak estimate at ``S`` throughout an uninterrupted
        zero-sales streak ending at ``D - 1``.
    """
    if not isinstance(sales_history, pd.DataFrame):
        raise TypeError(
            f"Expected sales_history to be a pandas DataFrame, got {type(sales_history).__name__}."
        )
    if isinstance(lookback_window_days, bool) or not isinstance(lookback_window_days, int):
        raise TypeError(
            f"lookback_window_days must be an integer, got {type(lookback_window_days).__name__}."
        )
    if lookback_window_days < 1:
        raise ValueError(
            f"lookback_window_days must be at least 1, got {lookback_window_days}."
        )
    if isinstance(min_history_days, bool) or not isinstance(min_history_days, int):
        raise TypeError(
            f"min_history_days must be an integer, got {type(min_history_days).__name__}."
        )
    if min_history_days < 1:
        raise ValueError(
            f"min_history_days must be at least 1, got {min_history_days}."
        )

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in sales_history.columns]
    if missing_cols:
        raise ValueError(
            f"sales_history is missing required column(s): {', '.join(missing_cols)}"
        )

    if sales_history.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    promo_col = _find_promo_column(sales_history)
    selected_cols = list(REQUIRED_COLUMNS) + ([promo_col] if promo_col else [])
    work = sales_history[selected_cols].copy()
    work["_orig_order"] = np.arange(len(work), dtype=np.int64)

    for id_col in ("store_id", "sku_id"):
        if work[id_col].isna().any():
            raise ValueError(f"sales_history column '{id_col}' contains missing values.")

    if not pd.api.types.is_datetime64_any_dtype(work["date"]):
        try:
            work["date"] = pd.to_datetime(work["date"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError("sales_history contains invalid values in 'date'.") from exc

    if work["date"].isna().any():
        raise ValueError("sales_history column 'date' contains missing (NaT) values.")

    if work.duplicated(subset=["store_id", "sku_id", "date"]).any():
        raise ValueError(
            "sales_history contains duplicate (store_id, sku_id, date) rows; "
            "aggregate or deduplicate before calling estimate_frozen_pre_streak_demand."
        )

    if pd.api.types.is_bool_dtype(work["units_sold"]):
        raise ValueError("sales_history column 'units_sold' must be numeric, got boolean.")

    if not pd.api.types.is_numeric_dtype(work["units_sold"]):
        non_null = work["units_sold"].notna()
        converted = pd.to_numeric(work["units_sold"], errors="coerce")
        if (non_null & converted.isna()).any():
            raise ValueError("sales_history column 'units_sold' contains non-numeric values.")
        work["units_sold"] = converted

    valid_sales = work["units_sold"].dropna()
    if not np.isfinite(valid_sales.to_numpy(dtype=np.float64)).all():
        raise ValueError("sales_history column 'units_sold' contains infinite values.")

    obs_sales = work["units_sold"].astype(np.float64)
    if promo_col is not None:
        is_promo = _parse_promo_indicator(work[promo_col], promo_col)
        obs_sales = obs_sales.where(~is_promo, np.nan)
    work["_obs_sales"] = obs_sales

    work = work.sort_values(["store_id", "sku_id", "date"], kind="mergesort").reset_index(
        drop=True
    )
    rolled = work.groupby(["store_id", "sku_id"], sort=False, observed=True).rolling(
        f"{lookback_window_days}D", on="date", closed="left"
    )["_obs_sales"]

    overall_count = rolled.count().fillna(0).to_numpy(dtype=np.int64)
    overall_mean = rolled.mean().to_numpy(dtype=np.float64)
    overall_std = rolled.std(ddof=1).to_numpy(dtype=np.float64)

    overall_mean = np.where(
        (overall_count >= min_history_days) & np.isfinite(overall_mean),
        np.maximum(overall_mean, 0.0),
        np.nan,
    )
    overall_std = np.where(
        (overall_count >= min_history_days) & np.isfinite(overall_std),
        np.maximum(overall_std, 0.0),
        np.nan,
    )

    # Compute D-1 prior zero-sales streak to locate streak start S = idx - prior_streak.
    grouped_keys = [work["store_id"], work["sku_id"]]
    is_zero = work["units_sold"].notna() & (work["units_sold"] == 0.0)
    reset_id = (~is_zero).groupby(grouped_keys, sort=False, observed=True).cumsum()
    eod_streak = (
        is_zero.astype(np.int64)
        .groupby([work["store_id"], work["sku_id"], reset_id], sort=False, observed=True)
        .cumsum()
    )
    prev_date = work["date"].groupby(grouped_keys, sort=False, observed=True).shift(1)
    is_exact_prev = prev_date == (work["date"] - pd.Timedelta(days=1))
    prior_streak = (
        eod_streak.groupby(grouped_keys, sort=False, observed=True)
        .shift(1)
        .where(is_exact_prev, 0)
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )

    idx = np.arange(len(work), dtype=np.int64)
    streak_start_idx = np.clip(idx - prior_streak, 0, len(work) - 1)
    same_pair = (
        work["store_id"].to_numpy() == work["store_id"].to_numpy()[streak_start_idx]
    ) & (
        work["sku_id"].to_numpy() == work["sku_id"].to_numpy()[streak_start_idx]
    )
    use_frozen = (prior_streak >= 1) & same_pair

    frozen_mean = np.where(use_frozen, overall_mean[streak_start_idx], overall_mean)
    frozen_std = np.where(use_frozen, overall_std[streak_start_idx], overall_std)
    frozen_hist = np.where(use_frozen, overall_count[streak_start_idx], overall_count)

    result = pd.DataFrame(
        {
            "date": work["date"],
            "store_id": work["store_id"],
            "sku_id": work["sku_id"],
            "expected_demand": frozen_mean,
            "demand_std": frozen_std,
            "history_days": frozen_hist,
            "_orig_order": work["_orig_order"],
        }
    )
    result = result.sort_values("_orig_order", kind="mergesort").drop(columns=["_orig_order"])
    return result.reset_index(drop=True)
