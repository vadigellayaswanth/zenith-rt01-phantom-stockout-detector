"""Adaptive phantom stock-out detection engine for RT-01."""

from __future__ import annotations

import numpy as np
import pandas as pd

SALES_INVENTORY_COLUMNS: tuple[str, ...] = (
    "date",
    "store_id",
    "sku_id",
    "units_sold",
    "on_hand_eod",
)
DEMAND_COLUMNS: tuple[str, ...] = (
    "date",
    "store_id",
    "sku_id",
    "expected_demand",
    "demand_std",
)
OUTPUT_COLUMNS: list[str] = [
    "date",
    "store_id",
    "sku_id",
    "zero_sales_streak",
    "expected_demand",
    "demand_std",
    "on_hand_eod",
    "raw_stat",
    "suspicion_score",
    "detection_reason",
]


def _validate_dataframe_columns(
    df: pd.DataFrame,
    name: str,
    required_columns: tuple[str, ...],
) -> None:
    """Validate that ``df`` is a DataFrame containing all ``required_columns``."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"Expected {name} to be a pandas DataFrame, got {type(df).__name__}."
        )
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"{name} is missing required column(s): {', '.join(missing)}"
        )


def _validate_and_coerce_numeric(
    series: pd.Series,
    df_name: str,
    col_name: str,
) -> pd.Series:
    """Validate a numeric column (preserving NaN) and reject booleans/infinities."""
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(
            f"{df_name} column '{col_name}' must be numeric, got boolean."
        )
    if not pd.api.types.is_numeric_dtype(series):
        non_null = series.notna()
        converted = pd.to_numeric(series, errors="coerce")
        if (non_null & converted.isna()).any():
            raise ValueError(
                f"{df_name} column '{col_name}' contains non-numeric values."
            )
        series = converted

    valid = series.dropna()
    if not np.isfinite(valid.to_numpy(dtype=np.float64)).all():
        raise ValueError(
            f"{df_name} column '{col_name}' contains infinite values."
        )
    return series.astype(np.float64)


def _prepare_keys(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Validate identifier and date columns on a working copy."""
    for id_col in ("store_id", "sku_id"):
        if df[id_col].isna().any():
            raise ValueError(f"{name} column '{id_col}' contains missing values.")

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        try:
            df["date"] = pd.to_datetime(df["date"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name} contains invalid values in 'date'.") from exc

    if df["date"].isna().any():
        raise ValueError(f"{name} column 'date' contains missing (NaT) values.")

    if df.duplicated(subset=["store_id", "sku_id", "date"]).any():
        raise ValueError(
            f"{name} contains duplicate (store_id, sku_id, date) rows."
        )
    return df


def _compute_rolling_cross_store_zero_share(
    work: pd.DataFrame,
    window_days: int,
) -> np.ndarray:
    """Compute rolling [D - window_days, D) cross-store zero-sales share per SKU.

    Uses ``closed='left'`` so alert date D strictly uses observations through D-1.
    """
    cs_work = work[["date", "sku_id", "units_sold"]].copy()
    cs_work["_active"] = cs_work["units_sold"].notna().astype(np.int64)
    cs_work["_zero"] = (
        cs_work["units_sold"].notna() & (cs_work["units_sold"] == 0.0)
    ).astype(np.int64)
    agg = (
        cs_work.groupby(["sku_id", "date"], sort=False, observed=True)[
            ["_active", "_zero"]
        ]
        .sum()
        .reset_index()
        .sort_values(["sku_id", "date"], kind="mergesort")
        .reset_index(drop=True)
    )
    rolled = (
        agg.groupby("sku_id", sort=False, observed=True)
        .rolling(f"{window_days}D", on="date", closed="left")[["_active", "_zero"]]
        .sum()
    )
    active_sum = rolled["_active"].fillna(0.0).to_numpy(dtype=np.float64)
    zero_sum = rolled["_zero"].fillna(0.0).to_numpy(dtype=np.float64)
    share = np.full(len(active_sum), np.nan, dtype=float)
    np.divide(zero_sum, active_sum, out=share, where=active_sum > 0.0)
    agg["_xshare"] = share

    mapped = work[["date", "sku_id"]].merge(
        agg[["date", "sku_id", "_xshare"]],
        on=["date", "sku_id"],
        how="left",
        sort=False,
    )
    return mapped["_xshare"].to_numpy(dtype=np.float64)


def detect_phantom_stockouts(
    sales_inventory: pd.DataFrame,
    demand_estimates: pd.DataFrame | None = None,
    *,
    min_streak: int = 1,
    cross_store_window_days: int | None = None,
    cross_store_zero_threshold: float = 0.90,
) -> pd.DataFrame:
    """Detect potential phantom stock-outs using strict D-1 no-look-ahead scoring.

    For an alert on date ``D``, only sales and end-of-day inventory through
    ``D - 1`` are used (never sales or inventory from ``D`` itself):
      1. Zero-sales streaks are computed through each source date, then shifted
         onto the next calendar day ``D`` along with ``on_hand_eod`` from ``D - 1``.
      2. A strict one-calendar-day match is enforced: if the ``D - 1`` row is
         missing for a store-SKU, ``zero_sales_streak`` is ``0`` and
         ``on_hand_eod`` is ``NaN`` (``D - 2`` or older data is never substituted).
      3. ``expected_demand`` and ``demand_std`` remain aligned to alert date ``D``
         (already estimated from history strictly before ``D``).

    A store-SKU-date record receives a positive ``suspicion_score`` in ``[0, 1)``
    only when:
      - ``on_hand_eod`` (as of ``D - 1``) is strictly positive (non-null and ``> 0``),
      - ``zero_sales_streak`` (through ``D - 1``) is ``>= 1``, and
      - ``expected_demand`` (for ``D``) is strictly positive and finite.

    Suspicion adapts to product velocity and demand variability:
      - Higher ``expected_demand`` accumulates expected missed sales faster, so
        fast-moving SKUs become suspicious after shorter streaks than slow movers.
      - Higher ``demand_std`` (relative to a Poisson baseline ``sqrt(expected_demand)``)
        tempers the surprise score for intermittent or erratic SKUs.

    Parameters
    ----------
    sales_inventory:
        DataFrame with ``date``, ``store_id``, ``sku_id``, ``units_sold``, and
        ``on_hand_eod``. If ``demand_estimates`` is ``None``, it must also
        contain ``expected_demand`` and ``demand_std``.
    demand_estimates:
        Optional DataFrame produced by ``estimate_demand()`` containing
        ``date``, ``store_id``, ``sku_id``, ``expected_demand``, and
        ``demand_std``.

    Returns
    -------
    pd.DataFrame
        DataFrame aligned to ``sales_inventory`` with columns: ``date`` (alert
        date ``D``), ``store_id``, ``sku_id``, ``zero_sales_streak`` (through
        ``D - 1``), ``expected_demand``, ``demand_std``, ``on_hand_eod``
        (as of ``D - 1``), ``suspicion_score``, and ``detection_reason``.
    """
    if isinstance(min_streak, bool) or not isinstance(min_streak, int) or min_streak < 1:
        raise ValueError(f"min_streak must be an integer >= 1, got {min_streak!r}.")
    if cross_store_window_days is not None:
        if (
            isinstance(cross_store_window_days, bool)
            or not isinstance(cross_store_window_days, int)
            or cross_store_window_days < 1
        ):
            raise ValueError(
                "cross_store_window_days must be an integer >= 1 or None, "
                f"got {cross_store_window_days!r}."
            )
    if not (0.0 <= float(cross_store_zero_threshold) <= 1.0):
        raise ValueError(
            "cross_store_zero_threshold must be within [0.0, 1.0], "
            f"got {cross_store_zero_threshold!r}."
        )

    _validate_dataframe_columns(
        sales_inventory, "sales_inventory", SALES_INVENTORY_COLUMNS
    )
    if demand_estimates is None:
        _validate_dataframe_columns(
            sales_inventory,
            "sales_inventory",
            ("expected_demand", "demand_std"),
        )
        if sales_inventory.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)
        work = sales_inventory[
            [
                "date",
                "store_id",
                "sku_id",
                "units_sold",
                "on_hand_eod",
                "expected_demand",
                "demand_std",
            ]
        ].copy()
        work = _prepare_keys(work, "sales_inventory")
    else:
        _validate_dataframe_columns(
            demand_estimates, "demand_estimates", DEMAND_COLUMNS
        )
        if sales_inventory.empty:
            return pd.DataFrame(columns=OUTPUT_COLUMNS)

        left = sales_inventory[list(SALES_INVENTORY_COLUMNS)].copy()
        left = _prepare_keys(left, "sales_inventory")
        left["_orig_order"] = np.arange(len(left), dtype=np.int64)

        right = demand_estimates[list(DEMAND_COLUMNS)].copy()
        right = _prepare_keys(right, "demand_estimates")

        work = left.merge(
            right,
            on=["date", "store_id", "sku_id"],
            how="left",
            sort=False,
        )

    if "_orig_order" not in work.columns:
        work["_orig_order"] = np.arange(len(work), dtype=np.int64)

    work["units_sold"] = _validate_and_coerce_numeric(
        work["units_sold"], "sales_inventory", "units_sold"
    )
    work["on_hand_eod"] = _validate_and_coerce_numeric(
        work["on_hand_eod"], "sales_inventory", "on_hand_eod"
    )
    work["expected_demand"] = _validate_and_coerce_numeric(
        work["expected_demand"], "demand_estimates", "expected_demand"
    )
    work["demand_std"] = _validate_and_coerce_numeric(
        work["demand_std"], "demand_estimates", "demand_std"
    )

    # Sort chronologically within each (store_id, sku_id).
    work = work.sort_values(
        ["store_id", "sku_id", "date"], kind="mergesort"
    ).reset_index(drop=True)

    # Step 1: Compute end-of-day zero-sales streaks through each source date.
    # Only strictly observed zero sales extend a streak; NaN or >0 sales reset it.
    is_zero_sale = work["units_sold"].notna() & (work["units_sold"] == 0.0)
    reset_id = (
        (~is_zero_sale)
        .groupby([work["store_id"], work["sku_id"]], sort=False, observed=True)
        .cumsum()
    )
    eod_streak = (
        is_zero_sale.astype(np.int64)
        .groupby(
            [work["store_id"], work["sku_id"], reset_id],
            sort=False,
            observed=True,
        )
        .cumsum()
    )

    # Step 2: Shift D-1 end-of-day streak and on_hand_eod onto alert date D,
    # enforcing a strict one-calendar-day match so D-2 or older is never used.
    grouped_keys = [work["store_id"], work["sku_id"]]
    prev_date = work["date"].groupby(grouped_keys, sort=False, observed=True).shift(1)
    is_exact_prev_day = prev_date == (work["date"] - pd.Timedelta(days=1))

    prior_streak = (
        eod_streak.groupby(grouped_keys, sort=False, observed=True)
        .shift(1)
        .where(is_exact_prev_day, 0)
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )
    prior_on_hand = (
        work["on_hand_eod"]
        .groupby(grouped_keys, sort=False, observed=True)
        .shift(1)
        .where(is_exact_prev_day, np.nan)
        .to_numpy(dtype=np.float64)
    )

    exp_demand = work["expected_demand"].to_numpy(dtype=np.float64)
    dem_std = work["demand_std"].to_numpy(dtype=np.float64)

    eligible = (
        np.isfinite(prior_on_hand)
        & (prior_on_hand > 0.0)
        & (prior_streak >= min_streak)
        & np.isfinite(exp_demand)
        & (exp_demand > 0.0)
    )

    # Adaptive surprise using D-1 streak and D-aligned historical demand:
    # - Numerator: expected missed sales during the streak (expected_demand * prior_streak).
    # - Denominator: overdispersion factor max(1.0, demand_std / sqrt(expected_demand)),
    #   falling back to 1.0 when demand_std is NaN (e.g., single-day history).
    safe_demand = np.where(eligible, exp_demand, 1.0)
    poisson_std = np.sqrt(safe_demand)
    effective_std = np.where(np.isfinite(dem_std), dem_std, poisson_std)
    dispersion_factor = np.maximum(1.0, effective_std / poisson_std)

    raw_stat = np.where(
        eligible,
        (exp_demand * prior_streak) / dispersion_factor,
        0.0,
    )
    if cross_store_window_days is not None:
        xshare = _compute_rolling_cross_store_zero_share(work, cross_store_window_days)
        downweight = np.where(
            np.isfinite(xshare) & (xshare >= cross_store_zero_threshold),
            np.maximum(0.0, 1.0 - xshare),
            1.0,
        )
        raw_stat = raw_stat * downweight

    suspicion_score = np.where(eligible, 1.0 - np.exp(-raw_stat), 0.0)

    # Build deterministic, explainable detection reasons referencing D-1 state.
    reasons = np.full(len(work), "No phantom stock-out signal", dtype=object)
    flagged_idx = np.flatnonzero(eligible)
    for idx in flagged_idx:
        std_val = dem_std[idx]
        std_text = f"{std_val:.2f}" if np.isfinite(std_val) else "N/A"
        reasons[idx] = (
            f"Zero sales for {int(prior_streak[idx])} consecutive day(s) through D-1 "
            f"with {prior_on_hand[idx]:g} unit(s) on hand "
            f"(expected {exp_demand[idx]:.2f}/day, std {std_text})."
        )

    result = pd.DataFrame(
        {
            "date": work["date"],
            "store_id": work["store_id"],
            "sku_id": work["sku_id"],
            "zero_sales_streak": prior_streak,
            "expected_demand": exp_demand,
            "demand_std": dem_std,
            "on_hand_eod": prior_on_hand,
            "raw_stat": raw_stat,
            "suspicion_score": suspicion_score,
            "detection_reason": reasons,
            "_orig_order": work["_orig_order"],
        }
    )
    result = result.sort_values("_orig_order", kind="mergesort").drop(
        columns=["_orig_order"]
    )
    return result.reset_index(drop=True)
