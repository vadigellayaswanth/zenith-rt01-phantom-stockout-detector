"""Risk ranking, top-K selection, and snooze stubs for RT-01."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CANDIDATE_REQUIRED_COLUMNS: tuple[str, ...] = (
    "date",
    "store_id",
    "sku_id",
    "zero_sales_streak",
    "expected_demand",
    "demand_std",
    "on_hand_eod",
    "suspicion_score",
    "detection_reason",
)
SKU_MASTER_REQUIRED_COLUMNS: tuple[str, ...] = ("sku_id", "unit_price_inr")
OUTPUT_COLUMNS: list[str] = [
    "date",
    "store_id",
    "sku_id",
    "rank",
    "confidence",
    "business_risk_score",
    "estimated_daily_revenue",
    "reason",
]


def compute_risk_score(phantom_probability: float, value_at_risk: float) -> float:
    """Compute risk score as phantom probability multiplied by financial value at risk."""
    return float(phantom_probability) * float(value_at_risk)


def filter_snoozed_skus(candidates: Any, snoozed_records: Any) -> Any:
    """Exclude manually verified SKUs currently within an active snooze window."""
    raise NotImplementedError("Snooze filtering logic is not implemented yet.")


def get_top_k_per_store(ranked_candidates: Any, top_k: int = 20) -> Any:
    """Select the top-k highest-risk suspicious SKUs for each store."""
    raise NotImplementedError("Top-K per-store selection logic is not implemented yet.")


def _validate_columns(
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


def _validate_numeric(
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


def rank_phantom_stockouts(
    detection_candidates: pd.DataFrame,
    sku_master: pd.DataFrame,
    top_n: int = 20,
    ranking_mode: str = "business_risk",
) -> pd.DataFrame:
    """Rank phantom stock-out candidates by business risk score per store-day.

    Parameters
    ----------
    detection_candidates:
        Output DataFrame from ``detect_phantom_stockouts()`` containing
        ``date``, ``store_id``, ``sku_id``, ``zero_sales_streak``,
        ``expected_demand``, ``demand_std``, ``on_hand_eod``,
        ``suspicion_score``, and ``detection_reason``.
    sku_master:
        SKU metadata DataFrame containing at least ``sku_id`` and
        ``unit_price_inr`` (with unique ``sku_id`` rows).
    top_n:
        Maximum number of ranked recommendations per ``(date, store_id)``.
        Defaults to 20.

    Returns
    -------
    pd.DataFrame
        Ranked recommendations with columns: ``date``, ``store_id``,
        ``sku_id``, ``rank``, ``confidence``, ``business_risk_score``,
        ``estimated_daily_revenue``, and ``reason``.
    """
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError(f"top_n must be an integer, got {type(top_n).__name__}.")
    if top_n < 1:
        raise ValueError(f"top_n must be at least 1, got {top_n}.")
    if ranking_mode not in ("business_risk", "raw_stat"):
        raise ValueError(
            f"ranking_mode must be 'business_risk' or 'raw_stat', got {ranking_mode!r}."
        )

    _validate_columns(
        detection_candidates, "detection_candidates", CANDIDATE_REQUIRED_COLUMNS
    )
    if ranking_mode == "raw_stat":
        _validate_columns(
            detection_candidates, "detection_candidates", ("raw_stat",)
        )
    _validate_columns(sku_master, "sku_master", SKU_MASTER_REQUIRED_COLUMNS)

    if sku_master["sku_id"].isna().any():
        raise ValueError("sku_master column 'sku_id' contains missing values.")
    if sku_master["sku_id"].duplicated().any():
        raise ValueError("sku_master contains duplicate 'sku_id' rows.")

    sku_ref = sku_master[list(SKU_MASTER_REQUIRED_COLUMNS)].copy()
    sku_ref["unit_price_inr"] = _validate_numeric(
        sku_ref["unit_price_inr"], "sku_master", "unit_price_inr"
    )
    if (sku_ref["unit_price_inr"].dropna() < 0.0).any():
        raise ValueError(
            "sku_master column 'unit_price_inr' contains negative values."
        )

    if detection_candidates.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    extra_cols = ["raw_stat"] if "raw_stat" in detection_candidates.columns else []
    work = detection_candidates[list(CANDIDATE_REQUIRED_COLUMNS) + extra_cols].copy()
    for id_col in ("store_id", "sku_id"):
        if work[id_col].isna().any():
            raise ValueError(
                f"detection_candidates column '{id_col}' contains missing values."
            )

    if not pd.api.types.is_datetime64_any_dtype(work["date"]):
        try:
            work["date"] = pd.to_datetime(work["date"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(
                "detection_candidates contains invalid values in 'date'."
            ) from exc
    if work["date"].isna().any():
        raise ValueError(
            "detection_candidates column 'date' contains missing (NaT) values."
        )

    for num_col in (
        "zero_sales_streak",
        "expected_demand",
        "demand_std",
        "on_hand_eod",
        "suspicion_score",
    ):
        work[num_col] = _validate_numeric(
            work[num_col], "detection_candidates", num_col
        )
    if "raw_stat" in work.columns:
        work["raw_stat"] = _validate_numeric(
            work["raw_stat"], "detection_candidates", "raw_stat"
        )

    valid_conf = work["suspicion_score"].dropna()
    if ((valid_conf < 0.0) | (valid_conf > 1.0)).any():
        raise ValueError(
            "detection_candidates column 'suspicion_score' must be within [0, 1]."
        )

    merged = work.merge(sku_ref, on="sku_id", how="left", sort=False)

    # Preserve missing SKU prices as NaN (never silently convert to 0).
    merged["estimated_daily_revenue"] = (
        merged["expected_demand"] * merged["unit_price_inr"]
    )
    merged["business_risk_score"] = (
        merged["suspicion_score"] * merged["estimated_daily_revenue"]
    )
    merged["confidence"] = merged["suspicion_score"].clip(lower=0.0, upper=1.0)

    if ranking_mode == "raw_stat":
        eligible_mask = (
            merged["raw_stat"].notna()
            & (merged["raw_stat"] > 0.0)
            & merged["suspicion_score"].notna()
            & (merged["suspicion_score"] > 0.0)
            & merged["zero_sales_streak"].notna()
            & (merged["zero_sales_streak"] >= 1)
            & merged["on_hand_eod"].notna()
            & (merged["on_hand_eod"] > 0.0)
            & merged["unit_price_inr"].notna()
            & (merged["unit_price_inr"] >= 0.0)
        )
        sort_cols = [
            "date",
            "store_id",
            "raw_stat",
            "suspicion_score",
            "zero_sales_streak",
            "sku_id",
        ]
    else:
        # Only rank active suspicious candidates with valid, positive financial risk.
        eligible_mask = (
            merged["suspicion_score"].notna()
            & (merged["suspicion_score"] > 0.0)
            & merged["zero_sales_streak"].notna()
            & (merged["zero_sales_streak"] >= 1)
            & merged["on_hand_eod"].notna()
            & (merged["on_hand_eod"] > 0.0)
            & merged["estimated_daily_revenue"].notna()
            & merged["business_risk_score"].notna()
            & (merged["business_risk_score"] > 0.0)
        )
        sort_cols = [
            "date",
            "store_id",
            "business_risk_score",
            "suspicion_score",
            "zero_sales_streak",
            "sku_id",
        ]

    eligible = merged.loc[eligible_mask].copy()
    if eligible.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Deterministic descending risk sort with explicit tie-breakers.
    eligible = eligible.sort_values(
        by=sort_cols,
        ascending=[True, True, False, False, False, True],
        kind="mergesort",
    )

    ranked = (
        eligible.groupby(["date", "store_id"], sort=False, observed=True)
        .head(top_n)
        .copy()
    )
    ranked["rank"] = (
        ranked.groupby(["date", "store_id"], sort=False, observed=True).cumcount()
        + 1
    ).astype(np.int64)

    ranked["reason"] = [
        f"No sales for {int(streak)} day(s) through D-1 with {on_hand:g} unit(s) "
        f"in system stock; expected demand is {exp_d:.2f}/day "
        f"(est. INR {rev:.2f}/day at stake)."
        for streak, on_hand, exp_d, rev in zip(
            ranked["zero_sales_streak"],
            ranked["on_hand_eod"],
            ranked["expected_demand"],
            ranked["estimated_daily_revenue"],
        )
    ]

    return ranked[OUTPUT_COLUMNS].reset_index(drop=True)
