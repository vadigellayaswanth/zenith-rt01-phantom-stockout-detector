"""Controlled, isolated ablation experiments for RT-01 Phantom Stock-Out Detector.

Evaluates four isolated experimental axes on the development window
(2026-06-04 .. 2026-09-02) using the organiser's official evaluate.py scorer,
without modifying any production modules or using dev_truth.csv as features.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing.loader import load_raw_data, preprocess_data  # noqa: E402
from src.demand_estimation.estimator import PROMO_COLUMN_CANDIDATES, estimate_demand  # noqa: E402

ORGANISER_ROOT = (
    PROJECT_ROOT
    / "data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector"
)
DATA_DIR = ORGANISER_ROOT / "data"
DEV_TRUTH_PATH = DATA_DIR / "dev_truth.csv"
EVALUATE_PATH = ORGANISER_ROOT / "evaluate.py"
OUT_DIR = PROJECT_ROOT / "experiments/detector_ablation"

DEV_START = pd.Timestamp("2026-06-04")
DEV_END = pd.Timestamp("2026-09-02")
LOOKBACK_DAYS = 28
TOP_N = 20

BASELINE_REF = {
    "experiment": "Organiser baseline.py (ref)",
    "precision_at_20": 0.3965,
    "row_recall": 0.4051,
    "episode_recall": 0.1991,
    "delisted_share": 0.0520,
    "runtime_s": None,
    "n_predictions": None,
}
PROD_REF = {
    "experiment": "Current production pipeline (ref)",
    "precision_at_20": 0.0722,
    "row_recall": 0.0738,
    "episode_recall": 0.1761,
    "delisted_share": 0.0088,
    "runtime_s": None,
    "n_predictions": None,
}


def _load_official_evaluator():
    """Dynamically load the organiser's official evaluate.py module."""
    spec = importlib.util.spec_from_file_location("organiser_evaluate", EVALUATE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load official evaluator from {EVALUATE_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _compute_d_minus_1_state(
    sales_inv: pd.DataFrame,
    inv_ffill_limit: int | None = None,
) -> pd.DataFrame:
    """Compute strict D-1 zero-sales streak and D-1 on_hand_eod per (store_id, sku_id).

    Preserves the full history so streaks crossing DEV_START are intact, and
    enforces a strict 1-calendar-day match so D-2 is never substituted for D-1.
    When ``inv_ffill_limit`` is set, missing ``on_hand_eod`` values are
    forward-filled independently per store-SKU up to ``inv_ffill_limit`` calendar
    days before shifting D-1 onto D.
    """
    work = sales_inv[["date", "store_id", "sku_id", "units_sold", "on_hand_eod"]].copy()
    work = work.sort_values(["store_id", "sku_id", "date"], kind="mergesort").reset_index(
        drop=True
    )

    is_zero = work["units_sold"].notna() & (work["units_sold"] == 0.0)
    grouped_keys = [work["store_id"], work["sku_id"]]
    reset_id = (~is_zero).groupby(grouped_keys, sort=False, observed=True).cumsum()
    eod_streak = (
        is_zero.astype(np.int64)
        .groupby([work["store_id"], work["sku_id"], reset_id], sort=False, observed=True)
        .cumsum()
    )

    prev_date = work["date"].groupby(grouped_keys, sort=False, observed=True).shift(1)
    is_exact_prev = prev_date == (work["date"] - pd.Timedelta(days=1))

    work["prior_streak"] = (
        eod_streak.groupby(grouped_keys, sort=False, observed=True)
        .shift(1)
        .where(is_exact_prev, 0)
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )
    on_hand_source = work["on_hand_eod"]
    if inv_ffill_limit is not None:
        valid_inv_date = work["date"].where(on_hand_source.notna())
        last_valid_inv_date = valid_inv_date.groupby(
            grouped_keys, sort=False, observed=True
        ).ffill()
        filled_inv = on_hand_source.groupby(
            grouped_keys, sort=False, observed=True
        ).ffill()
        days_since_valid = (work["date"] - last_valid_inv_date).dt.days
        within_limit = days_since_valid.notna() & (days_since_valid <= inv_ffill_limit)
        on_hand_source = filled_inv.where(within_limit, np.nan)
    work["prior_on_hand"] = (
        on_hand_source.groupby(grouped_keys, sort=False, observed=True)
        .shift(1)
        .where(is_exact_prev, np.nan)
        .to_numpy(dtype=np.float64)
    )
    return work


def _estimate_overall_only(
    sales_history: pd.DataFrame,
    lookback_window_days: int = LOOKBACK_DAYS,
) -> pd.DataFrame:
    """Compute overall 28-day rolling demand (no weekday split) with closed='left'."""
    cols = ["date", "store_id", "sku_id", "units_sold"]
    promo_col = next((c for c in PROMO_COLUMN_CANDIDATES if c in sales_history.columns), None)
    if promo_col:
        cols.append(promo_col)

    work = sales_history[cols].copy()
    obs = work["units_sold"].astype(np.float64)
    if promo_col:
        obs = obs.where(~work[promo_col].eq(1), np.nan)
    work["_obs_sales"] = obs

    work = work.sort_values(["store_id", "sku_id", "date"], kind="mergesort").reset_index(
        drop=True
    )
    rolled = work.groupby(["store_id", "sku_id"], sort=False, observed=True).rolling(
        f"{lookback_window_days}D", on="date", closed="left"
    )["_obs_sales"]

    exp_d = rolled.mean().to_numpy(dtype=np.float64)
    std_d = rolled.std(ddof=1).to_numpy(dtype=np.float64)
    cnt = rolled.count().fillna(0).to_numpy(dtype=np.int64)

    return pd.DataFrame(
        {
            "date": work["date"],
            "store_id": work["store_id"],
            "sku_id": work["sku_id"],
            "expected_demand": np.where(np.isfinite(exp_d), np.maximum(exp_d, 0.0), np.nan),
            "demand_std": np.where(np.isfinite(std_d), np.maximum(std_d, 0.0), np.nan),
            "history_days": cnt,
        }
    )


def _freeze_demand_pre_streak(
    d1_state: pd.DataFrame,
    demand_df: pd.DataFrame,
) -> pd.DataFrame:
    """Freeze expected_demand and demand_std at the start of each zero-sales streak.

    For row i with prior_streak == k >= 1 (and contiguous daily dates), the streak
    began at row i - k, where demand_df was computed strictly from the 28 days
    before the streak started. That frozen estimate stays constant for all k days
    of the uninterrupted zero-sales streak.
    """
    merged = d1_state[["date", "store_id", "sku_id", "prior_streak"]].merge(
        demand_df[["date", "store_id", "sku_id", "expected_demand", "demand_std"]],
        on=["date", "store_id", "sku_id"],
        how="left",
        sort=False,
    )
    merged = merged.sort_values(["store_id", "sku_id", "date"], kind="mergesort").reset_index(
        drop=True
    )

    idx = np.arange(len(merged), dtype=np.int64)
    streak = merged["prior_streak"].to_numpy(dtype=np.int64)
    streak_start_idx = np.clip(idx - streak, 0, len(merged) - 1)

    same_pair = (
        merged["store_id"].to_numpy() == merged["store_id"].to_numpy()[streak_start_idx]
    ) & (
        merged["sku_id"].to_numpy() == merged["sku_id"].to_numpy()[streak_start_idx]
    )

    exp_arr = merged["expected_demand"].to_numpy(dtype=np.float64)
    std_arr = merged["demand_std"].to_numpy(dtype=np.float64)
    use_frozen = (streak >= 1) & same_pair

    merged["expected_demand"] = np.where(use_frozen, exp_arr[streak_start_idx], exp_arr)
    merged["demand_std"] = np.where(use_frozen, std_arr[streak_start_idx], std_arr)
    return merged[["date", "store_id", "sku_id", "expected_demand", "demand_std"]]


def _compute_cross_store_zero_share_d_minus_1(sales_inv: pd.DataFrame) -> pd.DataFrame:
    """Compute per-(date, sku_id) share of active stores with zero sales on D-1."""
    work = sales_inv[["date", "store_id", "sku_id", "units_sold"]].copy()
    work["_active"] = work["units_sold"].notna().astype(np.int64)
    work["_zero"] = (work["units_sold"].notna() & (work["units_sold"] == 0.0)).astype(
        np.int64
    )
    agg = (
        work.groupby(["date", "sku_id"], sort=False, observed=True)[["_active", "_zero"]]
        .sum()
        .reset_index()
    )
    agg["prior_zero_store_share"] = np.where(
        agg["_active"] > 0, agg["_zero"] / agg["_active"], np.nan
    )
    # Shift forward 1 calendar day so alert date D strictly uses D-1 cross-store activity.
    agg["date"] = agg["date"] + pd.Timedelta(days=1)
    return agg[["date", "sku_id", "prior_zero_store_share"]]


def _compute_rolling_cross_store_zero_share(
    sales_inv: pd.DataFrame,
    window_days: int,
) -> pd.DataFrame:
    """Compute rolling [D - window_days, D) cross-store zero-sales share per SKU.

    Uses ``closed='left'`` so alert date D strictly uses observations through D-1
    over the preceding ``window_days`` calendar days.
    """
    work = sales_inv[["date", "store_id", "sku_id", "units_sold"]].copy()
    work["_active"] = work["units_sold"].notna().astype(np.int64)
    work["_zero"] = (work["units_sold"].notna() & (work["units_sold"] == 0.0)).astype(
        np.int64
    )
    agg = (
        work.groupby(["sku_id", "date"], sort=False, observed=True)[["_active", "_zero"]]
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
    agg["prior_zero_store_share"] = share
    return agg[["date", "sku_id", "prior_zero_store_share"]]


def _compute_calendar_aware_d_minus_1_state(
    sales_inv: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute calendar-aware D-1 streaks and actual streak_start_date.

    Resets eod_streak whenever a calendar day is missing or sales != 0, then
    shifts D-1 state onto alert date D with strict 1-calendar-day matching.
    Also returns a diagnostic DataFrame of missing store-days in DEV_START..DEV_END.
    """
    work = sales_inv[["date", "store_id", "sku_id", "units_sold", "on_hand_eod"]].copy()
    work = work.sort_values(["store_id", "sku_id", "date"], kind="mergesort").reset_index(
        drop=True
    )

    grouped_keys = [work["store_id"], work["sku_id"]]
    prev_date = work["date"].groupby(grouped_keys, sort=False, observed=True).shift(1)
    is_exact_prev = prev_date == (work["date"] - pd.Timedelta(days=1))
    is_zero = work["units_sold"].notna() & (work["units_sold"] == 0.0)

    # Break streak on non-zero/missing sales OR any missing calendar day.
    breaks = (~is_zero) | (~is_exact_prev)
    block_id = breaks.groupby(grouped_keys, sort=False, observed=True).cumsum()
    eod_streak = (
        is_zero.astype(np.int64)
        .groupby([work["store_id"], work["sku_id"], block_id], sort=False, observed=True)
        .cumsum()
    )
    eod_start_date = (
        work["date"] - pd.to_timedelta(np.maximum(eod_streak - 1, 0), unit="D")
    ).where(eod_streak >= 1)

    work["prior_streak"] = (
        eod_streak.groupby(grouped_keys, sort=False, observed=True)
        .shift(1)
        .where(is_exact_prev, 0)
        .fillna(0)
        .to_numpy(dtype=np.int64)
    )
    work["prior_streak_start_date"] = (
        eod_start_date.groupby(grouped_keys, sort=False, observed=True)
        .shift(1)
        .where(is_exact_prev, pd.NaT)
    )
    work["prior_on_hand"] = (
        work["on_hand_eod"]
        .groupby(grouped_keys, sort=False, observed=True)
        .shift(1)
        .where(is_exact_prev, np.nan)
        .to_numpy(dtype=np.float64)
    )

    # Diagnostic check for missing store-days in the dev window.
    all_stores = sorted(work["store_id"].unique().tolist())
    expected_sd = pd.MultiIndex.from_product(
        [pd.date_range(DEV_START, DEV_END, freq="D"), all_stores],
        names=["date", "store_id"],
    )
    present_sd = (
        work.loc[(work["date"] >= DEV_START) & (work["date"] <= DEV_END), ["date", "store_id"]]
        .drop_duplicates()
        .set_index(["date", "store_id"])
        .index
    )
    missing_sd = expected_sd.difference(present_sd)
    missing_df = pd.DataFrame(
        {"date": missing_sd.get_level_values("date"), "store_id": missing_sd.get_level_values("store_id")}
    )
    return work, missing_df


def _freeze_demand_by_start_date(
    d1_cal_state: pd.DataFrame,
    demand_df: pd.DataFrame,
) -> pd.DataFrame:
    """Freeze demand by joining on actual prior_streak_start_date rather than row index."""
    lookup = demand_df[
        ["date", "store_id", "sku_id", "expected_demand", "demand_std"]
    ].rename(columns={"date": "prior_streak_start_date"})
    frozen = d1_cal_state[
        ["date", "store_id", "sku_id", "prior_streak_start_date"]
    ].merge(
        lookup,
        on=["store_id", "sku_id", "prior_streak_start_date"],
        how="left",
        sort=False,
    )
    return frozen[["date", "store_id", "sku_id", "expected_demand", "demand_std"]]


def _score_and_rank_window(
    window_state: pd.DataFrame,
    demand_df: pd.DataFrame,
    sku_master: pd.DataFrame,
    min_streak: int,
    ranking_mode: str,
    min_expected_missed: float = 0.0,
    max_streak_allowed: int | None = None,
    streak_cap: int | None = None,
    xstore_zero_share: pd.DataFrame | None = None,
    xstore_threshold: float | None = None,
    xstore_mode: str | None = None,
) -> pd.DataFrame:
    """Apply detector gating, surprise scoring, and specified ranking formula."""
    merged = window_state.merge(
        demand_df[["date", "store_id", "sku_id", "expected_demand", "demand_std"]],
        on=["date", "store_id", "sku_id"],
        how="left",
        sort=False,
    ).merge(
        sku_master[["sku_id", "unit_price_inr"]],
        on="sku_id",
        how="left",
        sort=False,
    )
    if xstore_zero_share is not None:
        merged = merged.merge(
            xstore_zero_share,
            on=["date", "sku_id"],
            how="left",
            sort=False,
        )

    on_hand = merged["prior_on_hand"].to_numpy(dtype=np.float64)
    streak = merged["prior_streak"].to_numpy(dtype=np.int64)
    exp_d = merged["expected_demand"].to_numpy(dtype=np.float64)
    dem_std = merged["demand_std"].to_numpy(dtype=np.float64)
    price = merged["unit_price_inr"].to_numpy(dtype=np.float64)

    eligible = (
        np.isfinite(on_hand)
        & (on_hand > 0.0)
        & (streak >= min_streak)
        & np.isfinite(exp_d)
        & (exp_d > 0.0)
        & np.isfinite(price)
        & (price >= 0.0)
    )
    if min_expected_missed > 0.0:
        eligible = eligible & ((exp_d * streak) >= min_expected_missed)
    if max_streak_allowed is not None:
        eligible = eligible & (streak <= max_streak_allowed)
    if xstore_zero_share is not None and xstore_mode == "filter" and xstore_threshold is not None:
        xshare = merged["prior_zero_store_share"].to_numpy(dtype=np.float64)
        eligible = eligible & ~(np.isfinite(xshare) & (xshare >= xstore_threshold))

    cand = merged.loc[eligible].copy()
    if cand.empty:
        return pd.DataFrame(
            columns=["date", "store_id", "sku_id", "rank", "confidence", "reason"]
        )

    c_exp = cand["expected_demand"].to_numpy(dtype=np.float64)
    c_std = cand["demand_std"].to_numpy(dtype=np.float64)
    c_streak = cand["prior_streak"].to_numpy(dtype=np.int64)
    eff_streak = (
        np.minimum(c_streak, streak_cap) if streak_cap is not None else c_streak
    )
    c_price = cand["unit_price_inr"].to_numpy(dtype=np.float64)
    c_on_hand = cand["prior_on_hand"].to_numpy(dtype=np.float64)

    poisson_std = np.sqrt(c_exp)
    eff_std = np.where(np.isfinite(c_std), c_std, poisson_std)
    dispersion = np.maximum(1.0, eff_std / poisson_std)
    raw_stat = (c_exp * eff_streak) / dispersion
    if xstore_zero_share is not None and xstore_mode == "downweight" and xstore_threshold is not None:
        c_xshare = cand["prior_zero_store_share"].to_numpy(dtype=np.float64)
        downweight = np.where(
            np.isfinite(c_xshare) & (c_xshare >= xstore_threshold),
            np.maximum(0.0, 1.0 - c_xshare),
            1.0,
        )
        raw_stat = raw_stat * downweight
    suspicion = 1.0 - np.exp(-raw_stat)
    est_rev = c_exp * c_price

    if ranking_mode == "raw_stat":
        rank_score = raw_stat
    elif ranking_mode == "expected_missed_sales":
        rank_score = c_exp * c_streak
    elif ranking_mode == "raw_stat_x_price":
        rank_score = raw_stat * c_price
    elif ranking_mode == "raw_stat_x_revenue":
        rank_score = raw_stat * est_rev
    elif ranking_mode == "prod_risk":
        rank_score = suspicion * est_rev
    else:
        raise ValueError(f"Unknown ranking_mode: {ranking_mode}")

    cand["rank_score"] = rank_score
    cand["raw_stat"] = raw_stat
    cand["confidence"] = np.round(np.clip(suspicion, 0.0, 1.0), 4)

    cand = cand.sort_values(
        by=["date", "store_id", "rank_score", "raw_stat", "prior_streak", "sku_id"],
        ascending=[True, True, False, False, False, True],
        kind="mergesort",
    )
    top = cand.groupby(["date", "store_id"], sort=False, observed=True).head(TOP_N).copy()
    top["rank"] = (
        top.groupby(["date", "store_id"], sort=False, observed=True).cumcount() + 1
    ).astype(np.int64)

    top["reason"] = [
        f"No sales for {int(s)} day(s) through D-1 with {oh:g} unit(s) on hand; "
        f"expected {ed:.2f}/day (est. INR {ed * p:.2f}/day)."
        for s, oh, ed, p in zip(
            top["prior_streak"],
            top["prior_on_hand"],
            top["expected_demand"],
            top["unit_price_inr"],
        )
    ]

    return pd.DataFrame(
        {
            "date": top["date"].dt.strftime("%Y-%m-%d"),
            "store_id": top["store_id"],
            "sku_id": top["sku_id"],
            "rank": top["rank"],
            "confidence": top["confidence"],
            "reason": top["reason"],
        }
    ).reset_index(drop=True)


def _evaluate_submission(
    evaluator,
    truth_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    csv_path: Path,
    score_json_path: Path,
    label: str,
    runtime_s: float,
) -> dict:
    """Save submission CSV, score it with official evaluate.py, and return summary."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(csv_path, index=False)

    loaded_sub, _ = evaluator.load_submission(str(csv_path))
    res = evaluator.score(loaded_sub, truth_df)
    with score_json_path.open("w", encoding="utf-8") as handle:
        json.dump(res, handle, indent=2)

    return {
        "experiment": label,
        "precision_at_20": round(float(res["primary_score"]), 4),
        "row_recall": round(float(res["row_recall"]), 4) if res["row_recall"] is not None else None,
        "episode_recall": (
            round(float(res["episode_recall"]), 4)
            if res["episode_recall"] is not None
            else None
        ),
        "delisted_share": round(float(res["share_of_flags_on_delisted_decoys"]), 4),
        "runtime_s": round(runtime_s, 2),
        "n_predictions": int(len(sub_df)),
    }


def main() -> None:
    """Run all isolated experiments on the 2026-06-04..2026-09-02 dev window."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    evaluator = _load_official_evaluator()
    truth_df = evaluator.load_truth(str(DEV_TRUTH_PATH))

    print("Loading and preprocessing dataset...")
    t_load = time.perf_counter()
    clean = preprocess_data(load_raw_data(DATA_DIR))
    sales_inv = clean["daily_sales_inventory"]
    sku_master = clean["sku_master"]
    print(f"Loaded {len(sales_inv):,} rows in {time.perf_counter() - t_load:.2f}s")

    print("Computing full-history D-1 state...")
    d1_full = _compute_d_minus_1_state(sales_inv)
    dev_mask = (d1_full["date"] >= DEV_START) & (d1_full["date"] <= DEV_END)
    window_state = d1_full.loc[dev_mask].copy()

    # Precompute demand slices (no dev_truth used anywhere).
    demand_cols = ["date", "store_id", "sku_id", "units_sold"]
    for pc in PROMO_COLUMN_CANDIDATES:
        if pc in sales_inv.columns:
            demand_cols.append(pc)
            break

    warmup_start = DEV_START - pd.Timedelta(days=LOOKBACK_DAYS)
    dev_demand_slice = sales_inv.loc[
        (sales_inv["date"] >= warmup_start) & (sales_inv["date"] <= DEV_END),
        demand_cols,
    ].copy()

    # For frozen pre-streak demand, estimate over history up to DEV_END so long
    # streaks starting before DEV_START have their pre-streak baseline available.
    full_to_end_slice = sales_inv.loc[sales_inv["date"] <= DEV_END, demand_cols].copy()

    print("Computing demand estimation variants...")
    t0 = time.perf_counter()
    demand_rolling_weekday = estimate_demand(dev_demand_slice, LOOKBACK_DAYS)
    t_rolling_wd = time.perf_counter() - t0

    t0 = time.perf_counter()
    demand_overall_only = _estimate_overall_only(dev_demand_slice, LOOKBACK_DAYS)
    t_overall = time.perf_counter() - t0

    t0 = time.perf_counter()
    demand_full_rolling = estimate_demand(full_to_end_slice, LOOKBACK_DAYS)
    demand_frozen = _freeze_demand_pre_streak(
        d1_full.loc[d1_full["date"] <= DEV_END], demand_full_rolling
    )
    t_frozen = time.perf_counter() - t0

    results: list[dict] = [BASELINE_REF, PROD_REF]

    # EXPERIMENT 1 — Minimum streak (1, 3, 5, 7)
    for ms in (1, 3, 5, 7):
        t_exp = time.perf_counter()
        sub = _score_and_rank_window(
            window_state, demand_rolling_weekday, sku_master,
            min_streak=ms, ranking_mode="prod_risk",
        )
        elapsed = t_rolling_wd + (time.perf_counter() - t_exp)
        results.append(
            _evaluate_submission(
                evaluator, truth_df, sub,
                OUT_DIR / f"exp1_min_streak_{ms}.csv",
                OUT_DIR / f"exp1_min_streak_{ms}_score.json",
                f"Exp1: min_streak={ms}",
                elapsed,
            )
        )

    # EXPERIMENT 2 — Rolling vs. Frozen pre-streak demand
    for label, dem_df, base_t, fname in [
        ("Exp2A: demand=rolling_28d", demand_rolling_weekday, t_rolling_wd, "exp2a_demand_rolling"),
        ("Exp2B: demand=frozen_pre_streak", demand_frozen, t_frozen, "exp2b_demand_frozen"),
    ]:
        t_exp = time.perf_counter()
        sub = _score_and_rank_window(
            window_state, dem_df, sku_master, min_streak=1, ranking_mode="prod_risk"
        )
        results.append(
            _evaluate_submission(
                evaluator, truth_df, sub,
                OUT_DIR / f"{fname}.csv",
                OUT_DIR / f"{fname}_score.json",
                label,
                base_t + (time.perf_counter() - t_exp),
            )
        )

    # EXPERIMENT 3 — Overall mean vs. Weekday-specific mean
    for label, dem_df, base_t, fname in [
        ("Exp3A: estimator=overall_mean", demand_overall_only, t_overall, "exp3a_estimator_overall"),
        ("Exp3B: estimator=weekday_fallback", demand_rolling_weekday, t_rolling_wd, "exp3b_estimator_weekday"),
    ]:
        t_exp = time.perf_counter()
        sub = _score_and_rank_window(
            window_state, dem_df, sku_master, min_streak=1, ranking_mode="prod_risk"
        )
        results.append(
            _evaluate_submission(
                evaluator, truth_df, sub,
                OUT_DIR / f"{fname}.csv",
                OUT_DIR / f"{fname}_score.json",
                label,
                base_t + (time.perf_counter() - t_exp),
            )
        )

    # EXPERIMENT 4 — Ranking formulas
    for label, r_mode, fname in [
        ("Exp4A: rank=raw_stat", "raw_stat", "exp4a_rank_raw_stat"),
        ("Exp4B: rank=raw_stat*price", "raw_stat_x_price", "exp4b_rank_raw_stat_x_price"),
        ("Exp4C: rank=raw_stat*revenue", "raw_stat_x_revenue", "exp4c_rank_raw_stat_x_revenue"),
        ("Exp4D: rank=prod_risk", "prod_risk", "exp4d_rank_prod_risk"),
    ]:
        t_exp = time.perf_counter()
        sub = _score_and_rank_window(
            window_state, demand_rolling_weekday, sku_master,
            min_streak=1, ranking_mode=r_mode,
        )
        results.append(
            _evaluate_submission(
                evaluator, truth_df, sub,
                OUT_DIR / f"{fname}.csv",
                OUT_DIR / f"{fname}_score.json",
                label,
                t_rolling_wd + (time.perf_counter() - t_exp),
            )
        )

    # ROUND 2 — Combination experiments (min_streak x unbounded ranking)
    for label, ms, r_mode, fname in [
        ("Round2: streak>=5, rank=raw_stat", 5, "raw_stat", "r2_streak5_raw_stat"),
        ("Round2: streak>=7, rank=raw_stat", 7, "raw_stat", "r2_streak7_raw_stat"),
        ("Round2: streak>=9, rank=raw_stat", 9, "raw_stat", "r2_streak9_raw_stat"),
        ("Round2: streak>=10, rank=raw_stat", 10, "raw_stat", "r2_streak10_raw_stat"),
        ("Round2: streak>=7, rank=raw_stat*price", 7, "raw_stat_x_price", "r2_streak7_raw_stat_x_price"),
        ("Round2: streak>=7, rank=raw_stat*revenue", 7, "raw_stat_x_revenue", "r2_streak7_raw_stat_x_revenue"),
    ]:
        t_exp = time.perf_counter()
        sub = _score_and_rank_window(
            window_state, demand_rolling_weekday, sku_master,
            min_streak=ms, ranking_mode=r_mode,
        )
        results.append(
            _evaluate_submission(
                evaluator, truth_df, sub,
                OUT_DIR / f"{fname}.csv",
                OUT_DIR / f"{fname}_score.json",
                label,
                t_rolling_wd + (time.perf_counter() - t_exp),
            )
        )

    # ROUND 3 — Experiment 1: Frozen pre-streak overall demand (>= 7 history days)
    t0 = time.perf_counter()
    overall_full = _estimate_overall_only(full_to_end_slice, LOOKBACK_DAYS)
    overall_min7 = overall_full.copy()
    insufficient_hist = overall_min7["history_days"] < 7
    overall_min7.loc[insufficient_hist, ["expected_demand", "demand_std"]] = np.nan
    demand_frozen_overall = _freeze_demand_pre_streak(
        d1_full.loc[d1_full["date"] <= DEV_END], overall_min7
    )
    t_frozen_overall = time.perf_counter() - t0

    for label, ms, r_mode, fname in [
        ("R3-Exp1: frozen_overall, s>=5, raw_stat", 5, "raw_stat", "r3_exp1_frozen_overall_s5_raw_stat"),
        ("R3-Exp1: frozen_overall, s>=5, missed", 5, "expected_missed_sales", "r3_exp1_frozen_overall_s5_missed"),
        ("R3-Exp1: frozen_overall, s>=7, raw_stat", 7, "raw_stat", "r3_exp1_frozen_overall_s7_raw_stat"),
        ("R3-Exp1: frozen_overall, s>=7, missed", 7, "expected_missed_sales", "r3_exp1_frozen_overall_s7_missed"),
    ]:
        t_exp = time.perf_counter()
        sub = _score_and_rank_window(
            window_state, demand_frozen_overall, sku_master,
            min_streak=ms, ranking_mode=r_mode,
        )
        results.append(
            _evaluate_submission(
                evaluator, truth_df, sub,
                OUT_DIR / f"{fname}.csv",
                OUT_DIR / f"{fname}_score.json",
                label,
                t_frozen_overall + (time.perf_counter() - t_exp),
            )
        )

    # ROUND 3 — Experiment 2: Bounded inventory forward-fill (limit 7 and 14 vs no-ffill)
    for limit in (7, 14):
        t_ff = time.perf_counter()
        d1_ffill = _compute_d_minus_1_state(sales_inv, inv_ffill_limit=limit)
        win_ffill = d1_ffill.loc[
            (d1_ffill["date"] >= DEV_START) & (d1_ffill["date"] <= DEV_END)
        ].copy()
        sub = _score_and_rank_window(
            win_ffill, demand_rolling_weekday, sku_master,
            min_streak=5, ranking_mode="raw_stat",
        )
        results.append(
            _evaluate_submission(
                evaluator, truth_df, sub,
                OUT_DIR / f"r3_exp2_ffill{limit}_s5_raw_stat.csv",
                OUT_DIR / f"r3_exp2_ffill{limit}_s5_raw_stat_score.json",
                f"R3-Exp2: inv_ffill={limit}, s>=5, raw_stat",
                t_rolling_wd + (time.perf_counter() - t_ff),
            )
        )

    # ROUND 3 — Experiment 3: Adaptive minimum evidence gate (prior_streak >= 3 & missed >= M)
    for min_missed in (3.0, 5.0, 7.0):
        for r_mode, r_short in [("raw_stat", "raw_stat"), ("expected_missed_sales", "missed")]:
            t_exp = time.perf_counter()
            sub = _score_and_rank_window(
                window_state, demand_rolling_weekday, sku_master,
                min_streak=3, ranking_mode=r_mode, min_expected_missed=min_missed,
            )
            results.append(
                _evaluate_submission(
                    evaluator, truth_df, sub,
                    OUT_DIR / f"r3_exp3_adaptive_m{int(min_missed)}_{r_short}.csv",
                    OUT_DIR / f"r3_exp3_adaptive_m{int(min_missed)}_{r_short}_score.json",
                    f"R3-Exp3: s>=3 & missed>={int(min_missed)}, {r_short}",
                    t_rolling_wd + (time.perf_counter() - t_exp),
                )
            )

    # ROUND 4 — Experiment 1: Cross-store SKU activity (D-1) on top of R3-Exp1
    t0 = time.perf_counter()
    xstore_d1 = _compute_cross_store_zero_share_d_minus_1(sales_inv)
    t_xstore = time.perf_counter() - t0
    for thresh in (0.80, 0.90):
        pct = int(round(thresh * 100))
        for mode in ("filter", "downweight"):
            t_exp = time.perf_counter()
            sub = _score_and_rank_window(
                window_state,
                demand_frozen_overall,
                sku_master,
                min_streak=5,
                ranking_mode="raw_stat",
                xstore_zero_share=xstore_d1,
                xstore_threshold=thresh,
                xstore_mode=mode,
            )
            results.append(
                _evaluate_submission(
                    evaluator,
                    truth_df,
                    sub,
                    OUT_DIR / f"r4_exp1_xstore_{mode}_{pct}.csv",
                    OUT_DIR / f"r4_exp1_xstore_{mode}_{pct}_score.json",
                    f"R4-Exp1: xstore {mode}>={pct}%, R3-Exp1",
                    t_frozen_overall + t_xstore + (time.perf_counter() - t_exp),
                )
            )

    # ROUND 4 — Experiment 2: Streak-age cap (14, 21, 28) and max_streak <= 30 on R3-Exp1
    for label, s_cap, s_max, fname in [
        ("R4-Exp2: streak_cap=14, R3-Exp1", 14, None, "r4_exp2_streak_cap_14"),
        ("R4-Exp2: streak_cap=21, R3-Exp1", 21, None, "r4_exp2_streak_cap_21"),
        ("R4-Exp2: streak_cap=28, R3-Exp1", 28, None, "r4_exp2_streak_cap_28"),
        ("R4-Exp2: max_streak<=30, R3-Exp1", None, 30, "r4_exp2_streak_max_30"),
    ]:
        t_exp = time.perf_counter()
        sub = _score_and_rank_window(
            window_state,
            demand_frozen_overall,
            sku_master,
            min_streak=5,
            ranking_mode="raw_stat",
            max_streak_allowed=s_max,
            streak_cap=s_cap,
        )
        results.append(
            _evaluate_submission(
                evaluator,
                truth_df,
                sub,
                OUT_DIR / f"{fname}.csv",
                OUT_DIR / f"{fname}_score.json",
                label,
                t_frozen_overall + (time.perf_counter() - t_exp),
            )
        )

    # ROUND 4 — Experiment 3: Calendar-aware streak tracking & start-date freezing
    t_cal = time.perf_counter()
    d1_cal_full, missing_sd_df = _compute_calendar_aware_d_minus_1_state(sales_inv)
    print(f"Missing store-days in dev window: {len(missing_sd_df)}")
    if not missing_sd_df.empty:
        print(missing_sd_df.head(10).to_string(index=False))
    win_cal_state = d1_cal_full.loc[
        (d1_cal_full["date"] >= DEV_START) & (d1_cal_full["date"] <= DEV_END)
    ].copy()
    demand_cal_frozen = _freeze_demand_by_start_date(win_cal_state, overall_min7)
    sub_cal = _score_and_rank_window(
        win_cal_state,
        demand_cal_frozen,
        sku_master,
        min_streak=5,
        ranking_mode="raw_stat",
    )
    results.append(
        _evaluate_submission(
            evaluator,
            truth_df,
            sub_cal,
            OUT_DIR / "r4_exp3_calendar_aware_s5_raw_stat.csv",
            OUT_DIR / "r4_exp3_calendar_aware_s5_raw_stat_score.json",
            "R4-Exp3: calendar_aware, R3-Exp1",
            t_frozen_overall + (time.perf_counter() - t_cal),
        )
    )

    # ROUND 5 — Rolling 3-day & 5-day cross-store zero-sales downweighting (90% threshold)
    for w_days in (3, 5):
        t0 = time.perf_counter()
        xstore_roll = _compute_rolling_cross_store_zero_share(sales_inv, window_days=w_days)
        t_xr = time.perf_counter() - t0

        t_exp = time.perf_counter()
        sub_r5 = _score_and_rank_window(
            window_state,
            demand_frozen_overall,
            sku_master,
            min_streak=5,
            ranking_mode="raw_stat",
            xstore_zero_share=xstore_roll,
            xstore_threshold=0.90,
            xstore_mode="downweight",
        )
        results.append(
            _evaluate_submission(
                evaluator,
                truth_df,
                sub_r5,
                OUT_DIR / f"r5_xstore_{w_days}d_downweight_90.csv",
                OUT_DIR / f"r5_xstore_{w_days}d_downweight_90_score.json",
                f"R5: xstore_{w_days}d downweight>=90%, R3-Exp1",
                t_frozen_overall + t_xr + (time.perf_counter() - t_exp),
            )
        )

    # Store-level comparison: R4 1-day vs R5 3-day & 5-day (90% downweight)
    store_comp_files = [
        ("r4_1d_90", OUT_DIR / "r4_exp1_xstore_downweight_90_score.json"),
        ("r5_3d_90", OUT_DIR / "r5_xstore_3d_downweight_90_score.json"),
        ("r5_5d_90", OUT_DIR / "r5_xstore_5d_downweight_90_score.json"),
    ]
    store_cols: dict[str, dict[str, float]] = {}
    for col_name, json_path in store_comp_files:
        if json_path.is_file():
            with json_path.open("r", encoding="utf-8") as handle:
                store_cols[col_name] = json.load(handle).get("precision_at_20_by_store", {})
    if store_cols:
        store_comp_df = pd.DataFrame(store_cols).sort_index()
        store_comp_df.index.name = "store_id"
        store_comp_df.to_csv(OUT_DIR / "r5_store_comparison.csv")
        print("\n=== Store-Level Precision@20 Comparison (R4 1d vs R5 3d/5d) ===")
        print(store_comp_df.to_string())

    summary_df = pd.DataFrame(results)
    summary_df.to_csv(OUT_DIR / "experiment_summary.csv", index=False)
    print("\n=== Experiment Comparison Summary ===")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
