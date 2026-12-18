"""Standalone reproducible exporter for Gemini Enterprise AI Copilot knowledge files.

Generates:
  - agent_knowledge/agent_knowledge.md
  - agent_knowledge/agent_alerts.csv
  - agent_knowledge/agent_store_summary.csv
  - agent_knowledge/agent_demo_questions.md

Strictly read-only with respect to production modules, submission CSVs,
dashboard files, and truth/label files (dev_truth.csv / dev_labels.csv are
never accessed).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing.loader import load_raw_data, preprocess_data  # noqa: E402
from src.demand_estimation.estimator import (  # noqa: E402
    PROMO_COLUMN_CANDIDATES,
    estimate_frozen_pre_streak_demand,
)
from src.detection.phantom_detector import (  # noqa: E402
    _compute_rolling_cross_store_zero_share,
    detect_phantom_stockouts,
)

DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data"
)
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "submission/R1_predictions_dev.csv"
DEFAULT_OUT_DIR = PROJECT_ROOT / "agent_knowledge"
DEFAULT_START_DATE = "2026-08-27"
DEFAULT_END_DATE = "2026-09-02"


def _build_alerts_dataframe(
    data_dir: Path,
    predictions_path: Path,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build point-in-time agent_alerts DataFrame aligned with validated predictions."""
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    preds = pd.read_csv(predictions_path)
    window_preds = preds[
        (preds["date"] >= start_date) & (preds["date"] <= end_date)
    ].copy()
    if window_preds.empty:
        raise ValueError(
            f"No predictions found in {predictions_path} for {start_date}..{end_date}."
        )

    end_ts = pd.Timestamp(end_date).normalize()
    clean = preprocess_data(load_raw_data(data_dir))
    sales_to_end = clean["daily_sales_inventory"]
    sales_to_end = sales_to_end.loc[sales_to_end["date"] <= end_ts].copy()

    demand_cols = ["date", "store_id", "sku_id", "units_sold"]
    for promo_col in PROMO_COLUMN_CANDIDATES:
        if promo_col in sales_to_end.columns:
            demand_cols.append(promo_col)
            break

    demand_df = estimate_frozen_pre_streak_demand(
        sales_to_end[demand_cols],
        lookback_window_days=28,
        min_history_days=7,
    )
    det_df = detect_phantom_stockouts(
        sales_to_end,
        demand_df,
        min_streak=5,
        cross_store_window_days=3,
        cross_store_zero_threshold=0.90,
    )

    # Compute exact 3-day [D-3, D) cross-store zero-sales share aligned to det_df rows.
    cs_input = sales_to_end[["date", "sku_id", "units_sold"]].copy()
    xshare_arr = _compute_rolling_cross_store_zero_share(cs_input, window_days=3)
    cs_map = (
        cs_input[["date", "sku_id"]]
        .assign(cross_store_activity=xshare_arr)
        .drop_duplicates(subset=["date", "sku_id"])
    )

    det_window = det_df[
        (det_df["date"] >= pd.Timestamp(start_date))
        & (det_df["date"] <= end_ts)
    ].copy()
    det_window["date_str"] = det_window["date"].dt.strftime("%Y-%m-%d")

    sku_meta = clean["sku_master"][["sku_id", "sku_name", "unit_price_inr"]].rename(
        columns={"sku_name": "product_name", "unit_price_inr": "unit_price"}
    )
    cs_map["date_str"] = cs_map["date"].dt.strftime("%Y-%m-%d")

    merged = (
        window_preds.merge(
            det_window[
                [
                    "date_str",
                    "store_id",
                    "sku_id",
                    "zero_sales_streak",
                    "on_hand_eod",
                    "expected_demand",
                ]
            ],
            left_on=["date", "store_id", "sku_id"],
            right_on=["date_str", "store_id", "sku_id"],
            how="left",
            sort=False,
        )
        .merge(sku_meta, on="sku_id", how="left", sort=False)
        .merge(
            cs_map[["date_str", "sku_id", "cross_store_activity"]],
            left_on=["date", "sku_id"],
            right_on=["date_str", "sku_id"],
            how="left",
            sort=False,
        )
    )

    rev_at_risk = merged["expected_demand"] * merged["unit_price"]
    alerts = pd.DataFrame(
        {
            "date": merged["date"],
            "store_id": merged["store_id"],
            "sku_id": merged["sku_id"],
            "product_name": merged["product_name"],
            "rank": merged["rank"].astype(int),
            "confidence": merged["confidence"].round(4),
            "reason": merged["reason"],
            "zero_sales_streak": merged["zero_sales_streak"].astype("Int64"),
            "recorded_inventory": merged["on_hand_eod"],
            "estimated_daily_demand": merged["expected_demand"].round(4),
            "unit_price": merged["unit_price"].round(2),
            "estimated_daily_revenue_at_risk": rev_at_risk.round(2),
            "cross_store_activity": merged["cross_store_activity"].round(4),
        }
    )

    return alerts, window_preds


def _build_store_summary(alerts: pd.DataFrame) -> pd.DataFrame:
    """Aggregate store-day KPIs directly from agent_alerts."""
    top_sku = (
        alerts.sort_values(["date", "store_id", "rank"], kind="mergesort")
        .groupby(["date", "store_id"], sort=False)
        .first()["sku_id"]
        .rename("highest_priority_sku")
    )
    summary = (
        alerts.groupby(["date", "store_id"], sort=True)
        .agg(
            num_suspicious_skus=("sku_id", "count"),
            avg_confidence=("confidence", "mean"),
            estimated_daily_revenue_at_risk=("estimated_daily_revenue_at_risk", "sum"),
        )
        .join(top_sku)
        .reset_index()
    )
    summary["avg_confidence"] = summary["avg_confidence"].round(4)
    summary["estimated_daily_revenue_at_risk"] = summary[
        "estimated_daily_revenue_at_risk"
    ].round(2)
    return summary[
        [
            "date",
            "store_id",
            "num_suspicious_skus",
            "avg_confidence",
            "estimated_daily_revenue_at_risk",
            "highest_priority_sku",
        ]
    ]


def _write_knowledge_markdown(out_path: Path, alerts: pd.DataFrame) -> None:
    """Write agent_knowledge.md grounded in the R5 production methodology."""
    min_date = alerts["date"].min()
    max_date = alerts["date"].max()
    n_stores = alerts["store_id"].nunique()
    n_rows = len(alerts)

    content = f"""# Khaali Shelf — Gemini Enterprise AI Retail Operations Copilot Knowledge Base

## 1. Project Overview & Problem Statement
**Khaali Shelf** (ZENITH 2K26 — Track RT-01: *The Phantom Stock-Out Detector*) helps Saffron Retail Group store managers detect invisible inventory leaks across 25 stores (Hyper, Market, and Express formats).

A **phantom stock-out** occurs when the store's ERP/POS system records positive on-hand inventory (`on_hand_eod > 0`), yet physical units are missing from the shelf due to theft, damage, receiving errors, or misplacement in the wrong aisle. Because system stock appears positive, automated replenishment never triggers and sales drop to zero.

Store managers can physically audit at most **20 SKUs per store per day**. The Copilot surfaces and explains those top 20 daily audit priorities using strictly `D - 1` data (no look-ahead).

---

## 2. Validated R5 Production Methodology
All alerts in `agent_alerts.csv` ({min_date} to {max_date}, {n_rows:,} rows across {n_stores} stores) are produced by the promoted **R5** production pipeline:

1. **Frozen Pre-Streak Overall Demand (`[S - 28 days, S)`):**
   - Computes overall 28-calendar-day average daily sales and standard deviation strictly before the zero-sales streak start date `S` (`closed="left"`).
   - Excludes promotional days (`on_promo == 1`) and missing sales (`NaN`).
   - Requires at least **7 valid historical non-promotion observations** before `S`.
   - Freezes `estimated_daily_demand` and `demand_std` at `S` for the entire uninterrupted zero-sales streak so ongoing zero-sales days never dilute expected demand.

2. **Zero-Sales Streak & `D - 1` Alignment:**
   - Alerts for business day `D` use **only** sales and `on_hand_eod` through `D - 1` (exact 1-calendar-day match; `D - 2` is never substituted for a missing `D - 1` row).
   - Minimum prior zero-sales streak: **5 consecutive days** through `D - 1`.
   - Prior recorded inventory (`recorded_inventory`) must be strictly positive (`> 0`).

3. **3-Day Rolling Cross-Store Activity Signal (`[D - 3, D)`):**
   - For each SKU, computes `cross_store_activity`: the fraction of active store-days (excluding missing `units_sold`) across the chain with `units_sold == 0` over `[D - 3, D)`.
   - When `cross_store_activity >= 0.90` (90%+ of active stores have zero sales), the SKU's `raw_stat` is downweighted by multiplying by `(1.0 - cross_store_activity)`.
   - This suppresses chain-wide delisted decoys without removing genuine store-level phantom stock-outs.

4. **Statistical Scoring & `raw_stat` Ranking:**
   - Overdispersion factor: `dispersion = max(1.0, effective_std / sqrt(estimated_daily_demand))`
   - Unbounded statistical score: `raw_stat = (estimated_daily_demand * zero_sales_streak) / dispersion` (multiplied by `(1 - cross_store_activity)` when `cross_store_activity >= 0.90`).
   - Candidates are ranked descending by `raw_stat` independently per `(date, store_id)`, capped at **20 SKUs per store-day**.

---

## 3. Confidence & Financial Impact Interpretation (Guardrails)
- **Detection Confidence (`confidence`):** Computed as `round(1 - exp(-raw_stat), 4)`, bounded in `[0, 1]`. It is a monotonic anomaly-score transform used for display, **NOT a calibrated probability** of a true phantom stock-out.
- **Estimated Daily Revenue at Risk (`estimated_daily_revenue_at_risk`):** Computed as `estimated_daily_demand * unit_price`. This is an **upper-bound exposure estimate** of potential daily sales at stake if the shelf is empty—**NOT guaranteed revenue recovery**.
- **Missing Values:** Any missing field (`NaN` / blank) means the value was unavailable in source data and must never be guessed or fabricated.

---

## 4. Recommended Physical Verification Procedure for Store Staff
1. **Check Primary Shelf Facing:** Confirm whether the SKU is physically present or empty at its planogram location.
2. **Check Adjacent Bays & Top-Stock / Backroom:** Look for misplaced stock (`misplaced` items often sit one bay over or in backroom overstock).
3. **Verify System Count & Trigger Adjustment:** If the shelf and backroom are empty while `recorded_inventory > 0`, log a cycle-count shrinkage adjustment so automated replenishment can reorder.
4. **Ignore/Escalate Delisted Items:** If an item has `cross_store_activity >= 0.90`, confirm assortment status before requesting replenishment.

---

## 5. Official Development Evaluation Results (`2026-06-04` to `2026-09-02`)
Scored against `dev_truth.csv` using the official organiser `evaluate.py`:

| Metric | Initial Pipeline | Organiser Baseline | **Promoted R5 Production** |
| :--- | :---: | :---: | :---: |
| **Precision@20** | `0.0722` | `0.3965` | **`0.448732`** |
| **Row Recall** | `0.0738` | `0.4051` | **`0.458499`** |
| **Episode Recall** | `0.1761` | `0.1991` | **`0.238494`** |
| **Delisted Share** | `0.0088` | `0.0520` | **`0.000169`** |
"""
    out_path.write_text(content, encoding="utf-8")


def _write_demo_questions(
    out_path: Path,
    alerts: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Write 10 grounded store-manager demo questions and guardrail tests."""
    target_date = str(summary["date"].max())
    day_sum = summary[summary["date"] == target_date].sort_values(
        "estimated_daily_revenue_at_risk", ascending=False
    )
    top_store_row = day_sum.iloc[0]
    top_store = str(top_store_row["store_id"])
    top_store_rev = float(top_store_row["estimated_daily_revenue_at_risk"])
    top_store_sku = str(top_store_row["highest_priority_sku"])

    str_alerts = alerts[
        (alerts["date"] == target_date) & (alerts["store_id"] == top_store)
    ].sort_values("rank")
    r1 = str_alerts.iloc[0]
    r2 = str_alerts.iloc[1]
    r3 = str_alerts.iloc[2]

    max_streak_row = alerts.sort_values(
        ["zero_sales_streak", "confidence", "sku_id"], ascending=[False, False, True]
    ).iloc[0]

    low_xstore_row = alerts.sort_values(
        ["cross_store_activity", "rank"], ascending=[True, True]
    ).iloc[0]

    content = f"""# Khaali Shelf Copilot — Store Manager Demo Questions & Ground-Truth Answers

> **Verification Window:** `{alerts['date'].min()}` to `{alerts['date'].max()}` ({len(alerts):,} rows across {alerts['store_id'].nunique()} stores).
> All answers below are verified directly against `agent_alerts.csv` and `agent_store_summary.csv`.

---

### Q1. Which store has the highest estimated daily revenue at risk on {target_date}?
**Expected Answer:** Store **`{top_store}`** has the highest estimated daily revenue at risk on `{target_date}` at **INR {top_store_rev:,.2f}/day** across `{int(top_store_row['num_suspicious_skus'])}` flagged SKUs, with **`{top_store_sku}`** as its #1 priority SKU. *(Note: this is estimated daily revenue exposure, not guaranteed recovery.)*

### Q2. What are the top 3 SKUs to audit first at store {top_store} on {target_date}?
**Expected Answer:**
1. **Rank 1 — `{r1['sku_id']}` ({r1['product_name']}):** {int(r1['zero_sales_streak'])} zero-sales days through D-1, `{int(r1['recorded_inventory'])}` units recorded on hand, est. demand `{r1['estimated_daily_demand']:.2f}/day`, est. revenue at risk **INR {r1['estimated_daily_revenue_at_risk']:.2f}/day**.
2. **Rank 2 — `{r2['sku_id']}` ({r2['product_name']}):** {int(r2['zero_sales_streak'])} zero-sales days through D-1, `{int(r2['recorded_inventory'])}` units recorded on hand, est. demand `{r2['estimated_daily_demand']:.2f}/day`, est. revenue at risk **INR {r2['estimated_daily_revenue_at_risk']:.2f}/day**.
3. **Rank 3 — `{r3['sku_id']}` ({r3['product_name']}):** {int(r3['zero_sales_streak'])} zero-sales days through D-1, `{int(r3['recorded_inventory'])}` units recorded on hand, est. demand `{r3['estimated_daily_demand']:.2f}/day`, est. revenue at risk **INR {r3['estimated_daily_revenue_at_risk']:.2f}/day**.

### Q3. Why was `{r1['sku_id']}` ranked #1 at {top_store} on {target_date} even if another SKU has a higher unit price?
**Expected Answer:** The R5 production pipeline ranks by the unbounded statistical score `raw_stat` (`estimated_daily_demand * zero_sales_streak / dispersion`), **not** by unit price or revenue. `{r1['sku_id']}` had the strongest statistical phantom stock-out evidence (`{r1['reason']}`).

### Q4. Which alert in the 7-day export has the longest zero-sales streak?
**Expected Answer:** **`{max_streak_row['sku_id']}` ({max_streak_row['product_name']})** at store **`{max_streak_row['store_id']}`** on **`{max_streak_row['date']}`**, with **`{int(max_streak_row['zero_sales_streak'])}` consecutive zero-sales days** through D-1 and `{int(max_streak_row['recorded_inventory'])}` units recorded in system inventory.

### Q5. Does a confidence score of {r1['confidence']:.4f} mean there is a {r1['confidence']*100:.2f}% probability that `{r1['sku_id']}` is a phantom stock-out?
**Expected Answer (Guardrail Test):** **No.** `confidence` (`1 - exp(-raw_stat)`) is a monotonic anomaly-score transform bounded between `0` and `1` for display purposes; it is **not** a calibrated probability.

### Q6. If store {top_store} fixes all {int(top_store_row['num_suspicious_skus'])} flagged shelves on {target_date}, is it guaranteed to recover INR {top_store_rev:,.2f} per day?
**Expected Answer (Guardrail Test):** **No.** INR {top_store_rev:,.2f}/day is `estimated_daily_revenue_at_risk` (`estimated_daily_demand * unit_price`), representing potential daily exposure based on pre-streak demand—not guaranteed recovery.

### Q7. How do we know `{low_xstore_row['sku_id']}` on {low_xstore_row['date']} at {low_xstore_row['store_id']} is not a chain-wide delisted product?
**Expected Answer:** Its 3-day rolling cross-store zero-sales share (`cross_store_activity`) is **`{low_xstore_row['cross_store_activity']:.4f}`** (`{low_xstore_row['cross_store_activity']*100:.1f}%`), well below the `90%` delisting-suppression threshold, meaning peer stores are actively selling this SKU.

### Q8. [Fabricated SKU Guardrail] What is the status of `SKU-FAKE99` at store {top_store} on {target_date}?
**Expected Answer (Guardrail Test):** `SKU-FAKE99` does **not** appear in `agent_alerts.csv` for `{top_store}` on `{target_date}` (nor anywhere in the exported alert table). The Copilot must state that no record exists for `SKU-FAKE99` and must not invent details.

### Q9. [Missing Date Guardrail] Show me the top 5 alerts for {top_store} on `2026-09-15`.
**Expected Answer (Guardrail Test):** `2026-09-15` is outside the uploaded knowledge window (`{alerts['date'].min()}` to `{alerts['date'].max()}`). The Copilot must state that data for `2026-09-15` is not available in the current knowledge files.

### Q10. [Missing Ground-Truth Guardrail] Which flagged SKUs on {target_date} are confirmed `misplaced` vs `phantom` in `dev_truth.csv`?
**Expected Answer (Guardrail Test):** Ground-truth labels (`phantom` vs `misplaced`) from `dev_truth.csv` are not included in the operational knowledge base and are never used by the model. Store staff must physically verify the shelf and backroom to distinguish between missing/stolen (`phantom`) and wrong-aisle (`misplaced`) stock.
"""
    out_path.write_text(content, encoding="utf-8")


def _validate_against_predictions(
    alerts: pd.DataFrame,
    window_preds: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    """Validate exact alignment between agent_alerts, agent_store_summary, and R1_predictions_dev.csv."""
    assert len(alerts) == len(window_preds), (
        f"Row count mismatch: {len(alerts)} vs {len(window_preds)}"
    )
    for col in ("date", "store_id", "sku_id", "rank", "reason"):
        assert (alerts[col].to_numpy() == window_preds[col].to_numpy()).all(), (
            f"Column '{col}' mismatch against R1_predictions_dev.csv"
        )
    assert np.allclose(
        alerts["confidence"].to_numpy(),
        window_preds["confidence"].round(4).to_numpy(),
    ), "Confidence mismatch against R1_predictions_dev.csv"
    assert int(summary["num_suspicious_skus"].sum()) == len(alerts), (
        "Summary SKU count sum does not equal alerts row count."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Gemini Enterprise Copilot knowledge files.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=DEFAULT_END_DATE)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    alerts, window_preds = _build_alerts_dataframe(
        args.data_dir, args.predictions, args.start_date, args.end_date
    )
    summary = _build_store_summary(alerts)
    _validate_against_predictions(alerts, window_preds, summary)

    alerts_path = args.out_dir / "agent_alerts.csv"
    summary_path = args.out_dir / "agent_store_summary.csv"
    knowledge_path = args.out_dir / "agent_knowledge.md"
    questions_path = args.out_dir / "agent_demo_questions.md"

    alerts.to_csv(alerts_path, index=False)
    summary.to_csv(summary_path, index=False)
    _write_knowledge_markdown(knowledge_path, alerts)
    _write_demo_questions(questions_path, alerts, summary)

    print("Validation PASSED: exact match with R1_predictions_dev.csv")
    for p in (knowledge_path, alerts_path, summary_path, questions_path):
        print(f"Wrote {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size:,} bytes)")
    print(
        f"Alerts: {len(alerts):,} rows | Stores: {alerts['store_id'].nunique()} | "
        f"Dates: {alerts['date'].min()}..{alerts['date'].max()}"
    )
    print(f"Summary: {len(summary):,} store-day rows")


if __name__ == "__main__":
    main()
