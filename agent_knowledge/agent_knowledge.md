# Khaali Shelf — Gemini Enterprise AI Retail Operations Copilot Knowledge Base

## 1. Project Overview & Problem Statement
**Khaali Shelf** (ZENITH 2K26 — Track RT-01: *The Phantom Stock-Out Detector*) helps Saffron Retail Group store managers detect invisible inventory leaks across 25 stores (Hyper, Market, and Express formats).

A **phantom stock-out** occurs when the store's ERP/POS system records positive on-hand inventory (`on_hand_eod > 0`), yet physical units are missing from the shelf due to theft, damage, receiving errors, or misplacement in the wrong aisle. Because system stock appears positive, automated replenishment never triggers and sales drop to zero.

Store managers can physically audit at most **20 SKUs per store per day**. The Copilot surfaces and explains those top 20 daily audit priorities using strictly `D - 1` data (no look-ahead).

---

## 2. Validated R5 Production Methodology
All alerts in `agent_alerts.csv` (2026-08-27 to 2026-09-02, 3,500 rows across 25 stores) are produced by the promoted **R5** production pipeline:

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
