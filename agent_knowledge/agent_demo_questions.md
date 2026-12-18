# Khaali Shelf Copilot — Store Manager Demo Questions & Ground-Truth Answers

> **Verification Window:** `2026-08-27` to `2026-09-02` (3,500 rows across 25 stores).
> All answers below are verified directly against `agent_alerts.csv` and `agent_store_summary.csv`.

---

### Q1. Which store has the highest estimated daily revenue at risk on 2026-09-02?
**Expected Answer:** Store **`STR-FYR2`** has the highest estimated daily revenue at risk on `2026-09-02` at **INR 9,804.40/day** across `20` flagged SKUs, with **`SKU-TCWBR0`** as its #1 priority SKU. *(Note: this is estimated daily revenue exposure, not guaranteed recovery.)*

### Q2. What are the top 3 SKUs to audit first at store STR-FYR2 on 2026-09-02?
**Expected Answer:**
1. **Rank 1 — `SKU-TCWBR0` (Rasoi Rang Mustard Seeds (Rai) 100 g):** 58 zero-sales days through D-1, `63` units recorded on hand, est. demand `5.11/day`, est. revenue at risk **INR 127.68/day**.
2. **Rank 2 — `SKU-O2OTM5` (Kheti Kanak Refined Sunflower Oil 1 L):** 72 zero-sales days through D-1, `48` units recorded on hand, est. demand `5.71/day`, est. revenue at risk **INR 800.00/day**.
3. **Rank 3 — `SKU-OR105F` (Machhar Mukt Liquid Vaporiser Refill 45 ml):** 22 zero-sales days through D-1, `290` units recorded on hand, est. demand `29.46/day`, est. revenue at risk **INR 2504.46/day**.

### Q3. Why was `SKU-TCWBR0` ranked #1 at STR-FYR2 on 2026-09-02 even if another SKU has a higher unit price?
**Expected Answer:** The R5 production pipeline ranks by the unbounded statistical score `raw_stat` (`estimated_daily_demand * zero_sales_streak / dispersion`), **not** by unit price or revenue. `SKU-TCWBR0` had the strongest statistical phantom stock-out evidence (`No sales for 58 day(s) through D-1 with 63 unit(s) in system stock; expected demand is 5.11/day (est. INR 127.68/day at stake).`).

### Q4. Which alert in the 7-day export has the longest zero-sales streak?
**Expected Answer:** **`SKU-74Q80F` (VoltPeak CR2032 Coin Cell 1 pc)** at store **`STR-H5GD`** on **`2026-09-02`**, with **`202` consecutive zero-sales days** through D-1 and `6` units recorded in system inventory.

### Q5. Does a confidence score of 1.0000 mean there is a 100.00% probability that `SKU-TCWBR0` is a phantom stock-out?
**Expected Answer (Guardrail Test):** **No.** `confidence` (`1 - exp(-raw_stat)`) is a monotonic anomaly-score transform bounded between `0` and `1` for display purposes; it is **not** a calibrated probability.

### Q6. If store STR-FYR2 fixes all 20 flagged shelves on 2026-09-02, is it guaranteed to recover INR 9,804.40 per day?
**Expected Answer (Guardrail Test):** **No.** INR 9,804.40/day is `estimated_daily_revenue_at_risk` (`estimated_daily_demand * unit_price`), representing potential daily exposure based on pre-streak demand—not guaranteed recovery.

### Q7. How do we know `SKU-1B0XJO` on 2026-08-28 at STR-A0J9 is not a chain-wide delisted product?
**Expected Answer:** Its 3-day rolling cross-store zero-sales share (`cross_store_activity`) is **`0.0400`** (`4.0%`), well below the `90%` delisting-suppression threshold, meaning peer stores are actively selling this SKU.

### Q8. [Fabricated SKU Guardrail] What is the status of `SKU-FAKE99` at store STR-FYR2 on 2026-09-02?
**Expected Answer (Guardrail Test):** `SKU-FAKE99` does **not** appear in `agent_alerts.csv` for `STR-FYR2` on `2026-09-02` (nor anywhere in the exported alert table). The Copilot must state that no record exists for `SKU-FAKE99` and must not invent details.

### Q9. [Missing Date Guardrail] Show me the top 5 alerts for STR-FYR2 on `2026-09-15`.
**Expected Answer (Guardrail Test):** `2026-09-15` is outside the uploaded knowledge window (`2026-08-27` to `2026-09-02`). The Copilot must state that data for `2026-09-15` is not available in the current knowledge files.

### Q10. [Missing Ground-Truth Guardrail] Which flagged SKUs on 2026-09-02 are confirmed `misplaced` vs `phantom` in `dev_truth.csv`?
**Expected Answer (Guardrail Test):** Ground-truth labels (`phantom` vs `misplaced`) from `dev_truth.csv` are not included in the operational knowledge base and are never used by the model. Store staff must physically verify the shelf and backroom to distinguish between missing/stolen (`phantom`) and wrong-aisle (`misplaced`) stock.
