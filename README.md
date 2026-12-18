# Khaali Shelf — RT-01: The Phantom Stock-Out Detector

**Event:** ZENITH 2K26 (Track RT-01)  
**Team:** Team Traxmax  
**Repository:** `zenith-rt01-phantom-stockout-detector`

---

## 1. What the Project Does

**Khaali Shelf** is an explainable, leak-free retail anomaly detection pipeline that identifies **phantom stock-outs** and **misplaced inventory** across 25 retail stores. Each morning, it produces a ranked list of at most **20 high-priority SKUs per store** for physical shelf verification, using strictly prior-day (`D - 1`) sales and inventory data.

In addition to the core statistical pipeline, the repository includes:
- A 9-page interactive Streamlit operations dashboard (`dashboard/app.py`, `dashboard/theme.py`, `dashboard/feedback_store.py`) with persistent SQLite audit workflows and snooze controls.
- An independent, margin-aware **Smart Discount & Offer Recommendation Engine** (`src/recommendations/discount_engine.py`) for physically verified slow-moving SKUs.
- A reproducible ablation framework (`scripts/experiment_detector.py`) documenting five rounds of controlled experiments.
- A static knowledge export (`agent_knowledge/` via `scripts/export_agent_knowledge.py`) for a draft **Gemini Enterprise AI Retail Operations Copilot**.

---

## 2. Problem Statement & Motivation

In automated retail replenishment, ERP/POS systems reorder products only when **system-recorded** on-hand inventory (`on_hand_eod`) drops below reorder points. When physical shelf stock disappears due to theft, damage, receiving errors, or misplacement in the wrong aisle—while the system still records `on_hand_eod > 0`—reordering never triggers. Sales quietly fall to zero, the shelf remains empty, and stores suffer invisible revenue loss.

Store managers have a strict daily verification budget of **at most 20 SKUs per store per day**. Flagging too many slow-moving items or chain-wide delisted products wastes staff time and hides genuine phantom stock-outs.

---

## 3. Solution Overview & Feature Status

### Implemented & Verified
- **Data Ingestion & Schema Validation** (`src/data_processing/loader.py`): Loads the five permitted organiser datasets, validates schemas/types, preserves `NaN` inventory values without silent zero-filling, and never touches `dev_truth.csv` or `dev_labels.csv`.
- **Frozen Pre-Streak Demand Estimation** (`src/demand_estimation/estimator.py`): Estimates 28-calendar-day overall demand strictly before each zero-sales streak begins (`[S - 28D, S)`), excluding promotion days and requiring `>= 7` valid historical days.
- **R5 Phantom Detection & 3-Day Cross-Store Signal** (`src/detection/phantom_detector.py`): Enforces strict `D - 1` alignment, `min_streak >= 5`, overdispersion-adjusted `raw_stat`, and 3-day rolling `[D - 3D, D)` cross-store zero-sales downweighting at the `90%` threshold.
- **Deterministic Top-20 Ranking** (`src/ranking/ranker.py`): Ranks candidates per `(date, store_id)` by `raw_stat` with deterministic tie-breaking, capped at `20` per store-day.
- **End-to-End Pipeline & Submission Export** (`src/pipeline.py`): Generates formatted CSV submissions (`submission/R1_predictions_dev.csv`, `submission/R1_predictions.csv`).
- **9-Page Streamlit Operations Dashboard** (`dashboard/app.py`, `dashboard/theme.py`, `dashboard/feedback_store.py`): Executive Overview, Store Monitoring & Comparisons, Product List (with one-click **Investigate →**), Alert Investigation (status-aware actions & D-1 charts), Inventory Analytics, Model Performance, Business Impact (`Decimal` `ROUND_HALF_UP`), Manager Actions, and Smart Offers & Promotions.
- **SQLite Persistence (`data/processed/manager_feedback.db`)**: Three isolated tables for physical investigation outcomes + multi-day snoozes (`manager_feedback`), alert workflow tracking (`alert_workflow_status`: `Pending`, `Under Investigation`, `Resolved`, `Closed–False Positive`), and local promotion approvals (`promotion_decisions`).
- **Smart Discount & Offer Recommendation Engine** (`src/recommendations/discount_engine.py`): Independent D-1 PyArrow slow-mover engine with physical verification gating, R5 phantom-alert exclusion, `floor(75% * max_breakeven)` discount cap, `Decimal` `>= 25%` unit margin retention, safe multibuy checks, and `promotion_calendar.csv` historical context.
- **Gemini Copilot Static Knowledge Export** (`scripts/export_agent_knowledge.py`, `agent_knowledge/`): Draft file-based knowledge snapshot (`2026-08-27` to `2026-09-02`) with no live ERP/POS/dashboard connection, documented with exact instructions (`agent_knowledge/agent_instructions.md`) and setup/verification steps (`agent_knowledge/agent_setup.md`).

### Not Included / Out of Scope
- **Live ERP / POS / Gemini API Integration**: Dashboard actions and promotion approvals are local SQLite records only; the Gemini Copilot uses static exported files (`agent_knowledge/`), not live API calls.
- **Legacy Stubs**: `filter_snoozed_skus` / `get_top_k_per_store` in `src/ranking/ranker.py` and `src/evaluation/metrics.py` remain unimplemented stubs (`NotImplementedError`); official scoring uses the organiser's `evaluate.py`, and operational snooze filtering runs in `dashboard/feedback_store.py`.

---

## 4. Prerequisites & Installation

- **Verified Python Version:** Python `3.13.14` (compatible with Python `>= 3.9` required by `evaluate.py`).
- **Dependencies:** Core ranges in `requirements.txt` (`pandas>=2.0.0`, `numpy>=1.24.0`, `pyarrow>=18.0.0`, `scipy>=1.10.0`, `scikit-learn>=1.3.0`, `PyYAML>=6.0`, `streamlit>=1.32.0`, `plotly>=5.18.0`, `pytest>=8.0.0`, `jupyter>=1.0.0`) and exact pinned environment versions in `requirements.lock`.

```powershell
# 1. Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install exact pinned dependencies (recommended for reproduction)
pip install -r requirements.lock

# Or install minimal version ranges
pip install -r requirements.txt
```

---

## 5. Environment Variables

- **Core Detection Pipeline, Dashboard & Knowledge Exporter:** **No environment variables, `.env`, or API keys are required** (so no `.env.example` template is needed). All processing runs locally on disk.
- **Secrets Policy:** No credentials, tokens, or `.streamlit/secrets.toml` files are stored or required in this repository.

---

## 6. Dataset Location & Expected Structure

Organiser input files are stored under `data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data/` (ignored by Git via `.gitignore`):

| File | Role | Used in Prediction Generation? |
| :--- | :--- | :---: |
| `daily_sales_inventory.parquet` | Daily store–SKU `units_sold`, `on_hand_eod`, `on_promo` (~7.97M rows) | Yes |
| `sku_master.csv` | SKU metadata and `unit_price_inr` | Yes |
| `store_master.csv` | Store metadata and `opening_date` | Yes |
| `promotion_calendar.csv` | Promotion schedule reference | Loaded/validated |
| `holiday_calendar.csv` | Holiday schedule reference | Loaded/validated |
| `dev_truth.csv` / `dev_labels.csv` | Public development ground-truth labels | **No** (evaluation only) |

---

## 7. Execution Commands

### Run Detection Engine & Generate Submissions
```powershell
# Generate development predictions (2026-06-04 to 2026-09-02)
.\.venv\Scripts\python.exe -c "from src.pipeline import run_detection_pipeline; run_detection_pipeline('data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data', '2026-06-04', '2026-09-02', output_path='submission/R1_predictions_dev.csv', top_n=20)"

# Generate final test predictions (2026-09-03 to 2026-09-30)
.\.venv\Scripts\python.exe -c "from src.pipeline import run_detection_pipeline; run_detection_pipeline('data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data', '2026-09-03', '2026-09-30', output_path='submission/R1_predictions.csv', top_n=20)"
```

### Evaluate Development Predictions (Official Organiser Scorer)
```powershell
.\.venv\Scripts\python.exe data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/evaluate.py --submission submission/R1_predictions_dev.csv --truth data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data/dev_truth.csv
```

### Export Static Knowledge & Alert Snapshot CSVs (Required Before Dashboard Launch on Fresh Clone)
*(Because derived CSVs in `agent_knowledge/` are excluded from Git, run this once after placing the raw dataset to generate `agent_knowledge/agent_alerts.csv` and `agent_knowledge/agent_store_summary.csv`.)*
```powershell
.\.venv\Scripts\python.exe scripts/export_agent_knowledge.py
```

### Launch Interactive Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run dashboard/app.py
```

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
- **Verified Test Result:** **`91 passed, 0 failed`** in `23.92s` (`tests/test_loader.py`, `tests/test_demand_estimator.py`, `tests/test_phantom_detector.py`, `tests/test_ranker.py`, `tests/test_pipeline.py`, `tests/test_structure.py`, `tests/test_dashboard_phase3.py`, `tests/test_discount_engine.py`).

---

## 8. System Architecture

```mermaid
flowchart TD
    A["Raw Organiser Data (Parquet + Master CSVs)"] --> B["Data Loader & Validator (src/data_processing/loader.py)"]
    B --> C["Frozen Pre-Streak Demand Estimator (src/demand_estimation/estimator.py)"]
    B --> D["Phantom Stock-Out Detector & 3D Cross-Store Signal (src/detection/phantom_detector.py)"]
    C --> D
    D --> E["Top-20 Risk Ranker (src/ranking/ranker.py)"]
    B --> E
    E --> F["Pipeline Orchestrator (src/pipeline.py)"]
    F --> G["Submission CSVs (submission/R1_predictions*.csv)"]
    G --> H["Official Evaluator (evaluate.py + dev_truth.csv)"]
    G --> I["Copilot Knowledge Exporter (scripts/export_agent_knowledge.py)"]
    I --> J["Static Copilot Files (agent_knowledge/)"]
    I --> K["9-Page Streamlit Dashboard (dashboard/app.py)"]
    A --> L["Smart Offers Engine (src/recommendations/discount_engine.py)"]
    L --> K
    K <--> M["Local SQLite Store (data/processed/manager_feedback.db)"]
```

**Plain-Text Flow:** `loader.py` loads and validates the five permitted input files without dropping missing rows or zero-filling `NaN` inventory. `estimator.py` computes frozen pre-streak demand (`[S - 28D, S)`). `phantom_detector.py` aligns `D - 1` zero-sales streaks and inventory onto alert date `D`, computes overdispersion-adjusted `raw_stat`, and applies 3-day rolling cross-store downweighting. `ranker.py` selects the top 20 SKUs per `(date, store_id)` by `raw_stat`, and `pipeline.py` exports the final CSVs. Separately, `export_agent_knowledge.py` enriches a 7-day snapshot into `agent_knowledge/` for the draft Copilot.

---

## 9. Main Components & Responsibilities

| Path | Responsibility | Status |
| :--- | :--- | :---: |
| `src/data_processing/loader.py` | Load Parquet/CSVs, parse dates, validate numeric fields | Implemented |
| `src/demand_estimation/estimator.py` | Rolling & frozen pre-streak demand estimation (`estimate_frozen_pre_streak_demand`) | Implemented |
| `src/detection/phantom_detector.py` | `D - 1` streak tracking, `raw_stat`, 3-day cross-store downweighting | Implemented |
| `src/ranking/ranker.py` | Top-20 per store-day ranking (`raw_stat` & `business_risk` modes) | Implemented (snooze stubbed) |
| `src/pipeline.py` | End-to-end R5 orchestration (`run_detection_pipeline`) — **authoritative R5 parameters** | Implemented |
| `config/config.yaml` | Legacy initial scaffold defaults (`min_history_days: 14`, `min_zero_sales_streak_days: 3`) — **not used by R5 pipeline** | Legacy config |
| `src/evaluation/metrics.py` | Local `precision_at_k` / `recall_score` placeholders | Stub (`NotImplementedError`) |
| `src/recommendations/discount_engine.py` | Independent D-1 slow-mover & margin-safe offer engine | Implemented |
| `dashboard/app.py` | 9-page Streamlit operations dashboard | Implemented |
| `dashboard/theme.py` | Enterprise Navy/Slate CSS, KPI cards, Plotly theme | Implemented |
| `dashboard/feedback_store.py` | `Decimal` financial impact & SQLite persistence (`manager_feedback`, `alert_workflow_status`, `promotion_decisions`) | Implemented |
| `scripts/experiment_detector.py` | Reproducible 5-round ablation study runner | Implemented |
| `scripts/export_agent_knowledge.py` | Exports `agent_knowledge/` static Copilot files | Implemented |
| `scripts/benchmark_demand_estimator.py` | 500k-row demand estimator benchmark | Implemented |

---

## 10. R5 Detection Methodology

1. **Frozen Pre-Streak Demand (`[S - 28D, S)`):** For each uninterrupted zero-sales streak starting at `S`, expected daily demand and `demand_std` are computed from overall non-promotional sales in `[S - 28 days, S)` (`closed="left"`, requiring `>= 7` valid days) and held fixed throughout the streak.
2. **Temporal Safeguards (`D - 1` Rule):** Alert date `D` uses `prior_streak` and `prior_on_hand` shifted strictly from `D - 1` (requiring an exact 1-calendar-day match `prev_date == date - 1 day`; `D - 2` is never substituted).
3. **Eligibility & Scoring:** Candidates require `prior_on_hand > 0`, `prior_streak >= 5`, and `expected_demand > 0`. Overdispersion-adjusted `raw_stat`:
   $$\text{dispersion} = \max\!\left(1.0,\ \frac{\text{effective\_std}}{\sqrt{\text{expected\_demand}}}\right), \qquad \text{raw\_stat} = \frac{\text{expected\_demand} \times \text{prior\_streak}}{\text{dispersion}}$$
4. **3-Day Rolling Cross-Store Suppression (`[D - 3D, D)`):** Computes each SKU's zero-sales share across active stores (`units_sold.notna()`) over `[D - 3D, D)`. If `share >= 0.90`, `raw_stat` is multiplied by `(1.0 - share)` (downweighting chain-wide delisted decoys rather than hard-filtering).
5. **Ranking:** Ranked descending by `raw_stat` per `(date, store_id)`, tie-breaking on `suspicion_score` (desc), `zero_sales_streak` (desc), and `sku_id` (asc), capped at `20` per store-day.

---

## 11. Verified Development Evaluation Results

Evaluated on the **public development window** (`2026-06-04` to `2026-09-02`, `1,183` scored store-days across `13` dev stores) using `evaluate.py` and `dev_truth.csv`. **Hidden competition test labels are not available and have never been accessed.**

| Model | Precision@20 | Row Recall | Episode Recall | Delisted Share |
| :--- | :---: | :---: | :---: | :---: |
| Initial Production Pipeline | `0.0722` | `0.0738` | `0.1761` | `0.0088` |
| Organiser Baseline (`baseline.py`) | `0.3965` | `0.4051` | `0.1991` | `0.0520` |
| **Promoted R5 Production Pipeline** | **`0.448732`** | **`0.458499`** | **`0.238494`** | **`0.000169`** |

- **Development hits:** `10,617` of `23,156` positive rows (`ceiling = 0.865596`, `45,440` submitted rows).
- **Test submission (`submission/R1_predictions.csv`, `2026-09-03`..`2026-09-30`):** `13,980` rows across `25` stores and `28` dates; passed `evaluate.load_submission` format validation with `0` warnings. *(Hidden test score is evaluated by the organisers.)*

---

## 11A. Dashboard Pages, Alert Workflow & Smart Offers

### Nine Dashboard Pages (`dashboard/app.py`)
1. **Executive Overview:** Chain-wide KPIs, actual workflow counts (High-Priority Alerts, Pending Investigations, Resolved Alerts, Completion Rate), Top-10 stores exposure chart, category breakdown, and pipeline summary.
2. **Store Monitoring:** Store-level D-1 sales vs. inventory chart, zero-sales streak histogram, original R5 alert table, and **Store Comparisons** across all 25 stores (flagged SKUs, revenue exposure, avg streak, resolved alerts).
3. **Product List:** Searchable/filterable Top-20 alert table with workflow status, physical outcome, snooze badge, and one-click **Investigate →** navigation to **Alert Investigation** for the active store, date, and SKU.
4. **Alert Investigation:** Displays product details, D-1 stock, last positive-sales date, zero-sales streak, R5 rank & suspicion score (explicitly labeled as not a probability), alert reason, D-1 sales/inventory chart, status-aware **Recommended Verification Actions**, persistent **Workflow Status** form, **Physical Outcome** form, and a direct **Open in Smart Offers →** link when physically verified and eligible.
5. **Inventory Analytics:** Descriptive historical format trends, category zero-sales rates, and store stock-vs-sales scatter through `D - 1`.
6. **Model Performance:** Public dev-split evaluation (`score.json`) by store and over time.
7. **Business Impact:** `Decimal` (`ROUND_HALF_UP`) daily/annualized exposure and illustrative 25%/50%/75% recovery scenarios with methodology disclaimers.
8. **Manager Actions:** Store-wide physical verification, multi-day snooze controls, and SQLite audit history.
9. **Smart Offers & Promotions:** Full-width workspace for slow-moving SKU screening, 6-card product summary, plain-English recommendation, D-56..D-29 vs. D-28..D-1 chart, interactive discount simulator with unsafe-margin warnings, physical verification, and local promotion approval/rejection logging.

### Smart Offers Eligibility & Margin Safeguards (`src/recommendations/discount_engine.py`)
- **Strict D-1 Windows:** Historical (`D - 56`..`D - 29`) vs. Recent (`D - 28`..`D - 1`) with `>= 14` valid observations per window (missing values are never zero-filled) and positive `D - 1` recorded inventory.
- **Slow-Mover Thresholds:** Historical avg sales `>= 0.5/day`, recent avg sales `> 0/day`, sales decline `>= 30%`, and estimated inventory coverage `>= 14` days.
- **Verification & R5 Gating:** Actionable promotions activate **only** when physical stock is confirmed for the current audit date; unresolved R5 alerts, confirmed stock-outs, and stale prior-date feedback are blocked from activation.
- **Margin-Safe Rules:** Deterministic decline tiers (`5%`–`20%`) clamped to `floor(75% * max_breakeven_pct)` using `Decimal` arithmetic, verifying the rounded discounted price retains `>= 25%` of original unit gross margin. Multibuy offers (**Buy 2 Get 1 Free** at `33.333%`, **Buy 1 Get 1 Free** at `50%`) are offered only if they pass the same margin checks; `promotion_calendar.csv` (`<= D - 1`) and `shelf_life_class` are shown as descriptive context only.

---

## 12. Financial Impact Methodology & Assumptions

- **Estimated Daily Revenue at Risk** (in `agent_alerts.csv` and `ranker.py`): `estimated_daily_demand * unit_price_inr`, using frozen pre-streak demand and `sku_master.csv` unit price.
- **Assumptions & Guardrails:**
  - `estimated_daily_revenue_at_risk` is an **upper-bound daily exposure estimate**, **not** guaranteed revenue recovery.
  - `confidence` (`1 - exp(-raw_stat)`) is a monotonic anomaly-score display transform in `[0, 1]`, **not** a calibrated probability.

---

## 13. AI Usage Disclosure

- **Development & Research Assistants Used:** Antigravity, ChatGPT, Gemini, Claude, and Perplexity were used by the team during brainstorming, code authoring, refactoring, test generation, and documentation.
- **Draft Copilot:** A **Khaali Shelf AI – Retail Operations Copilot** was configured and tested in Gemini Enterprise using static local exports (`agent_knowledge/`), exact instructions (`agent_knowledge/agent_instructions.md`), and setup/verification steps (`agent_knowledge/agent_setup.md`), with no live ERP/POS/dashboard API integration.
- **Manual Confirmation Needed:** Specific external assistant model versions, chat-session prompts, and organisational approval for external data sharing remain subject to team confirmation prior to final submission.

---

## 14. Dependencies, Organiser Code & Licensing

- **Python Packages (`requirements.txt` / `requirements.lock`):** `pandas`, `numpy`, `pyarrow`, `scipy`, `scikit-learn`, `PyYAML`, `streamlit`, `plotly`, `pytest`, `jupyter`. *(Check individual upstream package licenses—typically BSD-3-Clause / MIT / Apache-2.0—if redistributing binaries.)*
- **Reused Team Components:** Dashboard UI theme (`dashboard/theme.py`) and multipage layout patterns were adapted from Team Traxmax's internal UI reference (Maheswari) and integrated with the R5 pipeline and SQLite store.
- **Organiser Files:** `baseline.py`, `evaluate.py`, and synthetic datasets under `data/raw/R1_Phantom_StockOut_Detector/` are provided by the ZENITH 2K26 / TalentAP Mega Hackathon 2026 organisers (`Synthetic data generated`).
- **Repository License:** No top-level `LICENSE` file is currently present in the repository; confirm with the team whether to add one (e.g., MIT) before public release.

---

## 15. Limitations & Known Issues

1. **Missing Store-Days (`1` in dev, `1` in test):**
   - Dev (`2026-06-28 / STR-D7PR`): `0` predictions due to a missing `D - 1` / `D` store-day gap.
   - Test (`2026-09-03 / STR-FYR2`): `0` predictions because `STR-FYR2` had `776` rows on `2026-09-02` (`D - 1`) with **`0` rows having `on_hand_eod > 0`**. No synthetic predictions are fabricated.
2. **Local Persistence Only:** Manager verification, workflow statuses, snoozes, and Smart Offers approvals are stored locally in SQLite (`data/processed/manager_feedback.db`) and do not update live retail prices, ERP systems, or retrain the R5 model.
3. **Smart Offers Heuristics & Context:** Discount tiers are deterministic margin-safe heuristics (not price-elasticity optimizations); historical promo lift and `promotion_calendar.csv` context are descriptive associations only, and `shelf_life_class` is contextual metadata rather than an expiry date.
4. **Copilot Scope:** Static 7-day dev snapshot (`2026-08-27`–`2026-09-02`) only; external data-sharing permission is unconfirmed.
5. **Runtime & Future Enhancements:** Full-history pandas `GroupBy.rolling("28D")` takes ~32–34s on 7.97M rows. Future work includes optional ERP/POS write-back connectors, live Gemini API integration, and automated daily batch scheduling.

---

## 16. Submission Structure & Reproduction

The validated team archive (`zenith_rt01_submission.zip`) follows the organiser specification:
```text
zenith_rt01_submission.zip
├── README.md
├── .gitignore
├── submission/
│   ├── R1_predictions.csv          # Test predictions (2026-09-03..2026-09-30, 13,980 rows)
│   └── R1_predictions_dev.csv      # Dev predictions (2026-06-04..2026-09-02, 45,440 rows)
└── FULL_CODE/
    ├── config/
    ├── dashboard/
    ├── scripts/
    ├── src/
    ├── tests/
    ├── requirements.txt
    ├── README.md
    └── .gitignore
```
*(Note: After updating `README.md`, regenerate `zenith_rt01_submission.zip` if you need the archive to include the latest `README.md`.)*
