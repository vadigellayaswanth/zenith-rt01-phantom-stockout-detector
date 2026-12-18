# Khaali Shelf — RT-01: The Phantom Stock-Out Detector

**Event:** ZENITH 2K26 (Track RT-01)  
**Team:** Team Traxmax  
**Repository:** `zenith-rt01-phantom-stockout-detector`

---

## 1. Project Overview, Problem & Solution

### The Problem: Invisible Shelf Stock-Outs
In automated retail replenishment, ERP/POS systems trigger reorders only when **system-recorded** on-hand inventory (`on_hand_eod`) drops below reorder thresholds. When physical shelf stock disappears due to theft, damage, receiving errors, or misplacement in the wrong aisle—while the system still records `on_hand_eod > 0`—reordering never triggers. Sales quietly fall to zero, shelves remain empty, and stores incur invisible revenue exposure.

Store managers also face a strict operational budget of **at most 20 physical shelf audits per store per day**. Flagging slow-moving items or chain-wide delisted products wastes staff time and crowds out genuine phantom stock-outs.

### Objectives & Solution
**Khaali Shelf** is an explainable, strictly leak-free **statistical** anomaly detection and retail operations system (not a black-box trained ML classifier) built for 25 retail stores. Its core **R5** detection engine identifies phantom stock-outs and misplaced inventory using strictly prior-day (`D - 1`) data and ranks up to **20 high-priority SKUs per store-day**.

Beyond the competition pipeline, the repository delivers:
- **9-Page Interactive Operations Dashboard** (`dashboard/app.py`, `dashboard/theme.py`, `dashboard/feedback_store.py`) with one-click investigation, persistent SQLite audit/workflow tracking, and multi-day snooze controls.
- **Smart Discount & Offer Recommendation Engine** (`src/recommendations/discount_engine.py`): an independent, `D - 1`, margin-protected slow-mover extension activated only after manager physical stock verification.
- **Gemini Enterprise AI Retail Operations Copilot** (`agent_knowledge/`): a static, read-only, file-grounded assistant documented for reproducible setup and testing.
- **5-Round Controlled Ablation Framework** (`scripts/experiment_detector.py`): reproducible experiments explaining every design choice from baseline to R5.

### Key Innovations
1. **Frozen Pre-Streak Demand (`[S - 28D, S)`):** Freezes baseline non-promotional demand before a zero-sales streak begins so ongoing zero-sales days never dilute expected demand.
2. **Strict `D - 1` Calendar Alignment:** Requires an exact 1-calendar-day lag (`prev_date == D - 1`), never substituting `D - 2` or peeking at `D`.
3. **Overdispersion-Adjusted `raw_stat`:** Normalizes missed demand by `max(1.0, effective_std / sqrt(expected_demand))` to temper false positives on erratic/intermittent SKUs.
4. **3-Day Cross-Store Delisting Downweighting (`[D - 3D, D)`):** Multiplies `raw_stat` by `(1 - share)` when `>= 90%` of active stores show zero sales, cutting delisted decoy flags by **99.68%** without hard-filtering genuine store-level issues.
5. **Margin-Safe Smart Offers Extension:** Combines slow-mover detection with `Decimal` arithmetic (`>= 25%` unit margin retention) and physical verification gating.

---

## 2. Glossary of Abbreviations & Technical Terms

| Term / Abbreviation | Full Form / Meaning |
| :--- | :--- |
| **RT-01** | ZENITH 2K26 Retail Track 01 (*The Phantom Stock-Out Detector*). |
| **R5** | Round 5 promoted statistical detection configuration (`min_streak=5`, frozen `[S - 28D, S)` overall demand, `raw_stat` ranking, 3-day `90%` cross-store downweighting). |
| **SKU** | Stock Keeping Unit — unique product identifier (e.g., `SKU-TCWBR0`). |
| **D / D - 1** | Audit/alert business date `D` and the strictly prior calendar day `D - 1`. |
| **S** | Start date of an uninterrupted zero-sales streak (`units_sold == 0`). |
| **EOD (`on_hand_eod`)** | End-of-Day system-recorded inventory units. |
| **ERP / POS** | Enterprise Resource Planning / Point of Sale systems. |
| **`raw_stat`** | Unbounded statistical phantom stock-out score used for Top-20 ranking. |
| **`confidence`** | Monotonic display transform `1 - exp(-raw_stat)` in `[0, 1]` (**suspicion score**, not a calibrated probability). |
| **Precision@20** | Primary competition metric: fraction of Top-20 flagged store-day SKUs that are true phantom/misplaced stock-outs. |
| **Decoy / Delisted** | Chain-wide discontinued or inactive SKU (`>= 90%` cross-store zero-sales) that mimics a stock-out. |
| **BOGO / B2G1** | Buy 1 Get 1 Free (50% effective discount) / Buy 2 Get 1 Free (33.333% effective discount). |

---

## 3. Dataset Description & Technology Stack

### Organiser Datasets
Stored under `data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data/` (excluded from Git via `.gitignore`):

| File | Description & Key Fields | Used in R5 Predictions? | Used in Smart Offers? |
| :--- | :--- | :---: | :---: |
| `daily_sales_inventory.parquet` | Daily store–SKU `date`, `store_id`, `sku_id`, `units_sold`, `on_hand_eod`, `on_promo` (~7.97M rows) | **Yes** | **Yes** (`<= D - 1`) |
| `sku_master.csv` | `sku_id`, `sku_name`, `category`, `sub_category`, `brand`, `unit_price_inr`, `unit_cost_inr`, `shelf_life_class` | **Yes** | **Yes** |
| `store_master.csv` | 25 stores (`store_id`, `store_name`, `format`, `city`, `state`, `region`, `opening_date`) | **Yes** | **Yes** |
| `promotion_calendar.csv` | Scheduled promotions (`promo_type`, `scope_level`, `store_scope`, `start_date`, `end_date`, `discount_pct`) | Loaded/validated | **Yes** (`<= D - 1` context) |
| `holiday_calendar.csv` | Holiday calendar reference | Loaded/validated | No |
| `dev_truth.csv` / `dev_labels.csv` | Public development ground-truth labels (`2026-06-04`..`2026-09-02`, 13 dev stores) | **Never** | **Never** |

### Technology Stack
| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Core Data & Math** | Python `3.13.14`, `pandas`, `numpy`, `pyarrow`, `scipy`, `Decimal` | Vectorized `D - 1` Parquet queries, rolling demand, statistical scoring, exact monetary rounding. |
| **Configuration & Testing** | `PyYAML`, `pytest`, `streamlit.testing.v1.AppTest` | Configuration schema and 92 automated unit/integration/UI tests. |
| **Dashboard & Charts** | `streamlit`, `plotly` | 9-page interactive retail operations UI and D-1 evidence visualizations. |
| **Local Persistence** | `sqlite3` (`data/processed/manager_feedback.db`) | Isolated local tables for physical verification, workflow tracking, and promotion approvals. |
| **Static AI Copilot** | Gemini Enterprise (`agent_knowledge/`) | Read-only prompt-based retail operations copilot grounded in exported CSV/Markdown snapshots. |

---

## 4. System Architecture & R5 Algorithm Workflow

### High-Level Architecture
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

### Detailed R5 Detection Workflow
```mermaid
flowchart LR
    S1["1. Load & Validate<br/>No NaN zero-fill"] --> S2["2. Frozen Demand<br/>[S-28D, S), on_promo!=1, >=7d"]
    S2 --> S3["3. Strict D-1 Shift<br/>prev_date == D-1<br/>on_hand > 0, streak >= 5"]
    S3 --> S4["4. Overdispersion<br/>raw_stat = (demand * streak) / dispersion"]
    S4 --> S5["5. 3D Cross-Store<br/>If zero_share >= 0.90:<br/>raw_stat *= (1 - share)"]
    S5 --> S6["6. Top-20 Rank<br/>Sort raw_stat desc<br/>Cap 20 / store-day"]
```

---

## 5. R5 Detection Methodology, Formulas & Worked Example

### Algorithmic Steps & Mathematical Formulas (`src/pipeline.py`, `src/demand_estimation/estimator.py`, `src/detection/phantom_detector.py`, `src/ranking/ranker.py`)
1. **Frozen Pre-Streak Demand (`[S - 28D, S)`):** For each uninterrupted zero-sales streak starting at `S`, `expected_demand` ($\mu$) and `demand_std` ($\sigma$) are computed over `[S - 28 days, S)` (`closed="left"`), excluding promotional days (`on_promo == 1`) and `NaN` rows, requiring `>= 7` valid days. Values are frozen at `S` across the entire streak.
2. **Strict `D - 1` Alignment:** For alert date `D`, `zero_sales_streak` ($L$) and `on_hand_eod` are shifted strictly from `D - 1` (`prev_date == D - 1`). Missing `D - 1` rows yield `streak = 0` and `on_hand_eod = NaN` (`D - 2` is never substituted).
3. **Eligibility & Overdispersion-Adjusted Scoring:** Requires `prior_on_hand > 0`, `prior_streak >= 5`, and `expected_demand > 0`:
   $$\text{dispersion} = \max\!\left(1.0,\ \frac{\text{effective\_std}}{\sqrt{\mu}}\right), \qquad \text{raw\_stat} = \frac{\mu \times L}{\text{dispersion}}$$
4. **3-Day Rolling Cross-Store Downweighting (`[D - 3D, D)`):** Computes `cross_store_activity` ($s_3$), the fraction of active store-days (`units_sold.notna()`) with zero sales over `[D - 3D, D)`. If $s_3 \ge 0.90$:
   $$\text{raw\_stat}_{\text{adj}} = \text{raw\_stat} \times (1.0 - s_3)$$
5. **Confidence Display Transform (Suspicion Score):**
   $$\text{confidence} = \operatorname{round}\!\left(1 - e^{-\text{raw\_stat}},\, 4\right) \in [0, 1]$$
   > **Disclaimer:** `confidence` is a monotonic anomaly-score transform for UI display—**not** a calibrated probability of a true phantom stock-out.
6. **Top-20 Deterministic Ranking:** Sorted descending by `raw_stat` per `(date, store_id)` (tie-breaking on `suspicion_score` desc, `zero_sales_streak` desc, `sku_id` asc), capped at `20`.

### Threshold Justification (Ablation-Backed)
- `min_streak = 5`: Balances false positives from normal 1–3 day slow-mover gaps against catching real phantom stock-outs early (outperformed `min_streak = 1, 3, 7, 10` in `scripts/experiment_detector.py`).
- `window_days = 28, min_history_days = 7`: Captures four full weekly cycles before `S` while keeping cold-start coverage high.
- `cross_store_zero_threshold = 0.90` (downweight vs. hard filter): Suppresses chain-wide delisted decoys without dropping genuine local stock-outs.

### Verified Worked Example (`agent_alerts.csv`)
- **Store / Date / SKU:** `STR-FYR2` | `2026-09-02` | `SKU-TCWBR0` (*Rasoi Rang Mustard Seeds (Rai) 100 g*) — **R5 Rank #1**
- **Observed `D - 1` Inputs:** `recorded_inventory = 63` units, `zero_sales_streak = 58` days, `estimated_daily_demand = 5.1071` units/day, `unit_price = INR 25.00`, `cross_store_activity = 0.3067` (`30.67% < 90%`, so no delisting downweight).
- **Calculated Outputs:**
  - Unadjusted numerator: `5.1071 * 58 = 296.2118` (high `raw_stat`, giving `confidence = 1 - exp(-raw_stat) = 1.0000`).
  - Estimated daily revenue exposure: `5.1071 * 25.00 = INR 127.68/day` (upper-bound exposure, not guaranteed recovery).

---

## 6. Verified Development Evaluation Results

Evaluated on the **public development window** (`2026-06-04` to `2026-09-02`, `1,183` scored store-days across `13` dev stores) using the organiser's `evaluate.py` and `dev_truth.csv` (`score.json`). **Hidden competition test labels are not available and have never been accessed.**

| Model | Precision@20 | Row Recall | Episode Recall | Delisted Decoy Share |
| :--- | :---: | :---: | :---: | :---: |
| Initial Production Pipeline | `0.0722` | `0.0738` | `0.1761` | `0.0088` (`0.88%`) |
| Organiser Baseline (`baseline.py`) | `0.3965` | `0.4051` | `0.1991` | `0.0520` (`5.20%`) |
| **Promoted R5 Production Pipeline** | **`0.448732`** | **`0.458499`** | **`0.238494`** | **`0.000169`** (`0.0169%`) |
| **R5 vs. Organiser Baseline** | **`+5.22 pp`** (`+13.17%` rel.) | **`+5.34 pp`** (`+13.18%` rel.) | **`+3.94 pp`** (`+19.79%` rel.) | **`-5.18 pp`** (`99.68%` reduction) |

- **Development Hits:** `10,617` of `23,156` positive truth rows (`ceiling = 0.865596`, `45,440` submitted rows).
- **Test Submission (`submission/R1_predictions.csv`, `2026-09-03`..`2026-09-30`):** `13,980` rows across `25` stores and `28` dates; passed `evaluate.load_submission` format validation with `0` warnings. *(Hidden test score is evaluated by the organisers.)*

---

## 7. Nine Dashboard Pages, Workflows, Smart Offers & Gemini Copilot

### Nine Dashboard Pages (`dashboard/app.py`)
1. **Executive Overview:** Chain-wide KPIs, actual SQLite workflow counts (**High-Priority Alerts**, **Pending Investigations**, **Resolved Alerts**, **Completion Rate**), Top-10 stores exposure chart, category breakdown, and pipeline diagram.
2. **Store Monitoring:** Store `D - 1` sales vs. inventory chart, zero-sales streak histogram, original R5 alert table, and **Store Comparisons** across all 25 stores (flagged SKUs, revenue exposure, avg streak, resolved alerts).
3. **Product List:** Searchable/filterable Top-20 alert table with colored workflow badges, audit-date-scoped physical outcomes, snooze badges, and one-click **Investigate →** navigation to **Alert Investigation** for the active store, date, and SKU.
4. **Alert Investigation:** Displays product details, `D - 1` stock, last positive-sales date, zero-sales streak, **R5 Rank / Suspicion Score** (labeled as not a probability), alert reason, `D - 1` chart, status-aware **Recommended Verification Actions**, separate **Workflow Status** and **Physical Outcome** forms, and **Open in Smart Offers →** when physically verified and eligible.
5. **Inventory Analytics:** Descriptive historical format trends, category zero-sales rates, and store stock-vs-sales scatter through `D - 1`.
6. **Model Performance:** Public dev-split evaluation (`score.json`) by store and over time.
7. **Business Impact:** `Decimal` (`ROUND_HALF_UP`) daily/annualized exposure (`daily_exposure * 365`) and illustrative 25%/50%/75% recovery scenarios with methodology disclaimers.
8. **Manager Actions:** Store-wide physical verification, multi-day snooze controls (`1`, `3`, `7` days), and SQLite audit history.
9. **Smart Offers & Promotions:** Full-width workspace for slow-moving SKU screening, 6-card product summary, plain-English recommendation, `D - 56..D - 29` vs. `D - 28..D - 1` chart, interactive discount simulator with unsafe-margin warnings, physical verification, and local promotion approval/rejection logging.

### Alert Investigation & SQLite Persistence (`dashboard/feedback_store.py`)
Three isolated SQLite tables in `data/processed/manager_feedback.db` (all queries parameterized with `?`):
- **`manager_feedback`:** Physical verification outcomes (`Pending investigation`, `Physical shelf stock-out confirmed`, `Stock physically available`, `Inventory discrepancy confirmed`, `Other issue identified`) scoped to `(store_id, sku_id, audit_date)`, plus multi-day `snooze_until` carry-over.
- **`alert_workflow_status`:** Operational workflow tracking (`Pending`, `Under Investigation`, `Resolved`, `Closed–False Positive`) kept separate from physical outcomes.
- **`promotion_decisions`:** Local promotion approvals/rejections (`Pending review`, `Approved`, `Rejected`)—does not modify live retail prices or ERP systems.

### Smart Offers & Margin Protection (`src/recommendations/discount_engine.py`)
- **Strict `D - 1` Windows:** Historical (`D - 56`..`D - 29`) vs. Recent (`D - 28`..`D - 1`) via filtered PyArrow Parquet queries; requires `>= 14` valid observations per window (missing values are never zero-filled) and positive `D - 1` stock.
- **Slow-Mover Eligibility:** Historical avg `>= 0.5/day`, recent avg `> 0/day`, sales decline `>= 30%`, and inventory coverage `>= 14` days.
- **Verification & R5 Gating:** Actionable offers activate **only** when `Stock physically available` is logged for the current audit date; unresolved R5 phantom alerts, confirmed stock-outs, and stale prior-date feedback are blocked.
- **Margin Safeguards (`Decimal` arithmetic):** Deterministic decline tiers (`5%`–`20%`) clamped to `floor(75% * max_breakeven_pct)`, verifying the rounded discounted price retains `>= 25%` of original unit gross margin. **Buy 2 Get 1 Free** (`33.333%`) and **Buy 1 Get 1 Free** (`50%`) are offered only when they pass the same margin checks; `promotion_calendar.csv` (`<= D - 1`) and `shelf_life_class` are descriptive context only.

### Gemini Enterprise AI Copilot (`agent_knowledge/`)
- **Setup:** Prompt-based chat agent (**Khaali Shelf AI – Retail Operations Copilot**, configured on Gemini Enterprise with Gemini Flash 3.8 as reported by the team) using static uploads (`agent_knowledge.md`, `agent_alerts.csv`, `agent_store_summary.csv`), exact system instructions (`agent_knowledge/agent_instructions.md`), and setup/verification steps (`agent_knowledge/agent_setup.md`).
- **Sidebar External Navigation (`GEMINI_AGENT_URL`):** The dashboard sidebar includes an **AI Retail Copilot** link (`st.link_button`) that opens the Gemini Enterprise agent in a new browser tab when `GEMINI_AGENT_URL` is configured (via PowerShell or gitignored `.env`; see `.env.example`). This is **external browser navigation only**—not a live API integration—and never sends dashboard data, store IDs, SKUs, inventory, predictions, or manager feedback to Gemini. Authorized Gemini Enterprise workspace access may be required to open the external link.
- **Capabilities & Guardrails:** Read-only Top-20 briefings, R5 alert explanations, `ROUND_HALF_UP` exposure math, English/Telugu/Hindi support, strict refusal of fabricated SKUs/out-of-window dates (`agent_demo_questions.md`), and **no** live ERP/POS/dashboard API integration.

---

## 8. Project Structure

```text
zenith-rt01-phantom-stockout-detector/
├── .streamlit/config.toml            # Streamlit configuration
├── agent_knowledge/                  # Gemini Copilot docs, instructions, setup & demo Q&A
├── config/config.yaml                # Legacy initial scaffold config (not used by R5)
├── dashboard/                        # 9-page Streamlit UI, theme CSS, SQLite store
├── data/                             # Raw organiser datasets (gitignored) & local SQLite DB
├── experiments/                      # 5-round detector ablation scores (gitignored)
├── scripts/                          # Ablation runner, benchmark, & knowledge CSV exporter
├── src/
│   ├── data_processing/loader.py     # Dataset loading & schema validation
│   ├── demand_estimation/estimator.py# Frozen pre-streak demand estimation
│   ├── detection/phantom_detector.py # R5 D-1 scoring & 3D cross-store downweighting
│   ├── ranking/ranker.py             # Deterministic Top-20 per store-day ranker
│   ├── recommendations/discount_engine.py # Independent Smart Offers & margin engine
│   └── pipeline.py                   # End-to-end R5 orchestrator
├── submission/                       # Official R1_predictions.csv & R1_predictions_dev.csv
├── tests/                            # 92 automated unit, integration, and AppTest checks
├── requirements.txt                  # Core dependency version ranges
├── requirements.lock                 # Exact 119-package environment lockfile
└── score.json                        # Official organiser evaluate.py dev results
```

---

## 9. Installation, Execution & Testing

### Prerequisites & Installation
- **Verified Python Version:** Python `3.13.14` (compatible with Python `>= 3.9` required by `evaluate.py`).
- **Environment Variables:** Core pipeline and tests require **no** environment variables or API keys. Optionally set `GEMINI_AGENT_URL` (see `.env.example`) to enable the sidebar **Open AI Copilot** external link in the dashboard:
  ```powershell
  $env:GEMINI_AGENT_URL = "https://vertexaisearch.cloud.google.com/u/0/home/cid/<workspace-id>/r/agent/<agent-id>/session/-?hl=en_US"
  ```
  *(Alternatively, place `GEMINI_AGENT_URL=...` in a local gitignored `.env` file. Authorized Gemini Enterprise access may be required.)*

```powershell
# 1. Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install exact pinned dependencies (recommended for reproduction)
pip install -r requirements.lock

# Or install minimal version ranges
pip install -r requirements.txt
```

### Generate Predictions & Evaluate
```powershell
# Development predictions (2026-06-04 to 2026-09-02)
.\.venv\Scripts\python.exe -c "from src.pipeline import run_detection_pipeline; run_detection_pipeline('data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data', '2026-06-04', '2026-09-02', output_path='submission/R1_predictions_dev.csv', top_n=20)"

# Test predictions (2026-09-03 to 2026-09-30)
.\.venv\Scripts\python.exe -c "from src.pipeline import run_detection_pipeline; run_detection_pipeline('data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data', '2026-09-03', '2026-09-30', output_path='submission/R1_predictions.csv', top_n=20)"

# Official organiser evaluation (public dev split)
.\.venv\Scripts\python.exe data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/evaluate.py --submission submission/R1_predictions_dev.csv --truth data/raw/R1_Phantom_StockOut_Detector/R1_Phantom_StockOut_Detector/data/dev_truth.csv
```

### Regenerate Knowledge CSVs & Launch Dashboard (Fresh Clone)
*(Derived CSVs in `agent_knowledge/` are excluded from Git; run the exporter once after placing the raw dataset before launching the dashboard.)*
```powershell
.\.venv\Scripts\python.exe scripts/export_agent_knowledge.py
.\.venv\Scripts\streamlit.exe run dashboard/app.py
```

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
- **Verified Test Result:** **`92 passed, 0 failed`** in `13.41s` across all 8 test modules (`test_loader.py`, `test_demand_estimator.py`, `test_phantom_detector.py`, `test_ranker.py`, `test_pipeline.py`, `test_structure.py`, `test_dashboard_phase3.py`, `test_discount_engine.py`).

---

## 10. Security, AI Usage, Attribution & Limitations

### Security Practices
- Parameterized `?` SQLite queries across `dashboard/feedback_store.py`; `html.escape` for dynamic UI text; zero `eval`/`exec`/`pickle` calls; `.streamlit/secrets.toml`, `*.db`, `data/raw/*`, `backups/`, and `*.zip` excluded in `.gitignore`.

### AI Usage, Attribution & Dependencies
- **AI Assistants Used:** Antigravity, ChatGPT, Gemini, Claude, and Perplexity were used for brainstorming, code authoring, refactoring, test generation, and documentation.
- **Draft Copilot:** **Khaali Shelf AI – Retail Operations Copilot** configured in Gemini Enterprise using static local exports (`agent_knowledge/`), with no live ERP/POS/dashboard API integration.
- **Reused Team Components:** Dashboard UI theme (`dashboard/theme.py`) and multipage layout patterns were adapted from Team Traxmax's UI reference (Maheswari).
- **Organiser Files & Licenses:** `baseline.py`, `evaluate.py`, and synthetic datasets are provided by the ZENITH 2K26 / TalentAP Mega Hackathon 2026 organisers. Upstream Python packages (`requirements.lock`) carry their respective open-source licenses (BSD-3-Clause / MIT / Apache-2.0); no top-level `LICENSE` file is currently in the repository.

### Limitations & Future Scope
1. **Missing Store-Days (`1` dev, `1` test):** `2026-06-28 / STR-D7PR` (missing `D - 1` gap) and `2026-09-03 / STR-FYR2` (`776` rows on `2026-09-02` with `0` having `on_hand_eod > 0`) produce `0` predictions; no synthetic predictions are fabricated.
2. **Local Persistence Only:** Manager verification, workflow statuses, snoozes, and Smart Offers approvals are saved locally in SQLite and do not update live ERP/POS systems or retrain R5.
3. **Heuristic & Contextual Boundaries:** Smart Offers uses deterministic margin-safe heuristics (not elasticity optimization); `promotion_calendar.csv` and promo lift are descriptive associations only; `shelf_life_class` is context, not an expiry date; `estimated_daily_revenue_at_risk` is upper-bound exposure, not guaranteed recovery.
4. **Legacy Stubs & Runtime:** `src/evaluation/metrics.py` and `filter_snoozed_skus` / `get_top_k_per_store` in `src/ranking/ranker.py` remain `NotImplementedError` stubs; full-history rolling on 7.97M rows takes ~32–34s.
5. **Future Scope:** Optional ERP/POS write-back connectors, live Gemini API integration, automated daily batch scheduling, and modularizing `dashboard/app.py` into per-page modules.
