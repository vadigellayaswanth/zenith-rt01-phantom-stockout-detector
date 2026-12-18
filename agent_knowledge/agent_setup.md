# Khaali Shelf AI – Gemini Enterprise Setup & Verification Guide

## 1. Agent Configuration

| Setting | Value |
| :--- | :--- |
| **Agent Name** | Khaali Shelf AI – Retail Operations Copilot |
| **Platform** | Gemini Enterprise |
| **Agent Type** | Prompt-based chat agent (static knowledge-grounded) |
| **Selected Model** | Gemini Flash 3.8 *(as reported by the team)* |
| **External Connectors / Live APIs** | None (no ERP, POS, or live dashboard integration) |

---

## 2. Reproducible Setup Steps

1. Open **Gemini Enterprise** and create a new prompt-based chat agent named **`Khaali Shelf AI – Retail Operations Copilot`**.
2. Select the model configured by the team (**Gemini Flash 3.8**).
3. Regenerate or verify the static knowledge files (optional, if starting from raw pipeline outputs):
   ```powershell
   .\.venv\Scripts\python.exe scripts/export_agent_knowledge.py
   ```
4. Upload the following three static knowledge files from `agent_knowledge/`:
   - `agent_knowledge/agent_knowledge.md`
   - `agent_knowledge/agent_alerts.csv`
   - `agent_knowledge/agent_store_summary.csv`
5. Paste the exact system instructions from `agent_knowledge/agent_instructions.md` into the agent's instruction field.
6. Leave all external enterprise connectors, tool integrations, and write-back actions disabled.

---

## 3. Verification & Testing (`agent_demo_questions.md`)

Validate the configured agent against all 10 scenarios in `agent_knowledge/agent_demo_questions.md`, including:

- **Product Retrieval Tests (Q1–Q4, Q7):** Confirm accurate store/date lookup (`STR-FYR2` on `2026-09-02`, top-ranked `SKU-TCWBR0`, `SKU-O2OTM5`, `SKU-OR105F`), preservation of original R5 rankings, and accurate `cross_store_activity` reporting (`SKU-1B0XJO` at `0.0400`).
- **Financial Verification Tests (Q1, Q6):** Confirm daily revenue exposure (`INR 9,804.40/day` for `STR-FYR2` on `2026-09-02`), cross-checking against `agent_store_summary.csv`, `ROUND_HALF_UP` two-decimal arithmetic, and explicit labeling of annualized/recovery figures as hypothetical illustrations rather than guaranteed recovery.
- **Guardrail & Refusal Tests (Q5, Q8–Q10):** Confirm that `confidence` is explained as an anomaly score (not a calibrated probability), fabricated SKUs (`SKU-FAKE99`) and out-of-window dates (`2026-09-15`) are refused without guessing, and `dev_truth.csv` ground-truth labels are never exposed or fabricated.

---

## 4. Static Snapshot Limitations & Read-Only Guardrails

- **Static Snapshot Window:** Knowledge files cover `2026-08-27` through `2026-09-02` (`25` stores, `3,500` alerts, `175` store-days) using strictly `D - 1` inputs.
- **Read-Only Assistant:** The agent cannot modify inventory records, trigger replenishment orders, update retail prices, or connect to live ERP/POS/dashboard systems.
- **Human Verification Required:** All physical shelf checks, backroom inspections, and inventory adjustments require authorized store staff verification.
