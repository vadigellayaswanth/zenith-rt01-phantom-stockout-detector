"""Financial impact calculations and SQLite manager feedback store for Khaali Shelf."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sqlite3
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEEDBACK_DB_PATH = PROJECT_ROOT / "data" / "processed" / "manager_feedback.db"

STATUS_OPTIONS: tuple[str, ...] = (
    "Pending investigation",
    "Physical shelf stock-out confirmed",
    "Stock physically available",
    "Inventory discrepancy confirmed",
    "Other issue identified",
)

SNOOZE_OPTIONS: tuple[str, ...] = (
    "No snooze",
    "Snooze 1 day",
    "Snooze 3 days",
    "Snooze 7 days",
    "Remove snooze",
)

PROMO_DECISION_OPTIONS: tuple[str, ...] = (
    "Pending review",
    "Approved",
    "Rejected",
)

WORKFLOW_STATUS_OPTIONS: tuple[str, ...] = (
    "Pending",
    "Under Investigation",
    "Resolved",
    "Closed–False Positive",
)

RESOLVED_WORKFLOW_STATUSES: frozenset[str] = frozenset(
    {"Resolved", "Closed–False Positive"}
)

DAYS_PER_YEAR = Decimal("365")
TWO_PLACES = Decimal("0.01")


def _quantize_currency(value: Decimal) -> Decimal:
    """Round a Decimal monetary value to 2 decimal places using ROUND_HALF_UP."""
    return value.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def compute_financial_impact(
    store_day_alerts: pd.DataFrame,
    recovery_rate_pct: int | float = 50,
) -> dict[str, Decimal]:
    """Compute store-day and annualized revenue exposure using Decimal ROUND_HALF_UP.

    Source ``estimated_daily_revenue_at_risk`` values in ``agent_alerts.csv`` are
    pre-rounded to 2 decimal places (from ``expected_demand * unit_price``).
    Summing across unique flagged SKUs preserves exact parity with
    ``agent_store_summary.csv``.
    """
    if store_day_alerts.empty:
        zero = Decimal("0.00")
        return {
            "daily_exposure": zero,
            "annualized_exposure": zero,
            "scenario_25": zero,
            "scenario_50": zero,
            "scenario_75": zero,
            "selected_recovery": zero,
        }

    unique_skus = store_day_alerts.drop_duplicates(subset=["sku_id"])
    daily_exposure = Decimal("0.00")
    for _, row in unique_skus.iterrows():
        rev_val = row.get("estimated_daily_revenue_at_risk")
        if pd.notna(rev_val):
            daily_exposure += Decimal(str(rev_val))
        else:
            demand = row.get("estimated_daily_demand")
            price = row.get("unit_price")
            if pd.notna(demand) and pd.notna(price):
                daily_exposure += _quantize_currency(
                    Decimal(str(demand)) * Decimal(str(price))
                )

    daily_exposure = _quantize_currency(daily_exposure)
    annualized_exposure = _quantize_currency(daily_exposure * DAYS_PER_YEAR)
    rate_decimal = Decimal(str(recovery_rate_pct)) / Decimal("100")

    return {
        "daily_exposure": daily_exposure,
        "annualized_exposure": annualized_exposure,
        "scenario_25": _quantize_currency(annualized_exposure * Decimal("0.25")),
        "scenario_50": _quantize_currency(annualized_exposure * Decimal("0.50")),
        "scenario_75": _quantize_currency(annualized_exposure * Decimal("0.75")),
        "selected_recovery": _quantize_currency(annualized_exposure * rate_decimal),
    }


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection, ensuring the parent directory exists."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_feedback_db(db_path: Path = DEFAULT_FEEDBACK_DB_PATH) -> None:
    """Initialize the local SQLite manager feedback table if it does not exist."""
    with closing(_connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS manager_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                store_id TEXT NOT NULL,
                sku_id TEXT NOT NULL,
                audit_date TEXT NOT NULL,
                status TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                snooze_until TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_feedback_store_sku
            ON manager_feedback (store_id, sku_id, id DESC)
            """
        )
        conn.commit()


def compute_snooze_until(
    audit_date: str,
    snooze_action: str,
    existing_snooze_until: str | None = None,
) -> str | None:
    """Calculate snooze expiry date (YYYY-MM-DD) relative to ``audit_date``."""
    if snooze_action == "Remove snooze":
        return None
    if snooze_action == "No snooze":
        return existing_snooze_until

    days_map = {
        "Snooze 1 day": 1,
        "Snooze 3 days": 3,
        "Snooze 7 days": 7,
    }
    if snooze_action not in days_map:
        raise ValueError(f"Unsupported snooze action: {snooze_action!r}")

    expiry = pd.Timestamp(audit_date).normalize() + pd.Timedelta(
        days=days_map[snooze_action]
    )
    return expiry.strftime("%Y-%m-%d")


def is_snooze_active(snooze_until: str | None, audit_date: str) -> bool:
    """Return True when a snooze is active for ``audit_date`` (strictly before expiry)."""
    if snooze_until is None or pd.isna(snooze_until):
        return False
    snooze_str = str(snooze_until).strip()
    if not snooze_str:
        return False
    return str(audit_date) < snooze_str


def save_manager_feedback(
    store_id: str,
    sku_id: str,
    audit_date: str,
    status: str,
    notes: str = "",
    snooze_action: str = "No snooze",
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> dict[str, Any]:
    """Persist a manager investigation action and optional snooze in SQLite."""
    if status not in STATUS_OPTIONS:
        raise ValueError(f"Invalid status: {status!r}")

    init_feedback_db(db_path)
    latest_map = get_latest_feedback_map(store_id, db_path=db_path)
    existing_snooze = latest_map.get(sku_id, {}).get("snooze_until")
    snooze_until = compute_snooze_until(audit_date, snooze_action, existing_snooze)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with closing(_connect(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO manager_feedback (
                store_id, sku_id, audit_date, status, notes, created_at, snooze_until
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(store_id),
                str(sku_id),
                str(audit_date),
                status,
                notes.strip(),
                created_at,
                snooze_until,
            ),
        )
        conn.commit()

    return {
        "store_id": store_id,
        "sku_id": sku_id,
        "audit_date": audit_date,
        "status": status,
        "notes": notes.strip(),
        "created_at": created_at,
        "snooze_until": snooze_until,
    }


def get_latest_feedback_map(
    store_id: str,
    audit_date: str | None = None,
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> dict[str, dict[str, Any]]:
    """Return the latest feedback record keyed by ``sku_id`` for ``store_id``.

    When ``audit_date`` is provided, physical investigation outcomes are strictly
    scoped to ``(store_id, sku_id, audit_date)``, while any active multi-day
    snooze from an earlier audit date is preserved on ``snooze_until``.
    """
    init_feedback_db(db_path)
    with closing(_connect(db_path)) as conn:
        if audit_date is None:
            rows = conn.execute(
                """
                SELECT f.store_id, f.sku_id, f.audit_date, f.status, f.notes,
                       f.created_at, f.snooze_until
                FROM manager_feedback f
                INNER JOIN (
                    SELECT sku_id, MAX(id) AS max_id
                    FROM manager_feedback
                    WHERE store_id = ?
                    GROUP BY sku_id
                ) latest ON f.id = latest.max_id
                """,
                (str(store_id),),
            ).fetchall()
            return {row["sku_id"]: dict(row) for row in rows}

        audit_rows = conn.execute(
            """
            SELECT f.store_id, f.sku_id, f.audit_date, f.status, f.notes,
                   f.created_at, f.snooze_until
            FROM manager_feedback f
            INNER JOIN (
                SELECT sku_id, MAX(id) AS max_id
                FROM manager_feedback
                WHERE store_id = ? AND audit_date = ?
                GROUP BY sku_id
            ) latest ON f.id = latest.max_id
            """,
            (str(store_id), str(audit_date)),
        ).fetchall()
        result: dict[str, dict[str, Any]] = {row["sku_id"]: dict(row) for row in audit_rows}

        # Preserve active multi-day snoozes across audit dates without leaking stale status
        snooze_rows = conn.execute(
            """
            SELECT f.sku_id, f.snooze_until
            FROM manager_feedback f
            INNER JOIN (
                SELECT sku_id, MAX(id) AS max_id
                FROM manager_feedback
                WHERE store_id = ?
                GROUP BY sku_id
            ) latest ON f.id = latest.max_id
            WHERE f.snooze_until IS NOT NULL AND f.snooze_until != ''
            """,
            (str(store_id),),
        ).fetchall()
        for srow in snooze_rows:
            sku_id = srow["sku_id"]
            su = srow["snooze_until"]
            if is_snooze_active(su, str(audit_date)):
                if sku_id in result:
                    if not result[sku_id].get("snooze_until"):
                        result[sku_id]["snooze_until"] = su
                else:
                    result[sku_id] = {
                        "store_id": str(store_id),
                        "sku_id": sku_id,
                        "audit_date": str(audit_date),
                        "status": "Pending investigation",
                        "notes": "",
                        "created_at": "",
                        "snooze_until": su,
                    }
        return result


def get_feedback_history(
    store_id: str | None = None,
    limit: int = 100,
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> pd.DataFrame:
    """Return recent persistent manager feedback records ordered newest first."""
    init_feedback_db(db_path)
    cols = [
        "id",
        "created_at",
        "audit_date",
        "store_id",
        "sku_id",
        "status",
        "snooze_until",
        "notes",
    ]
    with closing(_connect(db_path)) as conn:
        if store_id is not None:
            rows = conn.execute(
                """
                SELECT id, created_at, audit_date, store_id, sku_id,
                       status, snooze_until, notes
                FROM manager_feedback
                WHERE store_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(store_id), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, created_at, audit_date, store_id, sku_id,
                       status, snooze_until, notes
                FROM manager_feedback
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([dict(r) for r in rows], columns=cols)


def init_promotion_db(db_path: Path = DEFAULT_FEEDBACK_DB_PATH) -> None:
    """Initialize the local SQLite promotion_decisions table if it does not exist."""
    with closing(_connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS promotion_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                store_id TEXT NOT NULL,
                sku_id TEXT NOT NULL,
                audit_date TEXT NOT NULL,
                decision TEXT NOT NULL,
                offer_type TEXT NOT NULL,
                discount_pct INTEGER NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_promo_decision_store_sku
            ON promotion_decisions (store_id, sku_id, audit_date, id DESC)
            """
        )
        conn.commit()


def save_promotion_decision(
    store_id: str,
    sku_id: str,
    audit_date: str,
    decision: str,
    offer_type: str,
    discount_pct: int,
    notes: str = "",
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> dict[str, Any]:
    """Persist a local promotion approval/rejection decision in SQLite."""
    if decision not in PROMO_DECISION_OPTIONS:
        raise ValueError(f"Invalid promotion decision: {decision!r}")

    init_promotion_db(db_path)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with closing(_connect(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO promotion_decisions (
                store_id, sku_id, audit_date, decision, offer_type,
                discount_pct, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(store_id),
                str(sku_id),
                str(audit_date),
                decision,
                str(offer_type),
                int(discount_pct),
                notes.strip(),
                created_at,
            ),
        )
        conn.commit()

    return {
        "store_id": str(store_id),
        "sku_id": str(sku_id),
        "audit_date": str(audit_date),
        "decision": decision,
        "offer_type": str(offer_type),
        "discount_pct": int(discount_pct),
        "notes": notes.strip(),
        "created_at": created_at,
    }


def get_latest_promotion_decisions(
    store_id: str,
    audit_date: str | None = None,
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> dict[str, dict[str, Any]]:
    """Return latest promotion decision keyed by ``sku_id`` for ``store_id``."""
    init_promotion_db(db_path)
    with closing(_connect(db_path)) as conn:
        if audit_date is not None:
            rows = conn.execute(
                """
                SELECT p.store_id, p.sku_id, p.audit_date, p.decision, p.offer_type,
                       p.discount_pct, p.notes, p.created_at
                FROM promotion_decisions p
                INNER JOIN (
                    SELECT sku_id, MAX(id) AS max_id
                    FROM promotion_decisions
                    WHERE store_id = ? AND audit_date = ?
                    GROUP BY sku_id
                ) latest ON p.id = latest.max_id
                """,
                (str(store_id), str(audit_date)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT p.store_id, p.sku_id, p.audit_date, p.decision, p.offer_type,
                       p.discount_pct, p.notes, p.created_at
                FROM promotion_decisions p
                INNER JOIN (
                    SELECT sku_id, MAX(id) AS max_id
                    FROM promotion_decisions
                    WHERE store_id = ?
                    GROUP BY sku_id
                ) latest ON p.id = latest.max_id
                """,
                (str(store_id),),
            ).fetchall()
    return {row["sku_id"]: dict(row) for row in rows}


def get_promotion_decision_history(
    store_id: str | None = None,
    limit: int = 100,
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> pd.DataFrame:
    """Return recent promotion decisions ordered newest first."""
    init_promotion_db(db_path)
    cols = [
        "id",
        "created_at",
        "audit_date",
        "store_id",
        "sku_id",
        "decision",
        "offer_type",
        "discount_pct",
        "notes",
    ]
    with closing(_connect(db_path)) as conn:
        if store_id is not None:
            rows = conn.execute(
                """
                SELECT id, created_at, audit_date, store_id, sku_id,
                       decision, offer_type, discount_pct, notes
                FROM promotion_decisions
                WHERE store_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(store_id), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, created_at, audit_date, store_id, sku_id,
                       decision, offer_type, discount_pct, notes
                FROM promotion_decisions
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame([dict(r) for r in rows], columns=cols)


def init_workflow_db(db_path: Path = DEFAULT_FEEDBACK_DB_PATH) -> None:
    """Initialize the local SQLite alert workflow status table if it does not exist."""
    with closing(_connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS alert_workflow_status (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                store_id TEXT NOT NULL,
                sku_id TEXT NOT NULL,
                audit_date TEXT NOT NULL,
                workflow_status TEXT NOT NULL,
                assignee TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_workflow_store_date_sku
            ON alert_workflow_status (store_id, audit_date, sku_id, id DESC)
            """
        )
        conn.commit()


def save_workflow_status(
    store_id: str,
    sku_id: str,
    audit_date: str,
    workflow_status: str,
    assignee: str = "",
    notes: str = "",
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> dict[str, Any]:
    """Persist an alert investigation workflow status in SQLite."""
    if workflow_status not in WORKFLOW_STATUS_OPTIONS:
        raise ValueError(f"Invalid workflow status: {workflow_status!r}")

    init_workflow_db(db_path)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with closing(_connect(db_path)) as conn:
        conn.execute(
            """
            INSERT INTO alert_workflow_status (
                store_id, sku_id, audit_date, workflow_status, assignee, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(store_id),
                str(sku_id),
                str(audit_date),
                workflow_status,
                assignee.strip(),
                notes.strip(),
                created_at,
            ),
        )
        conn.commit()

    return {
        "store_id": str(store_id),
        "sku_id": str(sku_id),
        "audit_date": str(audit_date),
        "workflow_status": workflow_status,
        "assignee": assignee.strip(),
        "notes": notes.strip(),
        "created_at": created_at,
    }


def get_latest_workflow_map(
    store_id: str,
    audit_date: str | None = None,
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> dict[str, dict[str, Any]]:
    """Return latest workflow status keyed by ``sku_id`` for ``store_id``."""
    init_workflow_db(db_path)
    with closing(_connect(db_path)) as conn:
        if audit_date is not None:
            rows = conn.execute(
                """
                SELECT w.store_id, w.sku_id, w.audit_date, w.workflow_status,
                       w.assignee, w.notes, w.created_at
                FROM alert_workflow_status w
                INNER JOIN (
                    SELECT sku_id, MAX(id) AS max_id
                    FROM alert_workflow_status
                    WHERE store_id = ? AND audit_date = ?
                    GROUP BY sku_id
                ) latest ON w.id = latest.max_id
                """,
                (str(store_id), str(audit_date)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT w.store_id, w.sku_id, w.audit_date, w.workflow_status,
                       w.assignee, w.notes, w.created_at
                FROM alert_workflow_status w
                INNER JOIN (
                    SELECT sku_id, MAX(id) AS max_id
                    FROM alert_workflow_status
                    WHERE store_id = ?
                    GROUP BY sku_id
                ) latest ON w.id = latest.max_id
                """,
                (str(store_id),),
            ).fetchall()
    return {row["sku_id"]: dict(row) for row in rows}


def get_all_latest_workflow_map(
    audit_date: str,
    db_path: Path = DEFAULT_FEEDBACK_DB_PATH,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Return latest workflow status keyed by ``(store_id, sku_id)`` for ``audit_date``."""
    init_workflow_db(db_path)
    with closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT w.store_id, w.sku_id, w.audit_date, w.workflow_status,
                   w.assignee, w.notes, w.created_at
            FROM alert_workflow_status w
            INNER JOIN (
                SELECT store_id, sku_id, MAX(id) AS max_id
                FROM alert_workflow_status
                WHERE audit_date = ?
                GROUP BY store_id, sku_id
            ) latest ON w.id = latest.max_id
            """,
            (str(audit_date),),
        ).fetchall()
    return {(row["store_id"], row["sku_id"]): dict(row) for row in rows}
