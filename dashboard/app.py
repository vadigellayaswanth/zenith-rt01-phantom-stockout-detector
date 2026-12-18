"""Khaali Shelf — Enterprise Retail Intelligence Dashboard (Team Traxmax | ZENITH 2K26)."""

from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import dashboard.feedback_store as feedback_store  # noqa: E402
from dashboard.feedback_store import (  # noqa: E402
    PROMO_DECISION_OPTIONS,
    RESOLVED_WORKFLOW_STATUSES,
    SNOOZE_OPTIONS,
    STATUS_OPTIONS,
    WORKFLOW_STATUS_OPTIONS,
    compute_financial_impact,
    get_all_latest_workflow_map,
    get_feedback_history,
    get_latest_feedback_map,
    get_latest_promotion_decisions,
    get_latest_workflow_map,
    get_promotion_decision_history,
    is_snooze_active,
    save_manager_feedback,
    save_promotion_decision,
    save_workflow_status,
)
from dashboard.theme import (  # noqa: E402
    AMBER_600,
    BLUE_600,
    NAVY_900,
    RED_600,
    TEAL_600,
    apply_plotly_theme,
    inject_theme_css,
    render_kpi_card,
    render_page_header,
)
from src.recommendations.discount_engine import (  # noqa: E402
    VERIFICATION_REQUIRED,
    VERIFIED_AVAILABLE,
    evaluate_custom_discount,
    generate_discount_recommendations,
    load_store_sales_slice,
)

ALERTS_PATH = PROJECT_ROOT / "agent_knowledge" / "agent_alerts.csv"
SUMMARY_PATH = PROJECT_ROOT / "agent_knowledge" / "agent_store_summary.csv"
DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "R1_Phantom_StockOut_Detector"
    / "R1_Phantom_StockOut_Detector"
    / "data"
)
STORE_MASTER_PATH = DATA_DIR / "store_master.csv"
SKU_MASTER_PATH = DATA_DIR / "sku_master.csv"
PROMOTION_CALENDAR_PATH = DATA_DIR / "promotion_calendar.csv"
SALES_INVENTORY_PARQUET_PATH = DATA_DIR / "daily_sales_inventory.parquet"
DEV_SCORE_PATH = PROJECT_ROOT / "score.json"

DAILY_AUDIT_CAPACITY = 20
DEFAULT_DEMO_STORE = "STR-5J19"
DEFAULT_DEMO_DATE = "2026-09-02"

PAGES = [
    "Executive Overview",
    "Store Monitoring",
    "Product List",
    "Alert Investigation",
    "Inventory Analytics",
    "Model Performance",
    "Business Impact",
    "Manager Actions",
    "Smart Offers & Promotions",
]


@st.cache_data
def load_alerts_data(path: Path) -> pd.DataFrame:
    """Load validated R5 alert snapshot from CSV."""
    df = pd.read_csv(path, dtype={"date": str, "store_id": str, "sku_id": str})
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce").astype("Int64")
    return df.sort_values(["date", "store_id", "rank"], kind="mergesort").reset_index(
        drop=True
    )


@st.cache_data
def load_store_summary_data(path: Path) -> pd.DataFrame:
    """Load store-day summary KPIs from CSV."""
    return pd.read_csv(path, dtype={"date": str, "store_id": str})


@st.cache_data
def load_store_metadata(path: Path) -> dict[str, dict[str, str]]:
    """Load store names and format metadata from store_master.csv if present."""
    if not path.is_file():
        return {}
    df = pd.read_csv(path, dtype=str).fillna("")
    meta: dict[str, dict[str, str]] = {}
    for row in df.to_dict(orient="records"):
        sid = row.get("store_id", "").strip()
        if sid:
            meta[sid] = {
                "store_name": row.get("store_name", "").strip(),
                "format": row.get("format", "").strip(),
                "city": row.get("city", "").strip(),
                "state": row.get("state", "").strip(),
                "region": row.get("region", "").strip(),
            }
    return meta


@st.cache_data
def load_sku_metadata(path: Path) -> pd.DataFrame:
    """Load SKU category and brand metadata from sku_master.csv if present."""
    if not path.is_file():
        return pd.DataFrame(columns=["sku_id", "category", "brand"])
    df = pd.read_csv(path, dtype=str).fillna("")
    cols = [c for c in ("sku_id", "category", "brand") if c in df.columns]
    return df[cols].drop_duplicates(subset=["sku_id"])


@st.cache_data
def load_full_sku_master(path: Path) -> pd.DataFrame:
    """Load full sku_master.csv including price, cost, margin, and shelf-life class."""
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path).drop_duplicates(subset=["sku_id"])


@st.cache_data
def load_promotion_calendar(path: Path) -> pd.DataFrame:
    """Load promotion_calendar.csv for historical promotional context (filtered <= D-1 in engine)."""
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_smart_offer_sales(
    parquet_path: Path, store_id: str, audit_date: str
) -> pd.DataFrame:
    """Cached filtered PyArrow query for slow-mover and promo-lift analysis (<= D-1)."""
    return load_store_sales_slice(
        parquet_path=parquet_path,
        store_id=store_id,
        audit_date=audit_date,
        lookback_days=180,
    )


@st.cache_data
def load_dev_evaluation_summary(path: Path) -> dict:
    """Load official development evaluation results from score.json if present."""
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data
def load_sku_history(
    parquet_path: Path,
    store_id: str,
    sku_id: str,
    cutoff_date: str,
    lookback_days: int,
) -> pd.DataFrame:
    """Load filtered historical sales & inventory for one store-SKU through D-1."""
    if not parquet_path.is_file():
        return pd.DataFrame(columns=["date", "units_sold", "on_hand_eod"])

    cutoff_ts = pd.Timestamp(cutoff_date).normalize()
    start_ts = cutoff_ts - pd.Timedelta(days=lookback_days - 1)
    df = pd.read_parquet(
        parquet_path,
        columns=["date", "units_sold", "on_hand_eod"],
        filters=[
            ("store_id", "==", store_id),
            ("sku_id", "==", sku_id),
            ("date", ">=", start_ts),
            ("date", "<=", cutoff_ts),
        ],
    )
    if df.empty:
        return df
    return df.sort_values("date", kind="mergesort").reset_index(drop=True)


@st.cache_data
def load_last_positive_sale_date(
    parquet_path: Path,
    store_id: str,
    sku_id: str,
    cutoff_date: str,
) -> str | None:
    """Return the latest date <= D-1 with units_sold > 0, or None if unavailable."""
    if not parquet_path.is_file():
        return None
    cutoff_ts = pd.Timestamp(cutoff_date).normalize()
    df = pd.read_parquet(
        parquet_path,
        columns=["date", "units_sold"],
        filters=[
            ("store_id", "==", store_id),
            ("sku_id", "==", sku_id),
            ("date", "<=", cutoff_ts),
        ],
    )
    if df.empty:
        return None
    pos = df[df["units_sold"].notna() & (df["units_sold"] > 0)]
    if pos.empty:
        return None
    return pd.Timestamp(pos["date"].max()).strftime("%Y-%m-%d")


@st.cache_data
def load_store_history(
    parquet_path: Path,
    store_id: str,
    cutoff_date: str,
    lookback_days: int,
) -> pd.DataFrame:
    """Load aggregated daily store units_sold & on_hand_eod through D-1."""
    if not parquet_path.is_file():
        return pd.DataFrame(columns=["date", "units_sold", "on_hand_eod"])
    cutoff_ts = pd.Timestamp(cutoff_date).normalize()
    start_ts = cutoff_ts - pd.Timedelta(days=lookback_days - 1)
    df = pd.read_parquet(
        parquet_path,
        columns=["date", "units_sold", "on_hand_eod"],
        filters=[
            ("store_id", "==", store_id),
            ("date", ">=", start_ts),
            ("date", "<=", cutoff_ts),
        ],
    )
    if df.empty:
        return pd.DataFrame(columns=["date", "units_sold", "on_hand_eod"])
    agg = (
        df.groupby("date", as_index=False)
        .agg(units_sold=("units_sold", "sum"), on_hand_eod=("on_hand_eod", "sum"))
        .sort_values("date", kind="mergesort")
        .reset_index(drop=True)
    )
    return agg


@st.cache_data
def load_window_inventory_analytics(
    parquet_path: Path,
    cutoff_date: str,
    lookback_days: int,
) -> pd.DataFrame:
    """Load filtered chain-wide Parquet slice [D-lookback, D-1] for descriptive analytics."""
    if not parquet_path.is_file():
        return pd.DataFrame(columns=["date", "store_id", "sku_id", "units_sold", "on_hand_eod"])
    cutoff_ts = pd.Timestamp(cutoff_date).normalize()
    start_ts = cutoff_ts - pd.Timedelta(days=lookback_days - 1)
    return pd.read_parquet(
        parquet_path,
        columns=["date", "store_id", "sku_id", "units_sold", "on_hand_eod"],
        filters=[("date", ">=", start_ts), ("date", "<=", cutoff_ts)],
    )


def _format_store_label(store_id: str, store_meta: dict[str, dict[str, str]]) -> str:
    """Format a human-readable store label combining store name and ID."""
    info = store_meta.get(store_id)
    if info and info.get("store_name"):
        return f"{info['store_name']} ({store_id})"
    return store_id


def _priority_tier(rank_val: int) -> str:
    """Return priority tier name while preserving R5 ranking."""
    if rank_val <= 5:
        return "High"
    if rank_val <= 10:
        return "Elevated"
    return "Monitor"


def _navigate_to(page: str) -> None:
    """Navigate cleanly via session_state before rerun."""
    st.session_state["pending_nav_page"] = page


def _workflow_pill_html(status: str) -> str:
    """Return a colored HTML pill badge for an alert workflow status."""
    cls_map = {
        "Pending": "pill-slate",
        "Assigned": "pill-blue",
        "Under Investigation": "pill-amber",
        "Resolved": "pill-teal",
        "Closed–False Positive": "pill-red",
    }
    pill_cls = cls_map.get(status, "pill-slate")
    return f'<span class="pill {pill_cls}">{html.escape(status)}</span>'


def _get_valid_gemini_agent_url(env_path: Path | None = None) -> str | None:
    """Return a validated HTTPS Gemini Enterprise URL from GEMINI_AGENT_URL or local .env."""
    raw_url = os.environ.get("GEMINI_AGENT_URL", "").strip()
    if not raw_url:
        local_env = env_path or (PROJECT_ROOT / ".env")
        if local_env.is_file():
            for line in local_env.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("GEMINI_AGENT_URL="):
                    raw_url = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not raw_url:
        return None
    parsed = urlparse(raw_url)
    allowed_hosts = {
        "vertexaisearch.cloud.google.com",
        "business.gemini.google.com",
        "gemini.google.com",
    }
    is_valid_host = (
        parsed.netloc in allowed_hosts
        or parsed.netloc.endswith(".cloud.google.com")
    )
    if parsed.scheme == "https" and is_valid_host and bool(parsed.path):
        return raw_url
    return None


def main() -> None:
    st.set_page_config(
        page_title="Khaali Shelf — Retail Intelligence | Team Traxmax",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme_css()

    if not ALERTS_PATH.is_file():
        st.error(
            f"Alert snapshot not found at `{ALERTS_PATH.relative_to(PROJECT_ROOT)}`. "
            "Run `python scripts/export_agent_knowledge.py` to generate it."
        )
        st.stop()

    alerts_df = load_alerts_data(ALERTS_PATH)
    if alerts_df.empty:
        st.warning("The alert snapshot file is empty.")
        st.stop()

    summary_df = (
        load_store_summary_data(SUMMARY_PATH)
        if SUMMARY_PATH.is_file()
        else pd.DataFrame()
    )
    store_meta = load_store_metadata(STORE_MASTER_PATH)
    sku_meta_df = load_sku_metadata(SKU_MASTER_PATH)
    dev_score_data = load_dev_evaluation_summary(DEV_SCORE_PATH)

    available_dates = sorted(alerts_df["date"].dropna().unique().tolist())
    available_stores = sorted(alerts_df["store_id"].dropna().unique().tolist())
    reversed_dates = list(reversed(available_dates))
    min_date, max_date = available_dates[0], available_dates[-1]

    default_store_idx = (
        available_stores.index(DEFAULT_DEMO_STORE)
        if DEFAULT_DEMO_STORE in available_stores
        else 0
    )
    default_date_idx = (
        reversed_dates.index(DEFAULT_DEMO_DATE)
        if DEFAULT_DEMO_DATE in reversed_dates
        else 0
    )

    # Safe programmatic navigation before rendering radio
    if "nav_page" not in st.session_state or st.session_state["nav_page"] not in PAGES:
        st.session_state["nav_page"] = PAGES[0]
    pending = st.session_state.pop("pending_nav_page", None)
    if pending in PAGES:
        st.session_state["nav_page"] = pending

    # Dark Navy Sidebar
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-kicker">Team Traxmax · ZENITH 2K26 | RT-01</div>
                <div class="sidebar-title">Khaali Shelf</div>
                <div class="sidebar-tag">Detect the invisible. Recover the opportunity.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.25rem'></div>", unsafe_allow_html=True)
        selected_store = st.selectbox(
            "Store",
            options=available_stores,
            index=default_store_idx,
            format_func=lambda sid: _format_store_label(sid, store_meta),
            key="selected_store",
        )
        selected_date = st.selectbox(
            "Audit date",
            options=reversed_dates,
            index=default_date_idx,
            key="selected_date",
        )
        hide_snoozed = st.toggle(
            "Hide snoozed SKUs in operational view",
            value=False,
            key="hide_snoozed",
        )

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
        nav_page = st.radio("Navigation", options=PAGES, key="nav_page")

        st.markdown(
            f"""
            <div class="sidebar-footer">
                <strong style="color:#E2E8F0;">{len(available_stores)} Stores &middot; Dev Snapshot</strong><br>
                {min_date} &rarr; {max_date}<br>
                <span style="color:#93C5FD;">R5 Active &middot; Strictly D&minus;1</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="sidebar-footer" style="margin-top:0.6rem;">
                <strong style="color:#FFFFFF;font-size:0.84rem;">AI Retail Copilot</strong><br>
                <span style="color:#CBD5E1;font-size:0.73rem;">
                    Ask questions about suspicious products, store comparisons, revenue exposure and inspection recommendations.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        copilot_url = _get_valid_gemini_agent_url()
        if copilot_url:
            st.link_button(
                "🤖 Open AI Copilot ↗",
                url=copilot_url,
                width="stretch",
            )
            st.caption("Powered by Gemini Enterprise | Historical Knowledge Snapshot")
        else:
            st.caption(
                "Set `GEMINI_AGENT_URL` (valid HTTPS Gemini Enterprise URL) in PowerShell or `.env` to enable the external Copilot link."
            )

    store_day_alerts = (
        alerts_df[
            (alerts_df["store_id"] == selected_store)
            & (alerts_df["date"] == selected_date)
        ]
        .sort_values("rank", kind="mergesort")
        .reset_index(drop=True)
    )
    if store_day_alerts.empty:
        st.warning(
            f"No suspicious SKUs recorded for **{_format_store_label(selected_store, store_meta)}** "
            f"on **{selected_date}**."
        )
        st.stop()

    # Original Store-Day Detection KPIs (independent of operational feedback/snooze filters)
    summary_row = pd.DataFrame()
    if not summary_df.empty:
        summary_row = summary_df[
            (summary_df["store_id"] == selected_store)
            & (summary_df["date"] == selected_date)
        ]

    if not summary_row.empty:
        n_suspicious = int(summary_row["num_suspicious_skus"].iloc[0])
        rev_at_risk = float(summary_row["estimated_daily_revenue_at_risk"].iloc[0])
        top_sku = str(summary_row["highest_priority_sku"].iloc[0])
    else:
        n_suspicious = int(len(store_day_alerts))
        rev_at_risk = float(store_day_alerts["estimated_daily_revenue_at_risk"].sum())
        top_sku = str(store_day_alerts["sku_id"].iloc[0])

    feedback_map = get_latest_feedback_map(
        selected_store,
        audit_date=selected_date,
        db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH,
    )
    workflow_map = get_latest_workflow_map(
        selected_store,
        audit_date=selected_date,
        db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH,
    )
    operational_df = store_day_alerts.merge(sku_meta_df, on="sku_id", how="left")
    for meta_col in ("category", "brand"):
        if meta_col not in operational_df.columns:
            operational_df[meta_col] = "Uncategorized"
        else:
            operational_df[meta_col] = operational_df[meta_col].fillna("Uncategorized")

    operational_df["priority_tier"] = operational_df["rank"].map(
        lambda r: _priority_tier(int(r))
    )
    operational_df["workflow_status"] = operational_df["sku_id"].map(
        lambda sku: workflow_map.get(sku, {}).get("workflow_status", "Pending")
    )
    operational_df["manager_status"] = operational_df["sku_id"].map(
        lambda sku: feedback_map.get(sku, {}).get("status", "Pending investigation")
    )
    operational_df["snooze_until"] = operational_df["sku_id"].map(
        lambda sku: feedback_map.get(sku, {}).get("snooze_until")
    )
    operational_df["is_snoozed"] = operational_df["snooze_until"].map(
        lambda su: is_snooze_active(su, selected_date)
    )
    operational_df["snooze_badge"] = operational_df.apply(
        lambda r: f"Snoozed until {r['snooze_until']}" if r["is_snoozed"] else "Active",
        axis=1,
    )
    n_snoozed_here = int(operational_df["is_snoozed"].sum())
    display_df = (
        operational_df[~operational_df["is_snoozed"]].reset_index(drop=True)
        if hide_snoozed
        else operational_df
    )
    sku_options = store_day_alerts["sku_id"].tolist()
    sku_name_map = dict(
        zip(store_day_alerts["sku_id"], store_day_alerts["product_name"])
    )

    audit_ts = pd.Timestamp(selected_date).normalize()
    d_minus_1_ts = audit_ts - pd.Timedelta(days=1)
    d_minus_1_str = d_minus_1_ts.strftime("%Y-%m-%d")

    # ==========================================================================
    # PAGE 1: EXECUTIVE OVERVIEW
    # ==========================================================================
    if nav_page == "Executive Overview":
        st.markdown(
            f"""
            <div class="hero-banner">
                <div class="hero-kicker">Team Traxmax &middot; ZENITH 2K26 | Track RT-01 &middot; Dev Snapshot ({min_date} &rarr; {max_date})</div>
                <h1 class="hero-title">Khaali Shelf &mdash; Retail Intelligence</h1>
                <p class="hero-subtitle">
                    Detect the invisible. Recover the opportunity. Surface empty shelves hidden behind positive system inventory and deliver a strict D&minus;1 Top-20 daily audit queue.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cta1, cta2, _ = st.columns([1.2, 1.2, 3.6])
        with cta1:
            if st.button("Explore Product List →", type="primary", width="stretch"):
                _navigate_to("Product List")
                st.rerun()
        with cta2:
            if st.button("Model Performance", width="stretch"):
                _navigate_to("Model Performance")
                st.rerun()

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

        date_alerts = alerts_df[alerts_df["date"] == selected_date].copy()
        date_summary = (
            summary_df[summary_df["date"] == selected_date].copy()
            if not summary_df.empty
            else pd.DataFrame()
        )
        if date_summary.empty and not date_alerts.empty:
            date_summary = date_alerts.groupby("store_id", as_index=False).agg(
                num_suspicious_skus=("sku_id", "count"),
                estimated_daily_revenue_at_risk=("estimated_daily_revenue_at_risk", "sum"),
                highest_priority_sku=("sku_id", "first"),
            )

        chain_stores = int(date_summary["store_id"].nunique()) if not date_summary.empty else 0
        chain_skus = int(date_summary["num_suspicious_skus"].sum()) if not date_summary.empty else 0
        chain_rev = (
            float(date_summary["estimated_daily_revenue_at_risk"].sum())
            if not date_summary.empty
            else 0.0
        )
        top_exp_store = (
            str(
                date_summary.sort_values(
                    "estimated_daily_revenue_at_risk", ascending=False
                ).iloc[0]["store_id"]
            )
            if not date_summary.empty
            else "N/A"
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Stores Monitored", f"{chain_stores} Stores", f"Audit date: {selected_date}", accent="navy")
        with k2:
            render_kpi_card("Total Suspicious SKUs", f"{chain_skus:,}", f"Up to {DAILY_AUDIT_CAPACITY} SKUs per store-day", accent="blue")
        with k3:
            render_kpi_card("Est. Daily Revenue at Risk", f"INR {chain_rev:,.2f}", "Estimated revenue exposure (not guaranteed)", accent="amber")
        with k4:
            render_kpi_card("Highest-Exposure Store", top_exp_store, _format_store_label(top_exp_store, store_meta), accent="red")

        st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

        all_wf_map = get_all_latest_workflow_map(
            selected_date, db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH
        )
        total_date_alerts = int(len(date_alerts))
        high_priority_count = int((date_alerts["rank"] <= 5).sum()) if not date_alerts.empty else 0
        resolved_count = sum(
            1
            for r in date_alerts[["store_id", "sku_id"]].itertuples(index=False)
            if all_wf_map.get((str(r.store_id), str(r.sku_id)), {}).get("workflow_status", "Pending")
            in RESOLVED_WORKFLOW_STATUSES
        )
        pending_count = total_date_alerts - resolved_count
        completion_rate = (resolved_count / total_date_alerts * 100.0) if total_date_alerts > 0 else 0.0

        wk1, wk2, wk3, wk4 = st.columns(4)
        with wk1:
            render_kpi_card("High-Priority Alerts", f"{high_priority_count:,}", "R5 Rank #1–#5 across stores", accent="red")
        with wk2:
            render_kpi_card("Pending Investigations", f"{pending_count:,}", "Open workflow queue", accent="amber")
        with wk3:
            render_kpi_card("Resolved Alerts", f"{resolved_count:,}", "Resolved or Closed–False Positive", accent="teal")
        with wk4:
            render_kpi_card("Completion Rate", f"{completion_rate:.1f}%", f"{resolved_count} of {total_date_alerts} alerts", accent="blue")

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

        col_l, col_r = st.columns([1.05, 1.0], gap="medium")
        with col_l:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="sec-title">What Is a Phantom Stock-Out?</div>
                    <div class="gap-grid">
                        <div class="gap-box system">
                            <div class="gap-tag">Store ERP System</div>
                            <div class="gap-num" style="color:#2563EB;">On-Hand &gt; 0</div>
                            <div class="gap-desc">Automated nightly reordering is blocked because recorded system stock remains positive.</div>
                        </div>
                        <div class="gap-vs">VS</div>
                        <div class="gap-box physical">
                            <div class="gap-tag">Physical Shelf</div>
                            <div class="gap-num" style="color:#DC2626;">0 Units &middot; 0 Sales</div>
                            <div class="gap-desc">Theft, damage, or misplacement empties the shelf while sales silently drop to zero.</div>
                        </div>
                    </div>
                    <div style="margin-top:0.75rem; display:flex; flex-wrap:wrap; gap:0.4rem;">
                        <span class="pill pill-red">Phantom: Lost / Stolen</span>
                        <span class="pill pill-amber">Misplaced: Wrong Aisle</span>
                        <span class="pill pill-teal">Delisted: Suppressed (3D Cross-Store)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_r:
            with st.container(border=True):
                if not date_summary.empty:
                    top_stores = (
                        date_summary.sort_values(
                            "estimated_daily_revenue_at_risk", ascending=False
                        )
                        .head(10)
                        .iloc[::-1]
                    )
                    store_fig = go.Figure(
                        go.Bar(
                            x=top_stores["estimated_daily_revenue_at_risk"],
                            y=[_format_store_label(s, store_meta) for s in top_stores["store_id"]],
                            orientation="h",
                            marker_color=BLUE_600,
                            text=[f"INR {float(v):,.0f}" for v in top_stores["estimated_daily_revenue_at_risk"]],
                            textposition="auto",
                            hovertemplate="%{y}<br>Est. Daily Exposure: INR %{x:,.2f}<extra></extra>",
                        )
                    )
                    store_fig = apply_plotly_theme(
                        store_fig,
                        height=300,
                        title=f"Top 10 Stores by Revenue Exposure ({selected_date})",
                        subtitle="Estimated daily sales at risk across flagged R5 SKUs",
                    )
                    st.plotly_chart(store_fig, width="stretch")

        c_bot_l, c_bot_r = st.columns([1.0, 1.15], gap="medium")
        with c_bot_l:
            with st.container(border=True):
                if not date_alerts.empty and not sku_meta_df.empty:
                    cat_df = date_alerts.merge(sku_meta_df, on="sku_id", how="left")
                    cat_df["category"] = cat_df["category"].fillna("Uncategorized")
                    cat_agg = (
                        cat_df.groupby("category", as_index=False)["estimated_daily_revenue_at_risk"]
                        .sum()
                        .sort_values("estimated_daily_revenue_at_risk", ascending=False)
                        .head(8)
                        .iloc[::-1]
                    )
                    cat_fig = go.Figure(
                        go.Bar(
                            x=cat_agg["estimated_daily_revenue_at_risk"],
                            y=cat_agg["category"],
                            orientation="h",
                            marker_color=TEAL_600,
                            hovertemplate="%{y}<br>Chain Daily Exposure: INR %{x:,.2f}<extra></extra>",
                        )
                    )
                    cat_fig = apply_plotly_theme(
                        cat_fig,
                        height=300,
                        title=f"Category-Wise Exposure Breakdown ({selected_date})",
                        subtitle="Chain-wide R5 daily exposure by merchandise category",
                    )
                    st.plotly_chart(cat_fig, width="stretch")

        with c_bot_r:
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="sec-title">End-to-End Detection &amp; Investigation Workflow (Strict D&minus;1)</div>
                    <div class="pipe-wrap">
                        <div class="pipe-node">
                            <div class="pipe-step">1 &middot; Ingest</div>
                            <div class="pipe-title">Sales &amp; Stock</div>
                            <div class="pipe-sub">D&minus;1 POS units, promos &amp; EOD stock</div>
                        </div>
                        <div class="pipe-arrow">&rarr;</div>
                        <div class="pipe-node">
                            <div class="pipe-step">2 &middot; Demand</div>
                            <div class="pipe-title">Frozen [S&minus;28, S)</div>
                            <div class="pipe-sub">Overall baseline (&ge;7d history)</div>
                        </div>
                        <div class="pipe-arrow">&rarr;</div>
                        <div class="pipe-node">
                            <div class="pipe-step">3 &middot; Detect</div>
                            <div class="pipe-title">R5 Streak &amp; 3D</div>
                            <div class="pipe-sub">&ge;5d streak + 90% cross-store filter</div>
                        </div>
                        <div class="pipe-arrow">&rarr;</div>
                        <div class="pipe-node">
                            <div class="pipe-step">4 &middot; Queue</div>
                            <div class="pipe-title">Top-20 raw_stat</div>
                            <div class="pipe-sub">Ranked per store-day</div>
                        </div>
                        <div class="pipe-arrow">&rarr;</div>
                        <div class="pipe-node">
                            <div class="pipe-step">5 &middot; Act</div>
                            <div class="pipe-title">Verify &amp; Snooze</div>
                            <div class="pipe-sub">Physical check + SQLite log</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ==========================================================================
    # PAGE 2: STORE MONITORING
    # ==========================================================================
    elif nav_page == "Store Monitoring":
        render_page_header(
            "Store Monitoring",
            f"{_format_store_label(selected_store, store_meta)} · Risk Profile",
            f"Historical store sales & inventory through {d_minus_1_str} (D-1) alongside {selected_date} R5 alerts.",
        )

        obs_days = st.segmented_control(
            "Historical observation window (ending at D-1)",
            options=[30, 60, 90],
            default=30,
            format_func=lambda d: f"Last {d} days",
            key="store_mon_lookback",
        ) or 30

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Suspicious SKUs", f"{n_suspicious}", f"Audit date: {selected_date}", accent="navy")
        with k2:
            render_kpi_card("Est. Daily Revenue at Risk", f"INR {rev_at_risk:,.2f}", "Unique flagged SKUs", accent="amber")
        with k3:
            render_kpi_card("Highest-Priority SKU", top_sku, "R5 Rank #1 (raw_stat)", accent="red")
        with k4:
            render_kpi_card("Avg Zero-Sales Streak", f"{store_day_alerts['zero_sales_streak'].mean():.1f} days", f"Max {int(store_day_alerts['zero_sales_streak'].max())}d through D-1", accent="teal")

        st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

        store_hist = load_store_history(
            SALES_INVENTORY_PARQUET_PATH, selected_store, d_minus_1_str, int(obs_days)
        )
        c1, c2 = st.columns([1.3, 1.0], gap="medium")
        with c1:
            with st.container(border=True):
                if store_hist.empty:
                    st.warning("No historical store records found.")
                else:
                    sfig = make_subplots(specs=[[{"secondary_y": True}]])
                    sfig.add_trace(
                        go.Bar(x=store_hist["date"], y=store_hist["units_sold"], name="Store Units Sold", marker_color=BLUE_600, opacity=0.8),
                        secondary_y=False,
                    )
                    sfig.add_trace(
                        go.Scatter(x=store_hist["date"], y=store_hist["on_hand_eod"], name="Total Recorded EOD Stock", mode="lines", line={"color": NAVY_900, "width": 2.2}),
                        secondary_y=True,
                    )
                    sfig = apply_plotly_theme(
                        sfig,
                        height=330,
                        title=f"Store Sales vs. Recorded Inventory (Last {obs_days}d)",
                        subtitle=f"Filtered Parquet query ending strictly at {d_minus_1_str} (D-1)",
                    )
                    st.plotly_chart(sfig, width="stretch")

        with c2:
            with st.container(border=True):
                hfig = go.Figure(
                    go.Histogram(
                        x=store_day_alerts["zero_sales_streak"],
                        nbinsx=10,
                        marker_color=AMBER_600,
                        hovertemplate="Streak: %{x}d<br>Flagged SKUs: %{y}<extra></extra>",
                    )
                )
                hfig = apply_plotly_theme(
                    hfig,
                    height=330,
                    title=f"Zero-Sales Streak Distribution ({selected_date})",
                    subtitle="D-1 streak length across the 20 R5-flagged SKUs",
                )
                hfig.update_xaxes(title_text="Zero-Sales Streak (Days through D-1)")
                hfig.update_yaxes(title_text="SKU Count")
                st.plotly_chart(hfig, width="stretch")

        with st.container(border=True):
            st.markdown('<div class="sec-title">Store Suspicious Product List (Original R5 Order)</div>', unsafe_allow_html=True)
            st.dataframe(
                operational_df[
                    ["rank", "priority_tier", "sku_id", "product_name", "category", "recorded_inventory", "zero_sales_streak", "estimated_daily_revenue_at_risk", "manager_status"]
                ],
                hide_index=True,
                width="stretch",
                column_config={
                    "rank": st.column_config.NumberColumn("R5 Rank", format="%d"),
                    "priority_tier": st.column_config.TextColumn("Priority"),
                    "sku_id": st.column_config.TextColumn("SKU ID"),
                    "product_name": st.column_config.TextColumn("Product Name"),
                    "category": st.column_config.TextColumn("Category"),
                    "recorded_inventory": st.column_config.NumberColumn("Stock (D-1)", format="%.0f"),
                    "zero_sales_streak": st.column_config.NumberColumn("Streak (Days)", format="%d"),
                    "estimated_daily_revenue_at_risk": st.column_config.NumberColumn("Daily Exposure", format="INR %.2f"),
                    "manager_status": st.column_config.TextColumn("Status"),
                },
            )

        with st.container(border=True):
            st.markdown(f'<div class="sec-title">Store Comparisons ({html.escape(selected_date)})</div>', unsafe_allow_html=True)
            date_alerts_sm = alerts_df[alerts_df["date"] == selected_date].copy()
            all_wf_sm = get_all_latest_workflow_map(
                selected_date, db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH
            )
            if not date_alerts_sm.empty:
                date_alerts_sm["is_resolved"] = [
                    all_wf_sm.get((str(r.store_id), str(r.sku_id)), {}).get("workflow_status", "Pending")
                    in RESOLVED_WORKFLOW_STATUSES
                    for r in date_alerts_sm[["store_id", "sku_id"]].itertuples(index=False)
                ]
                store_comp = (
                    date_alerts_sm.groupby("store_id", as_index=False)
                    .agg(
                        flagged_skus=("sku_id", "count"),
                        revenue_exposure=("estimated_daily_revenue_at_risk", "sum"),
                        avg_zero_sales_streak=("zero_sales_streak", "mean"),
                        resolved_alerts=("is_resolved", "sum"),
                    )
                    .sort_values("revenue_exposure", ascending=False)
                    .reset_index(drop=True)
                )
                store_comp["store_label"] = store_comp["store_id"].map(
                    lambda s: _format_store_label(s, store_meta)
                )
                st.dataframe(
                    store_comp[
                        [
                            "store_label",
                            "flagged_skus",
                            "revenue_exposure",
                            "avg_zero_sales_streak",
                            "resolved_alerts",
                        ]
                    ],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "store_label": st.column_config.TextColumn("Store"),
                        "flagged_skus": st.column_config.NumberColumn("Flagged SKUs", format="%d"),
                        "revenue_exposure": st.column_config.NumberColumn("Revenue Exposure", format="INR %.2f"),
                        "avg_zero_sales_streak": st.column_config.NumberColumn("Avg Zero-Sales Streak", format="%.1f d"),
                        "resolved_alerts": st.column_config.NumberColumn("Resolved Alerts", format="%d"),
                    },
                )

    # ==========================================================================
    # PAGE 3: PRODUCT LIST
    # ==========================================================================
    elif nav_page == "Product List":
        store_info = store_meta.get(selected_store, {})
        store_city = store_info.get("city", "")
        store_format = store_info.get("format", "")
        store_location_sub = " · ".join([p for p in (store_city, store_format) if p]) or "Store details"

        render_page_header(
            "Product List",
            f"{_format_store_label(selected_store, store_meta)} · Flagged Suspicious SKUs",
            f"Audit date {selected_date} (evidence strictly through {d_minus_1_str}). Search, filter, and log feedback below the product list.",
        )

        sk1, sk2, sk3, sk4 = st.columns(4)
        with sk1:
            render_kpi_card("Selected Store", selected_store, store_location_sub, accent="navy")
        with sk2:
            render_kpi_card("Flagged SKUs", f"{n_suspicious}", f"Showing {len(display_df)} in operational view", accent="blue")
        with sk3:
            render_kpi_card("Est. Daily Revenue at Risk", f"INR {rev_at_risk:,.2f}", f"Audit date: {selected_date}", accent="amber")
        with sk4:
            render_kpi_card("Highest-Priority SKU", top_sku, "R5 Rank #1 (raw_stat)", accent="red")

        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

        st.markdown(
            '<div class="notice-bar"><strong>Scope notice:</strong> This table lists only R5-flagged candidates (max 20 per store-day). Products not appearing here were either below the 5-day streak threshold, lacked positive D-1 stock, or were outside the Top 20—they are <em>not</em> classified as confirmed healthy.</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            fc1, fc2, fc3 = st.columns([1.4, 1.0, 1.0])
            search_q = fc1.text_input(
                "Search product name, SKU, brand, or store",
                value="",
                placeholder="e.g. SKU-Z6XJO3 or Fizzora",
                key="prod_search",
            ).strip().lower()
            cat_options = ["All categories"] + sorted(
                [c for c in operational_df["category"].unique().tolist() if c]
            )
            selected_category = fc2.selectbox(
                "Category", options=cat_options, index=0, key="overview_category_filter"
            )
            prio_filter = fc3.selectbox(
                "Priority tier",
                options=["All tiers", "High", "Elevated", "Monitor"],
                index=0,
                key="prod_priority_filter",
            )

            filtered_pl = display_df.copy()
            if selected_category != "All categories":
                filtered_pl = filtered_pl[filtered_pl["category"] == selected_category]
            if prio_filter != "All tiers":
                filtered_pl = filtered_pl[filtered_pl["priority_tier"] == prio_filter]
            if search_q:
                mask = (
                    filtered_pl["sku_id"].str.lower().str.contains(search_q, na=False)
                    | filtered_pl["product_name"].str.lower().str.contains(search_q, na=False)
                    | filtered_pl["brand"].str.lower().str.contains(search_q, na=False)
                    | filtered_pl["store_id"].str.lower().str.contains(search_q, na=False)
                )
                filtered_pl = filtered_pl[mask]
            filtered_pl = filtered_pl.reset_index(drop=True)

            if filtered_pl.empty:
                st.warning("No flagged SKUs match the active filters.")
            else:
                st.dataframe(
                    filtered_pl[
                        [
                            "rank",
                            "priority_tier",
                            "sku_id",
                            "product_name",
                            "category",
                            "recorded_inventory",
                            "zero_sales_streak",
                            "confidence",
                            "estimated_daily_revenue_at_risk",
                            "workflow_status",
                            "manager_status",
                            "snooze_badge",
                        ]
                    ],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "rank": st.column_config.NumberColumn("R5 Rank", format="%d"),
                        "priority_tier": st.column_config.TextColumn("Priority"),
                        "sku_id": st.column_config.TextColumn("SKU ID"),
                        "product_name": st.column_config.TextColumn("Product Name"),
                        "category": st.column_config.TextColumn("Category"),
                        "recorded_inventory": st.column_config.NumberColumn("Stock (D-1)", format="%.0f"),
                        "zero_sales_streak": st.column_config.NumberColumn("Streak (Days)", format="%d"),
                        "confidence": st.column_config.NumberColumn(
                            "Suspicion Score",
                            format="%.4f",
                            help="Monotonic R5 anomaly score in [0, 1], not a calibrated probability.",
                        ),
                        "estimated_daily_revenue_at_risk": st.column_config.NumberColumn("Daily Exposure", format="INR %.2f"),
                        "workflow_status": st.column_config.TextColumn("Workflow Status"),
                        "manager_status": st.column_config.TextColumn("Physical Outcome"),
                        "snooze_badge": st.column_config.TextColumn("Badge"),
                    },
                )

                st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
                sel_col1, sel_col2 = st.columns([2.5, 1.0], vertical_alignment="bottom")
                pl_sku = sel_col1.selectbox(
                    "Select product to inspect",
                    options=filtered_pl["sku_id"].tolist(),
                    format_func=lambda s: f"{s} — {sku_name_map.get(s, '')}",
                    key="pl_quick_sku",
                )
                with sel_col2:
                    if st.button("Investigate →", type="primary", width="stretch", key="pl_investigate_btn"):
                        st.session_state["selected_sku"] = pl_sku
                        _navigate_to("Alert Investigation")
                        st.rerun()

                pl_wf = workflow_map.get(pl_sku, {}).get("workflow_status", "Pending")
                pl_phys = feedback_map.get(pl_sku, {}).get("status", "Pending investigation")
                st.markdown(
                    f'<div style="margin:0.35rem 0 0.5rem 0;display:flex;gap:0.45rem;align-items:center;flex-wrap:wrap;">'
                    f'<span style="font-size:0.78rem;color:#475569;font-weight:600;">Selected SKU Status:</span>'
                    f'{_workflow_pill_html(pl_wf)}'
                    f'<span class="pill pill-slate">Physical: {html.escape(pl_phys)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
                _render_manager_feedback_card(
                    selected_store,
                    pl_sku,
                    selected_date,
                    feedback_map,
                    key_prefix="pl",
                )

    # ==========================================================================
    # PAGE 4: ALERT INVESTIGATION
    # ==========================================================================
    elif nav_page == "Alert Investigation":
        render_page_header(
            "Alert Investigation",
            "SKU Evidence & Manager Audit",
            f"Inspect D-1 sales vs. inventory history and log verification outcomes for {_format_store_label(selected_store, store_meta)}.",
        )

        selected_sku = st.selectbox(
            "Select a flagged SKU to inspect",
            options=sku_options,
            index=0,
            format_func=lambda sku: f"{sku} — {sku_name_map.get(sku, '')}",
            key="selected_sku",
        )

        selected_rows = operational_df[operational_df["sku_id"] == selected_sku]
        if selected_rows.empty:
            st.warning("Selected SKU is not present in the current store-day list.")
        else:
            item = selected_rows.iloc[0]
            wf_record = workflow_map.get(selected_sku, {})
            cur_wf_status = wf_record.get("workflow_status", "Pending")
            with st.container(border=True):
                tier = item["priority_tier"]
                pill_cls = "pill-red" if tier == "High" else ("pill-amber" if tier == "Elevated" else "pill-blue")
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.4rem;">
                        <div>
                            <span style="font-size:1.12rem;font-weight:800;color:#0B192E;">{html.escape(str(item['product_name']))}</span>
                            <span style="color:#64748B;font-size:0.88rem;"> &middot; <code>{html.escape(str(item['sku_id']))}</code></span>
                        </div>
                        <div style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                            <span class="pill {pill_cls}">{tier} &middot; R5 Rank #{int(item['rank'])}</span>
                            {_workflow_pill_html(cur_wf_status)}
                            <span class="pill pill-slate">Physical: {html.escape(str(item['manager_status']))}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="notice-bar"><strong>Alert Reason:</strong> {html.escape(str(item["reason"]))} '
                    f'&middot; Category: <strong>{html.escape(str(item["category"]))}</strong> '
                    f'&middot; Brand: <strong>{html.escape(str(item["brand"]))}</strong></div>',
                    unsafe_allow_html=True,
                )

                lookback_days = st.segmented_control(
                    "Historical lookback window (ending at D-1)",
                    options=[30, 60, 90],
                    default=30,
                    format_func=lambda d: f"Last {d} days",
                    key="history_lookback_days",
                ) or 30

                history_df = load_sku_history(
                    SALES_INVENTORY_PARQUET_PATH,
                    selected_store,
                    selected_sku,
                    d_minus_1_str,
                    int(lookback_days),
                )
                last_pos_date = load_last_positive_sale_date(
                    SALES_INVENTORY_PARQUET_PATH,
                    selected_store,
                    selected_sku,
                    d_minus_1_str,
                )
                latest_inv_short = (
                    f"{float(item['recorded_inventory']):.0f} units"
                    if pd.notna(item["recorded_inventory"])
                    else "Missing"
                )
                latest_inv_date = d_minus_1_str
                if not history_df.empty and history_df["on_hand_eod"].notna().any():
                    latest_row = history_df.loc[history_df["on_hand_eod"].notna()].iloc[-1]
                    latest_inv_short = f"{float(latest_row['on_hand_eod']):.0f} units"
                    latest_inv_date = pd.Timestamp(latest_row["date"]).strftime("%Y-%m-%d")

                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Stock (<= D-1)", latest_inv_short, help=f"Latest recorded EOD stock as of {latest_inv_date}")
                e2.metric("Last sale date", last_pos_date or "None recorded")
                e3.metric("Zero-sales streak (D-1)", f"{int(item['zero_sales_streak'])} days")
                e4.metric("R5 Rank / Suspicion Score", f"#{int(item['rank'])} ({float(item['confidence']):.4f})")

                e5, e6, e7 = st.columns(3)
                e5.metric("Est. normal daily demand", f"{float(item['estimated_daily_demand']):.2f} units/day")
                e6.metric("Cross-store zero share (3D)", f"{float(item['cross_store_activity']) * 100:.1f}%")
                e7.metric("Est. daily revenue at risk", f"INR {float(item['estimated_daily_revenue_at_risk']):,.2f}")

                if history_df.empty:
                    st.warning(f"No historical records found for `{selected_sku}` through `{d_minus_1_str}`.")
                else:
                    fig = make_subplots(specs=[[{"secondary_y": True}]])
                    fig.add_trace(
                        go.Bar(
                            x=history_df["date"],
                            y=history_df["units_sold"],
                            name="Daily Units Sold",
                            marker_color=BLUE_600,
                            opacity=0.82,
                        ),
                        secondary_y=False,
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=history_df["date"],
                            y=history_df["on_hand_eod"],
                            name="Recorded EOD Inventory",
                            mode="lines+markers",
                            line={"color": RED_600, "width": 2.2},
                            marker={"size": 5, "color": RED_600},
                            connectgaps=False,
                        ),
                        secondary_y=True,
                    )
                    streak_days = int(item["zero_sales_streak"])
                    streak_start_ts = audit_ts - pd.Timedelta(days=streak_days)
                    visible_start = pd.Timestamp(history_df["date"].min()).normalize()
                    visible_end = pd.Timestamp(history_df["date"].max()).normalize()
                    if streak_days >= 1 and visible_end >= streak_start_ts:
                        fig.add_vrect(
                            x0=max(streak_start_ts, visible_start),
                            x1=min(d_minus_1_ts, visible_end) + pd.Timedelta(hours=12),
                            fillcolor="rgba(217, 119, 6, 0.16)",
                            line_width=0,
                            annotation_text=f"Zero-sales streak ({streak_days}d through D-1)",
                            annotation_position="top left",
                        )
                    fig = apply_plotly_theme(
                        fig,
                        height=380,
                        title=f"{selected_sku} — Daily Sales vs. Recorded EOD Inventory",
                        subtitle=f"Last {lookback_days} days ending strictly at {d_minus_1_str} (D-1)",
                    )
                    fig.update_yaxes(title_text="Daily Units Sold", secondary_y=False, rangemode="tozero")
                    fig.update_yaxes(title_text="Recorded EOD Inventory", secondary_y=True, rangemode="tozero", showgrid=False)
                    st.plotly_chart(fig, width="stretch")

                st.caption(
                    f"Temporal safeguard: strictly ends at `{d_minus_1_str}` (D-1). "
                    f"Suspicion Score `{float(item['confidence']):.4f}` is an R5 anomaly-score transform in [0, 1], not a calibrated probability."
                )

            # Link physically verified, eligible slow-moving products to Smart Offers
            cur_fb_rec = feedback_map.get(selected_sku, {})
            if (
                cur_fb_rec.get("status") == "Stock physically available"
                and cur_fb_rec.get("audit_date") == selected_date
            ):
                full_sku_df_inv = load_full_sku_master(SKU_MASTER_PATH)
                promo_cal_inv = load_promotion_calendar(PROMOTION_CALENDAR_PATH)
                offer_sales_inv = load_smart_offer_sales(
                    SALES_INVENTORY_PARQUET_PATH, selected_store, selected_date
                )
                r5_set_inv = set(store_day_alerts["sku_id"].astype(str).tolist())
                rec_inv_df = generate_discount_recommendations(
                    sales_df=offer_sales_inv,
                    sku_master=full_sku_df_inv,
                    audit_date=selected_date,
                    store_id=selected_store,
                    feedback_map=feedback_map,
                    r5_alert_skus=r5_set_inv,
                    promo_calendar_df=promo_cal_inv,
                    store_info=store_meta.get(selected_store, {}),
                )
                match_offer = rec_inv_df[
                    (rec_inv_df["sku_id"] == selected_sku)
                    & (rec_inv_df["actionable"])
                    & (~rec_inv_df["discount_withheld"])
                ]
                if not match_offer.empty:
                    matched_offer = match_offer.iloc[0]
                    so_c1, so_c2 = st.columns([2.6, 1.0], vertical_alignment="center")
                    so_c1.success(
                        f"**Eligible for Smart Offers:** `{selected_sku}` is physically verified and qualifies for a "
                        f"**{int(matched_offer['recommended_discount_pct'])}% {matched_offer['recommended_offer_type']}** "
                        f"(INR {matched_offer['discounted_price_inr']:.2f})."
                    )
                    if so_c2.button("Open in Smart Offers →", type="primary", width="stretch", key=f"goto_smart_offers_{selected_sku}"):
                        st.session_state["offer_selected_sku"] = selected_sku
                        _navigate_to("Smart Offers & Promotions")
                        st.rerun()

            c_chk, c_wf, c_fb = st.columns([1.0, 1.0, 1.1], gap="medium")
            with c_chk:
                with st.container(border=True):
                    st.markdown('<div class="sec-title">Recommended Verification Actions</div>', unsafe_allow_html=True)
                    phys_status = str(item["manager_status"])
                    if phys_status == "Stock physically available":
                        st.markdown(
                            "- **Check Smart Offers eligibility:** Stock is physically present; review for a margin-safe discount if slow-moving.\n"
                            "- **Check facing & signage:** Confirm shelf label and visibility are intact.\n"
                            "- **Update workflow status:** Mark as **Closed–False Positive** or **Resolved** once actioned."
                        )
                    elif phys_status in ("Physical shelf stock-out confirmed", "Inventory discrepancy confirmed"):
                        st.markdown(
                            "- **Backroom inspection:** Check backroom overstock and top-stock bays for unstocked units.\n"
                            "- **Inventory reconciliation:** Submit an authorized cycle-count adjustment to correct `on_hand_eod`.\n"
                            "- **Update workflow status:** Mark as **Resolved** after replenishment or adjustment."
                        )
                    else:
                        st.markdown(
                            "- **Shelf verification:** Confirm whether units are physically present at the primary facing.\n"
                            "- **Backroom inspection:** Inspect backroom overstock and top-stock bays if the shelf is empty.\n"
                            "- **Inventory reconciliation:** Compare `on_hand_eod` against counted units and log the outcome."
                        )
            with c_wf:
                with st.container(border=True):
                    st.markdown(f'<div class="sec-title">Workflow Status — {html.escape(selected_sku)}</div>', unsafe_allow_html=True)
                    st.markdown(
                        f'<div style="margin-bottom:0.45rem;">Current: {_workflow_pill_html(cur_wf_status)}</div>',
                        unsafe_allow_html=True,
                    )
                    with st.form(f"wf_status_form_{selected_sku}", clear_on_submit=False):
                        wf_idx = (
                            WORKFLOW_STATUS_OPTIONS.index(cur_wf_status)
                            if cur_wf_status in WORKFLOW_STATUS_OPTIONS
                            else 0
                        )
                        chosen_wf = st.selectbox(
                            "Workflow status",
                            options=list(WORKFLOW_STATUS_OPTIONS),
                            index=wf_idx,
                            key=f"wf_choice_{selected_sku}",
                        )
                        chosen_assignee = st.text_input(
                            "Assignee (optional)",
                            value=wf_record.get("assignee", ""),
                            placeholder="e.g. Store Associate A",
                            key=f"wf_assignee_{selected_sku}",
                        )
                        chosen_wf_notes = st.text_area(
                            "Workflow notes (optional)",
                            value=wf_record.get("notes", ""),
                            key=f"wf_notes_{selected_sku}",
                        )
                        if st.form_submit_button("Save workflow status", type="primary", width="stretch"):
                            save_workflow_status(
                                store_id=selected_store,
                                sku_id=selected_sku,
                                audit_date=selected_date,
                                workflow_status=chosen_wf,
                                assignee=chosen_assignee,
                                notes=chosen_wf_notes,
                                db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH,
                            )
                            st.success(f"Saved workflow status ({chosen_wf}) for `{selected_sku}`.")
                            st.rerun()
            with c_fb:
                _render_manager_feedback_card(
                    selected_store, selected_sku, selected_date, feedback_map, key_prefix="inv"
                )

    # ==========================================================================
    # PAGE 5: INVENTORY ANALYTICS
    # ==========================================================================
    elif nav_page == "Inventory Analytics":
        render_page_header(
            "Inventory Analytics",
            "Chain-Wide Descriptive Sales & Stock Patterns",
            f"Descriptive historical analytics through {d_minus_1_str} (D-1). Zero-sales observations alone do not confirm phantom stock-outs.",
        )

        st.markdown(
            '<div class="notice-bar"><strong>Descriptive Analytics Notice:</strong> Charts below summarize observed historical sales and zero-sales rates from the Parquet panel—not every zero-sales day is a phantom stock-out (slow movers and promotions cause natural zeros).</div>',
            unsafe_allow_html=True,
        )

        ana_days = st.segmented_control(
            "Historical window (ending at D-1)",
            options=[14, 30, 60],
            default=30,
            format_func=lambda d: f"Last {d} days",
            key="inv_ana_days",
        ) or 30

        win_df = load_window_inventory_analytics(
            SALES_INVENTORY_PARQUET_PATH, d_minus_1_str, int(ana_days)
        )
        if win_df.empty:
            st.warning("No historical Parquet data available for this window.")
        else:
            store_fmt_df = pd.DataFrame(
                [
                    {"store_id": sid, "format": info.get("format", "Unknown")}
                    for sid, info in store_meta.items()
                ]
            )
            win_with_fmt = win_df.merge(store_fmt_df, on="store_id", how="left")
            win_with_fmt["format"] = win_with_fmt["format"].fillna("Unknown")

            a1, a2 = st.columns(2, gap="medium")
            with a1:
                with st.container(border=True):
                    fmt_daily = (
                        win_with_fmt.groupby(["date", "format"], as_index=False)["units_sold"]
                        .mean()
                    )
                    ffig = go.Figure()
                    for fmt_name, color in [("Hyper", NAVY_900), ("Market", BLUE_600), ("Express", TEAL_600)]:
                        sub_f = fmt_daily[fmt_daily["format"] == fmt_name].sort_values("date")
                        if not sub_f.empty:
                            ffig.add_trace(
                                go.Scatter(x=sub_f["date"], y=sub_f["units_sold"], name=fmt_name, mode="lines", line={"color": color, "width": 2})
                            )
                    ffig = apply_plotly_theme(
                        ffig,
                        height=330,
                        title="Mean Daily Units Sold per SKU by Store Format",
                        subtitle=f"Descriptive historical trend through {d_minus_1_str}",
                    )
                    st.plotly_chart(ffig, width="stretch")

            with a2:
                with st.container(border=True):
                    cat_win = win_df.merge(sku_meta_df, on="sku_id", how="left")
                    cat_win["category"] = cat_win["category"].fillna("Uncategorized")
                    cat_win["is_zero"] = (cat_win["units_sold"].notna() & (cat_win["units_sold"] == 0)).astype(float)
                    cat_z = (
                        cat_win.groupby("category", as_index=False)["is_zero"]
                        .mean()
                        .sort_values("is_zero", ascending=False)
                        .head(10)
                        .iloc[::-1]
                    )
                    zfig = go.Figure(
                        go.Bar(
                            x=cat_z["is_zero"] * 100.0,
                            y=cat_z["category"],
                            orientation="h",
                            marker_color=AMBER_600,
                            hovertemplate="%{y}<br>Zero-Sales Rate: %{x:.1f}%<extra></extra>",
                        )
                    )
                    zfig = apply_plotly_theme(
                        zfig,
                        height=330,
                        title="Category-Level Zero-Sales Observation Rate (%)",
                        subtitle="Descriptive rate (includes normal slow-mover zeros)",
                    )
                    zfig.update_xaxes(title_text="Zero-Sales Share (%)")
                    st.plotly_chart(zfig, width="stretch")

            with st.container(border=True):
                st_sum = (
                    win_with_fmt.groupby(["store_id", "format"], as_index=False)
                    .agg(
                        total_units=("units_sold", "sum"),
                        mean_eod_stock=("on_hand_eod", "mean"),
                    )
                )
                sc_fig = go.Figure(
                    go.Scatter(
                        x=st_sum["mean_eod_stock"],
                        y=st_sum["total_units"],
                        mode="markers+text",
                        text=st_sum["store_id"],
                        textposition="top center",
                        marker={"size": 10, "color": BLUE_600},
                        hovertemplate="%{text}<br>Mean Stock: %{x:.1f}<br>Total Units: %{y:,.0f}<extra></extra>",
                    )
                )
                sc_fig = apply_plotly_theme(
                    sc_fig,
                    height=330,
                    title=f"Store Comparison: Mean EOD Stock vs. Total Units Sold (Last {ana_days}d)",
                    subtitle="Filtered Parquet aggregation through D-1",
                )
                sc_fig.update_xaxes(title_text="Mean EOD Recorded Stock (Units)")
                sc_fig.update_yaxes(title_text="Total Units Sold")
                st.plotly_chart(sc_fig, width="stretch")

    # ==========================================================================
    # PAGE 6: MODEL PERFORMANCE
    # ==========================================================================
    elif nav_page == "Model Performance":
        render_page_header(
            "Model Performance",
            "R5 Development Evaluation (Public Dev Split Only)",
            "Scored with the official organiser evaluate.py on 2026-06-04 to 2026-09-02 across 13 dev-labelled stores. Hidden competition labels are never accessed.",
        )

        if not dev_score_data:
            st.info("`score.json` not found in project root.")
        else:
            p20 = float(dev_score_data.get("primary_score", 0.0))
            r_rec = float(dev_score_data.get("row_recall", 0.0))
            e_rec = float(dev_score_data.get("episode_recall", 0.0))
            d_sh = float(dev_score_data.get("share_of_flags_on_delisted_decoys", 0.0))

            mp1, mp2, mp3, mp4 = st.columns(4)
            with mp1:
                render_kpi_card("R5 Precision@20 (Dev)", f"{p20:.4f}", "+0.0522 vs 0.3965 baseline (+5.22 pp)", accent="teal")
            with mp2:
                render_kpi_card("Row Recall (Dev)", f"{r_rec:.4f}", "10,617 of 23,156 positive rows", accent="blue")
            with mp3:
                render_kpi_card("Episode Recall (Dev)", f"{e_rec:.4f}", "Caught positive episodes", accent="navy")
            with mp4:
                render_kpi_card("Delisted Decoy Share", f"{d_sh:.4%}", "99.7% reduction vs baseline (5.20%)", accent="amber")

            st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
            m_l, m_r = st.columns(2, gap="medium")
            with m_l:
                with st.container(border=True):
                    by_store = dev_score_data.get("precision_at_20_by_store", {})
                    if by_store:
                        st_items = sorted(by_store.items(), key=lambda kv: kv[1])
                        st_fig = go.Figure(
                            go.Bar(
                                x=[v for _, v in st_items],
                                y=[_format_store_label(k, store_meta) for k, _ in st_items],
                                orientation="h",
                                marker_color=TEAL_600,
                                hovertemplate="%{y}<br>Dev Precision@20: %{x:.4f}<extra></extra>",
                            )
                        )
                        st_fig = apply_plotly_theme(
                            st_fig,
                            height=360,
                            title="Development Precision@20 by Store (13 Dev Stores)",
                            subtitle="Public dev_truth.csv evaluation only",
                        )
                        st.plotly_chart(st_fig, width="stretch")

            with m_r:
                with st.container(border=True):
                    by_date = dev_score_data.get("precision_at_20_by_date", {})
                    if by_date:
                        dt_items = sorted(by_date.items())
                        dt_fig = go.Figure(
                            go.Scatter(
                                x=[k for k, _ in dt_items],
                                y=[v for _, v in dt_items],
                                mode="lines",
                                line={"color": BLUE_600, "width": 2.2},
                                hovertemplate="Date: %{x}<br>Dev Precision@20: %{y:.4f}<extra></extra>",
                            )
                        )
                        dt_fig = apply_plotly_theme(
                            dt_fig,
                            height=360,
                            title="Development Precision@20 Over Time",
                            subtitle="2026-06-04 to 2026-09-02 (official evaluate.py)",
                        )
                        st.plotly_chart(dt_fig, width="stretch")

    # ==========================================================================
    # PAGE 7: BUSINESS IMPACT
    # ==========================================================================
    elif nav_page == "Business Impact":
        render_page_header(
            "Business Impact",
            f"Financial Exposure & Recovery Scenarios · {_format_store_label(selected_store, store_meta)}",
            f"Illustrative revenue exposure calculated with Decimal (ROUND_HALF_UP) across unique R5-flagged SKUs on {selected_date}.",
        )

        with st.container(border=True):
            recovery_rate = st.slider(
                "Assumed recovery rate (%)",
                min_value=0,
                max_value=100,
                value=50,
                step=5,
                key="recovery_rate_slider",
            )
            fin = compute_financial_impact(store_day_alerts, recovery_rate_pct=recovery_rate)

            f1, f2, f3 = st.columns(3)
            with f1:
                render_kpi_card("Est. Daily Revenue at Risk", f"INR {fin['daily_exposure']:,.2f}", f"Unique SKUs on {selected_date}", accent="amber")
            with f2:
                render_kpi_card("Annualized Exposure (x365)", f"INR {fin['annualized_exposure']:,.2f}", "Assumes sustained daily exposure", accent="navy")
            with f3:
                render_kpi_card(f"Potential Annual Recovery ({recovery_rate}%)", f"INR {fin['selected_recovery']:,.2f}", "Illustrative scenario only", accent="teal")

            st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
            s1, s2, s3 = st.columns(3)
            with s1:
                render_kpi_card("25% Recovery Scenario", f"INR {fin['scenario_25']:,.2f}", "Conservative scenario", accent="blue")
            with s2:
                render_kpi_card("50% Recovery Scenario", f"INR {fin['scenario_50']:,.2f}", "Moderate scenario", accent="teal")
            with s3:
                render_kpi_card("75% Recovery Scenario", f"INR {fin['scenario_75']:,.2f}", "Optimistic scenario", accent="red")

        st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)
        cf1, cf2 = st.columns(2, gap="medium")
        with cf1:
            with st.container(border=True):
                scen_labels = ["25%", "50%", "75%", f"Selected ({recovery_rate}%)"]
                scen_vals = [
                    float(fin["scenario_25"]),
                    float(fin["scenario_50"]),
                    float(fin["scenario_75"]),
                    float(fin["selected_recovery"]),
                ]
                scen_fig = go.Figure(
                    go.Bar(
                        x=scen_labels,
                        y=scen_vals,
                        marker_color=[NAVY_900, BLUE_600, TEAL_600, AMBER_600],
                        text=[f"INR {v:,.0f}" for v in scen_vals],
                        textposition="auto",
                    )
                )
                scen_fig = apply_plotly_theme(
                    scen_fig,
                    height=320,
                    title="Illustrative Annual Recovery Scenarios",
                    subtitle=f"{selected_store} · {selected_date}",
                )
                st.plotly_chart(scen_fig, width="stretch")

        with cf2:
            with st.container(border=True):
                top5_rev = (
                    store_day_alerts.drop_duplicates(subset=["sku_id"])
                    .sort_values(["estimated_daily_revenue_at_risk", "rank"], ascending=[False, True], kind="mergesort")
                    .head(5)
                    .iloc[::-1]
                )
                if not top5_rev.empty:
                    rev_fig = go.Figure(
                        go.Bar(
                            x=top5_rev["estimated_daily_revenue_at_risk"],
                            y=[f"{sku} (R5 #{int(rk)})" for sku, rk in zip(top5_rev["sku_id"], top5_rev["rank"])],
                            orientation="h",
                            marker_color=TEAL_600,
                            text=[f"INR {float(v):,.2f}" for v in top5_rev["estimated_daily_revenue_at_risk"]],
                            textposition="auto",
                        )
                    )
                    rev_fig = apply_plotly_theme(
                        rev_fig,
                        height=320,
                        title="Top 5 SKUs by Daily Revenue Exposure",
                        subtitle="Sorted by INR exposure (original R5 rank shown)",
                    )
                    st.plotly_chart(rev_fig, width="stretch")

        st.info(
            "- **Methodology:** SKU daily exposure = estimated daily demand × unit price (pre-rounded to 2 decimal places in `agent_alerts.csv`); store daily exposure sums unique flagged SKUs using `Decimal` (`ROUND_HALF_UP`).\n"
            "- **Illustrative scenarios:** Potential annual recovery figures are illustrative scenarios, not guaranteed recovery.\n"
            "- **Annualization assumption:** Multiplying by 365 assumes sustained comparable daily exposure.\n"
            "- **Revenue vs. profit:** Revenue at risk is gross sales exposure, not profit margin.\n"
            "- **No double-counting:** Repeated alerts across dates must not be summed as independent annual losses.\n"
            "- **Suspicion Score:** Detection `confidence` is a monotonic R5 anomaly-score transform in `[0, 1]`, not a calibrated probability.",
            title="Financial Methodology & Disclaimers",
        )

    # ==========================================================================
    # PAGE 8: MANAGER ACTIONS
    # ==========================================================================
    elif nav_page == "Manager Actions":
        render_page_header(
            "Manager Actions",
            f"Persistent Audit Feedback & Snooze Workflow · {_format_store_label(selected_store, store_meta)}",
            "Record shelf verification outcomes and snooze alerts relative to the audit date. Saved locally in SQLite.",
        )

        action_sku = st.selectbox(
            "SKU to update",
            options=sku_options,
            index=0,
            format_func=lambda sku: f"{sku} — {sku_name_map.get(sku, '')}",
            key="action_selected_sku",
        )
        _render_manager_feedback_card(
            selected_store, action_sku, selected_date, feedback_map, key_prefix="mgr"
        )

        with st.container(border=True):
            st.markdown('<div class="sec-title">Manager Action History</div>', unsafe_allow_html=True)
            history_records = get_feedback_history(
                store_id=selected_store,
                limit=50,
                db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH,
            )
            if history_records.empty:
                st.caption(f"No manager actions recorded yet for `{selected_store}`.")
            else:
                st.dataframe(
                    history_records[
                        ["created_at", "audit_date", "store_id", "sku_id", "status", "snooze_until", "notes"]
                    ],
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "created_at": st.column_config.TextColumn("Logged Timestamp (UTC)"),
                        "audit_date": st.column_config.TextColumn("Audit Date"),
                        "store_id": st.column_config.TextColumn("Store ID"),
                        "sku_id": st.column_config.TextColumn("SKU ID"),
                        "status": st.column_config.TextColumn("Status"),
                        "snooze_until": st.column_config.TextColumn("Snooze Expiry"),
                        "notes": st.column_config.TextColumn("Notes"),
                    },
                )

    # ==========================================================================
    # PAGE 9: SMART OFFERS & PROMOTIONS
    # ==========================================================================
    elif nav_page == "Smart Offers & Promotions":
        st.markdown(
            f"""
            <div class="hero-banner">
                <div class="hero-kicker">Margin-Safe Slow-Mover Extension &middot; {_format_store_label(selected_store, store_meta)}</div>
                <div class="hero-title">Smart Offers &amp; Promotions</div>
                <p class="hero-subtitle">
                    Identifies slow-moving SKUs with positive D-1 stock and declining sales (D-56..D-29 vs. D-28..D-1).
                    Actionable discounts activate only after manager physical stock verification and retain at least 25% unit gross margin.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        full_sku_df = load_full_sku_master(SKU_MASTER_PATH)
        promo_cal_df = load_promotion_calendar(PROMOTION_CALENDAR_PATH)
        offer_sales_df = load_smart_offer_sales(
            SALES_INVENTORY_PARQUET_PATH, selected_store, selected_date
        )
        r5_skus_for_day = set(store_day_alerts["sku_id"].astype(str).tolist())
        promo_decisions_map = get_latest_promotion_decisions(
            selected_store,
            audit_date=selected_date,
            db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH,
        )

        rec_df = generate_discount_recommendations(
            sales_df=offer_sales_df,
            sku_master=full_sku_df,
            audit_date=selected_date,
            store_id=selected_store,
            feedback_map=feedback_map,
            r5_alert_skus=r5_skus_for_day,
            promo_calendar_df=promo_cal_df,
            store_info=store_meta.get(selected_store, {}),
        )

        n_potential = len(rec_df)
        n_verified = int((rec_df["verification_status"] == VERIFIED_AVAILABLE).sum()) if not rec_df.empty else 0
        n_unverified = int((rec_df["verification_status"] == VERIFICATION_REQUIRED).sum()) if not rec_df.empty else 0
        n_eligible = int((rec_df["actionable"] & (~rec_df["discount_withheld"])).sum()) if not rec_df.empty else 0

        offer_kpi_1, offer_kpi_2, offer_kpi_3, offer_kpi_4 = st.columns(4)
        with offer_kpi_1:
            render_kpi_card("Potential Slow-Movers", f"{n_potential}", f"Audit date: {selected_date}", accent="navy")
        with offer_kpi_2:
            render_kpi_card("Physically Verified", f"{n_verified}", "Confirmed on shelf for audit", accent="teal")
        with offer_kpi_3:
            render_kpi_card("Verification Required", f"{n_unverified}", "Conditional simulation only", accent="amber")
        with offer_kpi_4:
            render_kpi_card("Eligible Promotions", f"{n_eligible}", "Verified & margin-safe", accent="blue")

        st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

        if rec_df.empty:
            st.info(
                f"No slow-moving candidates met the eligibility criteria for {_format_store_label(selected_store, store_meta)} "
                f"on {selected_date} (data strictly <= {d_minus_1_str})."
            )
        else:
            rec_df["promo_decision"] = rec_df["sku_id"].map(
                lambda s: promo_decisions_map.get(s, {}).get("decision", "Pending review")
            )

            with st.container(border=True):
                filter_col1, filter_col2, filter_col3 = st.columns([1.4, 1.0, 1.1])
                offer_search = filter_col1.text_input(
                    "Search slow-moving product name, SKU, or brand",
                    value="",
                    placeholder="e.g. SKU-NQ41ZN or FreshFolk",
                    key="offer_search",
                ).strip().lower()
                offer_cats = ["All categories"] + sorted(
                    [c for c in rec_df["category"].dropna().unique().tolist() if c]
                )
                offer_cat = filter_col2.selectbox("Category", options=offer_cats, index=0, key="offer_cat_filter")
                ver_options = ["All statuses"] + sorted(rec_df["verification_status"].unique().tolist())
                offer_ver = filter_col3.selectbox("Verification status", options=ver_options, index=0, key="offer_ver_filter")

                filtered_rec = rec_df.copy()
                if offer_cat != "All categories":
                    filtered_rec = filtered_rec[filtered_rec["category"] == offer_cat]
                if offer_ver != "All statuses":
                    filtered_rec = filtered_rec[filtered_rec["verification_status"] == offer_ver]
                if offer_search:
                    omask = (
                        filtered_rec["sku_id"].str.lower().str.contains(offer_search, na=False)
                        | filtered_rec["sku_name"].str.lower().str.contains(offer_search, na=False)
                        | filtered_rec["brand"].str.lower().str.contains(offer_search, na=False)
                    )
                    filtered_rec = filtered_rec[omask]
                filtered_rec = filtered_rec.reset_index(drop=True)

                if filtered_rec.empty:
                    st.warning("No slow-moving candidates match the active filters.")
                else:
                    st.dataframe(
                        filtered_rec[
                            [
                                "sku_id",
                                "sku_name",
                                "category",
                                "verification_status",
                                "recorded_inventory_d1",
                                "sales_decline_pct",
                                "estimated_days_of_inventory",
                                "recommended_offer_type",
                                "recommended_discount_pct",
                                "discounted_price_inr",
                                "promo_decision",
                            ]
                        ],
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "sku_id": st.column_config.TextColumn("SKU ID"),
                            "sku_name": st.column_config.TextColumn("Product Name"),
                            "category": st.column_config.TextColumn("Category"),
                            "verification_status": st.column_config.TextColumn("Verification Status"),
                            "recorded_inventory_d1": st.column_config.NumberColumn("Stock (D-1)", format="%d"),
                            "sales_decline_pct": st.column_config.NumberColumn("Sales Decline", format="%.1f%%"),
                            "estimated_days_of_inventory": st.column_config.NumberColumn("Days of Inv", format="%.1f"),
                            "recommended_offer_type": st.column_config.TextColumn("Recommended Offer"),
                            "recommended_discount_pct": st.column_config.NumberColumn("Rec. Disc %", format="%d%%"),
                            "discounted_price_inr": st.column_config.NumberColumn("Promo Price", format="INR %.2f"),
                            "promo_decision": st.column_config.TextColumn("Decision"),
                        },
                    )

                    offer_sku = st.selectbox(
                        "Select slow-moving SKU for detail, simulation & verification",
                        options=filtered_rec["sku_id"].tolist(),
                        format_func=lambda s: f"{s} — {sku_name_map.get(s, filtered_rec.loc[filtered_rec['sku_id'] == s, 'sku_name'].iloc[0])}",
                        key="offer_selected_sku",
                    )
                    selected_offer = filtered_rec[filtered_rec["sku_id"] == offer_sku].iloc[0]

                    if selected_offer["verification_status"] == VERIFIED_AVAILABLE:
                        st.markdown(
                            '<div class="notice-bar"><strong>Verified Available:</strong> Physical stock confirmed for this audit. Promotion recommendation is eligible for approval.</div>',
                            unsafe_allow_html=True,
                        )
                    elif selected_offer["verification_status"] == VERIFICATION_REQUIRED:
                        st.markdown(
                            '<div class="notice-warn"><strong>Physical Verification Required:</strong> Discount figures below are conditional simulations only. Confirm shelf availability below before approving a promotion.</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.error(
                            f"**{selected_offer['verification_status']}**: This SKU is excluded from actionable promotions."
                        )

                    # Clear 6-card summary for the selected product
                    sc1, sc2, sc3 = st.columns(3, gap="small")
                    with sc1:
                        render_kpi_card(
                            "Sales Decline",
                            f"{selected_offer['sales_decline_pct']:.1f}%",
                            f"{selected_offer['hist_avg_sales']:.2f} \u2192 {selected_offer['recent_avg_sales']:.2f} units/day",
                            accent="amber",
                        )
                    with sc2:
                        render_kpi_card(
                            "Available Recorded Stock",
                            f"{int(selected_offer['recorded_inventory_d1'])} units",
                            f"{selected_offer['estimated_days_of_inventory']:.1f} days of cover (D-1)",
                            accent="navy",
                        )
                    with sc3:
                        render_kpi_card(
                            "Original Price",
                            f"INR {selected_offer['unit_price_inr']:.2f}",
                            f"Unit cost: INR {selected_offer['unit_cost_inr']:.2f}",
                            accent="blue",
                        )

                    st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

                    is_offer_eligible = bool(selected_offer["actionable"]) and not bool(selected_offer["discount_withheld"])
                    disc_card_title = "Suggested Discount" if is_offer_eligible else "Simulated Discount"
                    price_card_title = "Discounted Price" if is_offer_eligible else "Simulated Promo Price"
                    disc_card_delta = (
                        f"{selected_offer['recommended_offer_type']}"
                        if is_offer_eligible
                        else f"{selected_offer['recommended_offer_type']} (Conditional simulation)"
                    )

                    sc4, sc5, sc6 = st.columns(3, gap="small")
                    with sc4:
                        render_kpi_card(
                            disc_card_title,
                            f"{int(selected_offer['recommended_discount_pct'])}%",
                            disc_card_delta,
                            accent="teal" if not bool(selected_offer["discount_withheld"]) else "red",
                        )
                    with sc5:
                        render_kpi_card(
                            price_card_title,
                            f"INR {selected_offer['discounted_price_inr']:.2f}",
                            f"Safe margin cap: {int(selected_offer['margin_protected_cap_pct'])}%",
                            accent="teal",
                        )
                    with sc6:
                        render_kpi_card(
                            "Remaining Unit Margin",
                            f"INR {selected_offer['remaining_unit_margin_inr']:.2f}",
                            f"Original margin: INR {selected_offer['original_unit_margin_inr']:.2f}",
                            accent="blue",
                        )

                    st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

                    # Plain-English recommendation
                    sku_label = str(selected_offer["sku_name"] or offer_sku)
                    if bool(selected_offer["discount_withheld"]):
                        plain_rec = (
                            f"Hold off on discounting **{sku_label}** — no positive discount keeps at least 25% of the "
                            f"original INR {selected_offer['original_unit_margin_inr']:.2f} unit margin."
                        )
                    elif selected_offer["verification_status"] == VERIFIED_AVAILABLE:
                        plain_rec = (
                            f"Recommend a **{int(selected_offer['recommended_discount_pct'])}% {selected_offer['recommended_offer_type']}** "
                            f"on **{sku_label}**, lowering the price from **INR {selected_offer['unit_price_inr']:.2f}** to "
                            f"**INR {selected_offer['discounted_price_inr']:.2f}** while keeping **INR {selected_offer['remaining_unit_margin_inr']:.2f}** "
                            f"profit per unit. Physical stock is verified and ready for manager approval."
                        )
                    elif selected_offer["verification_status"] == VERIFICATION_REQUIRED:
                        plain_rec = (
                            f"Sales dropped **{selected_offer['sales_decline_pct']:.1f}%** with **{int(selected_offer['recorded_inventory_d1'])} units** "
                            f"in stock. If those units are physically on the shelf, offer **{int(selected_offer['recommended_discount_pct'])}% off** "
                            f"({selected_offer['recommended_offer_type']}, **INR {selected_offer['discounted_price_inr']:.2f}**), keeping "
                            f"**INR {selected_offer['remaining_unit_margin_inr']:.2f}** margin per unit. Verify shelf stock first."
                        )
                    else:
                        plain_rec = (
                            f"Do not promote **{sku_label}** right now ({selected_offer['verification_status']}). "
                            f"Resolve the shelf stock discrepancy before offering any discount."
                        )
                    st.info(f"**Recommendation:** {plain_rec}")

                    chart_col, sim_col = st.columns([1.15, 1.0], gap="medium")
                    with chart_col:
                        with st.container(border=True):
                            st.markdown('<div class="sec-title">Historical vs. Recent Sales</div>', unsafe_allow_html=True)
                            comp_fig = go.Figure(
                                go.Bar(
                                    x=["Historical (D-56..D-29)", "Recent (D-28..D-1)"],
                                    y=[float(selected_offer["hist_avg_sales"]), float(selected_offer["recent_avg_sales"])],
                                    marker_color=[NAVY_900, AMBER_600],
                                    text=[f"{selected_offer['hist_avg_sales']:.2f}/d", f"{selected_offer['recent_avg_sales']:.2f}/d"],
                                    textposition="auto",
                                )
                            )
                            comp_fig = apply_plotly_theme(
                                comp_fig,
                                height=240,
                                title=f"{offer_sku} Daily Sales Comparison",
                                subtitle=f"Shelf-life class: {selected_offer['shelf_life_class'] or 'N/A'} (context only, not expiry)",
                            )
                            comp_fig.update_yaxes(title_text="Avg Units Sold / Day")
                            st.plotly_chart(comp_fig, width="stretch")

                    with sim_col:
                        with st.container(border=True):
                            st.markdown('<div class="sec-title">Interactive Discount Simulator</div>', unsafe_allow_html=True)
                            sim_pct = st.slider(
                                "Simulate custom discount %",
                                min_value=0,
                                max_value=60,
                                value=int(selected_offer["recommended_discount_pct"]),
                                step=1,
                                key=f"sim_disc_{offer_sku}",
                            )
                            sim_res = evaluate_custom_discount(
                                selected_offer["unit_price_inr"], selected_offer["unit_cost_inr"], sim_pct
                            )
                            if not sim_res["margin_safe"]:
                                st.warning(f"Unsafe Discount Warning: {sim_res['reason']}")
                            else:
                                st.success(
                                    f"Margin-Safe Simulation ({sim_pct}%): Promo Price **INR {sim_res['discounted_price']:.2f}**, "
                                    f"Remaining Margin **INR {sim_res['remaining_margin']:.2f}** "
                                    f"(min required INR {sim_res['min_required_margin']:.2f})."
                                )
                            st.caption(f"Details: {selected_offer['explanation']}")

                    verify_col, approval_col = st.columns(2, gap="medium")
                    with verify_col:
                        _render_manager_feedback_card(
                            selected_store, offer_sku, selected_date, feedback_map, key_prefix="offer_ver"
                        )
                    with approval_col:
                        with st.container(border=True):
                            st.markdown(f'<div class="sec-title">Promotion Approval — {html.escape(offer_sku)}</div>', unsafe_allow_html=True)
                            cur_dec = promo_decisions_map.get(offer_sku, {})
                            if cur_dec:
                                st.markdown(
                                    f'<div class="notice-bar">Latest decision: <strong>{html.escape(cur_dec["decision"])}</strong> ({html.escape(cur_dec["offer_type"])} at {int(cur_dec["discount_pct"])}%, {html.escape(cur_dec["created_at"])}).</div>',
                                    unsafe_allow_html=True,
                                )
                            with st.form(f"promo_decision_form_{offer_sku}", clear_on_submit=False):
                                dec_choice = st.selectbox(
                                    "Promotion decision",
                                    options=list(PROMO_DECISION_OPTIONS),
                                    index=0,
                                    key=f"promo_dec_choice_{offer_sku}",
                                )
                                dec_notes = st.text_area(
                                    "Decision notes (optional)",
                                    value=cur_dec.get("notes", ""),
                                    key=f"promo_dec_notes_{offer_sku}",
                                )
                                if st.form_submit_button(
                                    "Save promotion decision",
                                    type="primary",
                                    width="stretch",
                                    disabled=not is_offer_eligible,
                                ):
                                    if dec_choice == "Approved" and not is_offer_eligible:
                                        st.error(
                                            "Cannot approve promotion until physical stock availability is verified for this audit."
                                        )
                                    else:
                                        save_promotion_decision(
                                            store_id=selected_store,
                                            sku_id=offer_sku,
                                            audit_date=selected_date,
                                            decision=dec_choice,
                                            offer_type=str(selected_offer["recommended_offer_type"]),
                                            discount_pct=int(selected_offer["recommended_discount_pct"]),
                                            notes=dec_notes,
                                            db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH,
                                        )
                                        st.success(f"Saved local promotion decision ({dec_choice}) for `{offer_sku}`.")
                                        st.rerun()
                            st.caption(
                                "Local record only: Approvals are saved in SQLite (`promotion_decisions`) and do not update live retail prices or ERP systems."
                            )

                    with st.container(border=True):
                        st.markdown('<div class="sec-title">Promotion Decision History</div>', unsafe_allow_html=True)
                        dec_hist = get_promotion_decision_history(
                            store_id=selected_store,
                            limit=50,
                            db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH,
                        )
                        if dec_hist.empty:
                            st.caption(f"No promotion decisions logged yet for `{selected_store}`.")
                        else:
                            st.dataframe(
                                dec_hist[["created_at", "audit_date", "sku_id", "decision", "offer_type", "discount_pct", "notes"]],
                                hide_index=True,
                                width="stretch",
                            )


def _render_manager_feedback_card(
    store_id: str,
    sku_id: str,
    audit_date: str,
    feedback_map: dict,
    key_prefix: str,
) -> None:
    """Render the persistent SQLite manager feedback & snooze form."""
    current_fb = feedback_map.get(sku_id, {})
    current_status = current_fb.get("status", STATUS_OPTIONS[0])
    current_snooze = current_fb.get("snooze_until")
    active_snooze = is_snooze_active(current_snooze, audit_date)

    with st.container(border=True):
        st.markdown(f'<div class="sec-title">Log Action — {html.escape(sku_id)} ({html.escape(store_id)})</div>', unsafe_allow_html=True)
        if active_snooze:
            st.markdown(
                f'<div class="notice-warn"><strong>{html.escape(current_status)}</strong> &middot; Snoozed until <strong>{html.escape(str(current_snooze))}</strong> (relative to audit date {html.escape(audit_date)}).</div>',
                unsafe_allow_html=True,
            )
        elif current_fb:
            st.markdown(
                f'<div class="notice-bar">Latest status: <strong>{html.escape(current_status)}</strong> (audit date {html.escape(str(current_fb.get("audit_date", "")))}, logged {html.escape(str(current_fb.get("created_at", "")))}).</div>',
                unsafe_allow_html=True,
            )

        with st.form(f"{key_prefix}_feedback_form", clear_on_submit=False):
            default_status_idx = (
                STATUS_OPTIONS.index(current_status)
                if current_status in STATUS_OPTIONS
                else 0
            )
            c1, c2 = st.columns(2)
            chosen_status = c1.selectbox(
                "Investigation status",
                options=list(STATUS_OPTIONS),
                index=default_status_idx,
                key=f"{key_prefix}_fb_status",
            )
            chosen_snooze = c2.selectbox(
                "Snooze action (relative to audit date)",
                options=list(SNOOZE_OPTIONS),
                index=0,
                key=f"{key_prefix}_fb_snooze",
            )
            chosen_notes = st.text_area(
                "Investigation notes (optional)",
                value=current_fb.get("notes", ""),
                key=f"{key_prefix}_fb_notes",
            )
            if st.form_submit_button("Save manager feedback", type="primary", width="stretch"):
                save_manager_feedback(
                    store_id=store_id,
                    sku_id=sku_id,
                    audit_date=audit_date,
                    status=chosen_status,
                    notes=chosen_notes,
                    snooze_action=chosen_snooze,
                    db_path=feedback_store.DEFAULT_FEEDBACK_DB_PATH,
                )
                st.success(f"Saved feedback for `{sku_id}` at `{store_id}`.")
                st.rerun()

        st.caption(
            "Local storage notice: Feedback is saved locally in SQLite (`data/processed/manager_feedback.db`) "
            "and does not automatically update inventory, trigger replenishment, or retrain the R5 model."
        )


if __name__ == "__main__":
    main()
