"""Phase 3 tests for financial impact calculations and SQLite manager feedback."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.feedback_store import (
    compute_financial_impact,
    compute_snooze_until,
    get_feedback_history,
    get_latest_feedback_map,
    is_snooze_active,
    save_manager_feedback,
)


def test_financial_impact_str_5j19_2026_09_02_exact_snapshot() -> None:
    """Verify exact Decimal ROUND_HALF_UP financial figures for STR-5J19 on 2026-09-02."""
    alerts_path = Path("agent_knowledge/agent_alerts.csv")
    df = pd.read_csv(alerts_path, dtype={"date": str, "store_id": str, "sku_id": str})
    sub = df[(df["store_id"] == "STR-5J19") & (df["date"] == "2026-09-02")]

    assert len(sub) == 20
    fin = compute_financial_impact(sub, recovery_rate_pct=50)

    assert fin["daily_exposure"] == Decimal("7507.38")
    assert fin["annualized_exposure"] == Decimal("2740193.70")
    assert fin["scenario_25"] == Decimal("685048.43")
    assert fin["scenario_50"] == Decimal("1370096.85")
    assert fin["scenario_75"] == Decimal("2055145.28")
    assert fin["selected_recovery"] == Decimal("1370096.85")


def test_feedback_persistence_store_sku_isolation_and_snooze_lifecycle(
    tmp_path: Path,
) -> None:
    """Verify SQLite persistence, store/SKU isolation, snooze expiry, and removal."""
    db_path = tmp_path / "test_feedback.db"

    # 1. Save feedback with 3-day snooze relative to audit_date 2026-09-01
    saved = save_manager_feedback(
        store_id="STR-5J19",
        sku_id="SKU-Z6XJO3",
        audit_date="2026-09-01",
        status="Physical shelf stock-out confirmed",
        notes="Verified empty shelf and backroom.",
        snooze_action="Snooze 3 days",
        db_path=db_path,
    )
    assert saved["snooze_until"] == "2026-09-04"
    assert saved["audit_date"] == "2026-09-01"
    assert "UTC" in saved["created_at"]

    # Active on 2026-09-01, 09-02, 09-03; expired on 2026-09-04
    assert is_snooze_active(saved["snooze_until"], "2026-09-01") is True
    assert is_snooze_active(saved["snooze_until"], "2026-09-03") is True
    assert is_snooze_active(saved["snooze_until"], "2026-09-04") is False

    # 2. Store/SKU isolation
    fb_str1 = get_latest_feedback_map("STR-5J19", db_path=db_path)
    fb_other = get_latest_feedback_map("STR-06EU", db_path=db_path)
    assert "SKU-Z6XJO3" in fb_str1
    assert "SKU-NS4ZEI" not in fb_str1
    assert fb_other == {}

    # 3. Remove snooze while updating status
    removed = save_manager_feedback(
        store_id="STR-5J19",
        sku_id="SKU-Z6XJO3",
        audit_date="2026-09-02",
        status="Inventory discrepancy confirmed",
        notes="Cycle count adjusted.",
        snooze_action="Remove snooze",
        db_path=db_path,
    )
    assert removed["snooze_until"] is None
    assert is_snooze_active(removed["snooze_until"], "2026-09-02") is False

    # 4. History preserves both records newest-first
    hist = get_feedback_history(store_id="STR-5J19", db_path=db_path)
    assert len(hist) == 2
    assert hist.iloc[0]["status"] == "Inventory discrepancy confirmed"
    assert hist.iloc[1]["status"] == "Physical shelf stock-out confirmed"


def test_compute_snooze_until_durations() -> None:
    """Verify 1-day, 3-day, and 7-day snooze expiry calculations."""
    assert compute_snooze_until("2026-09-02", "Snooze 1 day") == "2026-09-03"
    assert compute_snooze_until("2026-09-02", "Snooze 3 days") == "2026-09-05"
    assert compute_snooze_until("2026-09-02", "Snooze 7 days") == "2026-09-09"
    assert compute_snooze_until("2026-09-02", "Remove snooze", "2026-09-09") is None
    assert compute_snooze_until("2026-09-02", "No snooze", "2026-09-09") == "2026-09-09"


def test_dashboard_phase3_smoke_preserves_r5_ranks_and_uses_temp_db(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Smoke test redesigned 8-page dashboard with isolated temp DB and STR-5J19."""
    import dashboard.feedback_store as feedback_store

    temp_db = tmp_path / "smoke_feedback.db"
    monkeypatch.setattr(feedback_store, "DEFAULT_FEEDBACK_DB_PATH", temp_db)

    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Default landing page is Executive Overview, focused on STR-5J19 / 2026-09-02
    assert at.sidebar.radio("nav_page").value == "Executive Overview"
    assert at.sidebar.selectbox("selected_store").value == "STR-5J19"
    assert at.sidebar.selectbox("selected_date").value == "2026-09-02"

    # Navigate to Business Impact page and verify exact STR-5J19 figures
    at.sidebar.radio("nav_page").set_value("Business Impact").run()
    assert not at.exception
    md_text = "\n".join(m.value for m in at.markdown)
    assert "INR 7,507.38" in md_text
    assert "INR 2,740,193.70" in md_text
    assert "INR 685,048.43" in md_text
    assert "INR 1,370,096.85" in md_text
    assert "INR 2,055,145.28" in md_text

    # Verify recovery slider works at 75%
    at.slider("recovery_rate_slider").set_value(75).run()
    assert not at.exception
    md_text_75 = "\n".join(m.value for m in at.markdown)
    assert "Potential Annual Recovery (75%)" in md_text_75
    assert "INR 2,055,145.28" in md_text_75

    # Navigate to Product List and verify original R5 ranks stay intact when snoozed
    save_manager_feedback(
        store_id="STR-5J19",
        sku_id="SKU-Z6XJO3",
        audit_date="2026-09-02",
        status="Stock physically available",
        snooze_action="Snooze 3 days",
        db_path=temp_db,
    )
    at.sidebar.radio("nav_page").set_value("Product List").run()
    assert not at.exception
    at.sidebar.toggle("hide_snoozed").set_value(True).run()
    assert not at.exception
    op_tables = [d.value for d in at.dataframe if "rank" in d.value.columns]
    assert len(op_tables) == 1
    op_table = op_tables[0]
    assert len(op_table) == 19
    assert int(op_table["rank"].iloc[0]) == 2
    assert "category" in op_table.columns


def test_all_8_dashboard_pages_and_filters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Smoke-test all 8 sidebar navigation pages, filters, and SQLite actions."""
    import dashboard.feedback_store as feedback_store

    monkeypatch.setattr(
        feedback_store, "DEFAULT_FEEDBACK_DB_PATH", tmp_path / "all_pages.db"
    )
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception

    # 1. Executive Overview (default landing)
    exec_md = "\n".join(m.value for m in at.markdown)
    assert "25 Stores" in exec_md
    assert "500" in exec_md

    # 2. Store Monitoring
    at.sidebar.radio("nav_page").set_value("Store Monitoring").run()
    assert not at.exception
    sm_md = "\n".join(m.value for m in at.markdown)
    assert "INR 7,507.38" in sm_md

    # 3. Product List + category filter
    at.sidebar.radio("nav_page").set_value("Product List").run()
    assert not at.exception
    at.selectbox("overview_category_filter").set_value("Beverages").run()
    assert not at.exception
    cat_tables = [d.value for d in at.dataframe if "rank" in d.value.columns]
    assert len(cat_tables) == 1
    assert (cat_tables[0]["category"] == "Beverages").all()
    assert int(cat_tables[0]["rank"].iloc[0]) == 1

    # 4. Alert Investigation
    at.sidebar.radio("nav_page").set_value("Alert Investigation").run()
    assert not at.exception
    assert at.selectbox("selected_sku").value == "SKU-Z6XJO3"
    inv_metrics = {m.label: m.value for m in at.metric}
    assert inv_metrics["Zero-sales streak (D-1)"] == "22 days"

    # 5. Inventory Analytics (verify no investigation forms retained)
    at.sidebar.radio("nav_page").set_value("Inventory Analytics").run()
    assert not at.exception
    inv_ana_md = "\n".join(m.value for m in at.markdown)
    assert "Log Action" not in inv_ana_md
    assert "Workflow Status" not in inv_ana_md

    # 6. Model Performance
    at.sidebar.radio("nav_page").set_value("Model Performance").run()
    assert not at.exception
    mp_md = "\n".join(m.value for m in at.markdown)
    assert "0.4487" in mp_md
    assert "0.4585" in mp_md
    assert "0.2385" in mp_md

    # 7. Business Impact
    at.sidebar.radio("nav_page").set_value("Business Impact").run()
    assert not at.exception

    # 8. Manager Actions
    at.sidebar.radio("nav_page").set_value("Manager Actions").run()
    assert not at.exception
    assert at.selectbox("action_selected_sku").value == "SKU-Z6XJO3"


def test_workflow_status_and_product_list_investigate_button(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify persistent workflow statuses and Product List -> Alert Investigation button."""
    import dashboard.feedback_store as feedback_store

    db_file = tmp_path / "workflow_test.db"
    monkeypatch.setattr(feedback_store, "DEFAULT_FEEDBACK_DB_PATH", db_file)

    feedback_store.save_workflow_status(
        store_id="STR-5J19",
        sku_id="SKU-Z6XJO3",
        audit_date="2026-09-02",
        workflow_status="Resolved",
        assignee="Associate A",
        notes="Restocked from backroom",
        db_path=db_file,
    )
    wf = feedback_store.get_latest_workflow_map("STR-5J19", audit_date="2026-09-02", db_path=db_file)
    assert wf["SKU-Z6XJO3"]["workflow_status"] == "Resolved"

    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at.exception
    exec_md = "\n".join(m.value for m in at.markdown)
    assert "High-Priority Alerts" in exec_md
    assert "Completion Rate" in exec_md

    at.sidebar.radio("nav_page").set_value("Product List").run()
    assert not at.exception
    at.button("pl_investigate_btn").click().run()
    assert not at.exception
    assert at.sidebar.radio("nav_page").value == "Alert Investigation"
    inv_metrics = {m.label: m.value for m in at.metric}
    assert "R5 Rank / Suspicion Score" in inv_metrics


def test_feedback_map_scoped_to_audit_date_preserves_snooze(tmp_path: Path) -> None:
    """Physical outcomes must match (store, sku, audit_date) while active snoozes carry over."""
    from dashboard.feedback_store import get_latest_feedback_map, is_snooze_active, save_manager_feedback

    db_file = tmp_path / "audit_scope.db"
    save_manager_feedback(
        store_id="STR-5J19",
        sku_id="SKU-Z6XJO3",
        audit_date="2026-09-01",
        status="Stock physically available",
        notes="Checked yesterday",
        snooze_action="Snooze 3 days",
        db_path=db_file,
    )

    fb_sep1 = get_latest_feedback_map("STR-5J19", audit_date="2026-09-01", db_path=db_file)
    assert fb_sep1["SKU-Z6XJO3"]["status"] == "Stock physically available"

    fb_sep2 = get_latest_feedback_map("STR-5J19", audit_date="2026-09-02", db_path=db_file)
    assert fb_sep2["SKU-Z6XJO3"]["status"] == "Pending investigation"
    assert is_snooze_active(fb_sep2["SKU-Z6XJO3"]["snooze_until"], "2026-09-02") is True


def test_gemini_copilot_sidebar_configured_and_missing_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sidebar AI Retail Copilot link validation and graceful missing-URL fallback."""
    import dashboard.app as dash_app
    import dashboard.feedback_store as feedback_store

    monkeypatch.setattr(feedback_store, "DEFAULT_FEEDBACK_DB_PATH", tmp_path / "copilot_test.db")
    empty_env = tmp_path / ".env"

    # 1. Missing URL -> no crash, helpful config message shown
    monkeypatch.delenv("GEMINI_AGENT_URL", raising=False)
    assert dash_app._get_valid_gemini_agent_url(env_path=empty_env) is None

    # 2. Invalid / non-HTTPS URL rejected
    monkeypatch.setenv("GEMINI_AGENT_URL", "http://example.com/agent")
    assert dash_app._get_valid_gemini_agent_url(env_path=empty_env) is None

    # 3. Valid HTTPS Gemini Enterprise URL accepted and rendered in sidebar
    valid_url = "https://vertexaisearch.cloud.google.com/u/0/home/cid/test/r/agent/123/session/-"
    monkeypatch.setenv("GEMINI_AGENT_URL", valid_url)
    assert dash_app._get_valid_gemini_agent_url(env_path=empty_env) == valid_url

    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    at_ok = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at_ok.exception
    sidebar_md = "\n".join(m.value for m in at_ok.sidebar.markdown)
    assert "AI Retail Copilot" in sidebar_md

    # 4. Missing URL in AppTest -> renders cleanly without exception
    monkeypatch.delenv("GEMINI_AGENT_URL", raising=False)
    monkeypatch.setattr(dash_app, "_get_valid_gemini_agent_url", lambda env_path=None: None)
    at_missing = AppTest.from_file(app_path, default_timeout=20).run()
    assert not at_missing.exception
