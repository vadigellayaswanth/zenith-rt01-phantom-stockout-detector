"""Unit and integration tests for Smart Discount & Offer Recommendation Engine."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

import dashboard.feedback_store as feedback_store
from dashboard.feedback_store import (
    get_latest_promotion_decisions,
    get_promotion_decision_history,
    save_manager_feedback,
    save_promotion_decision,
)
from src.recommendations.discount_engine import (
    EXCLUDED_R5_ALERT,
    EXCLUDED_STOCKOUT,
    VERIFICATION_REQUIRED,
    VERIFIED_AVAILABLE,
    evaluate_custom_discount,
    generate_discount_recommendations,
)


def _build_sales_history(
    store_id: str = "STR-TEST",
    sku_id: str = "SKU-TEST",
    audit_date: str = "2026-09-02",
    hist_units: float | None = 2.0,
    rec_units: float | None = 0.5,
    on_hand_d1: int = 30,
    future_units: int = 99,
) -> pd.DataFrame:
    d_ts = pd.Timestamp(audit_date).normalize()
    rows = []
    for offset in range(56, 0, -1):
        dt = d_ts - pd.Timedelta(days=offset)
        units = hist_units if offset >= 29 else rec_units
        rows.append(
            {
                "date": dt,
                "store_id": store_id,
                "sku_id": sku_id,
                "units_sold": units,
                "on_hand_eod": on_hand_d1 if offset == 1 else 25,
                "on_promo": 0,
            }
        )
    # Future rows on D and D+1 that must be ignored by D-1 safeguard
    for f_off in (0, 1):
        rows.append(
            {
                "date": d_ts + pd.Timedelta(days=f_off),
                "store_id": store_id,
                "sku_id": sku_id,
                "units_sold": future_units,
                "on_hand_eod": 0,
                "on_promo": 0,
            }
        )
    return pd.DataFrame(rows)


def _sku_master_row(
    sku_id: str = "SKU-TEST",
    price: float = 100.0,
    cost: float = 60.0,
    shelf_life_class: str = "long",
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "sku_id": sku_id,
                "sku_name": "Test Product",
                "category": "Packaged Foods",
                "sub_category": "Snacks",
                "brand": "TestBrand",
                "pack_size": "100 g",
                "unit_price_inr": price,
                "unit_cost_inr": cost,
                "unit_margin_inr": price - cost,
                "shelf_life_class": shelf_life_class,
                "case_pack": 6,
            }
        ]
    )


def test_sales_decline_and_d1_temporal_safeguard() -> None:
    sales = _build_sales_history(hist_units=2.0, rec_units=0.5, on_hand_d1=30, future_units=500)
    sku = _sku_master_row(price=100.0, cost=60.0)
    res = generate_discount_recommendations(sales, sku, "2026-09-02", "STR-TEST")
    assert len(res) == 1
    row = res.iloc[0]
    assert row["hist_avg_sales"] == 2.0
    assert row["recent_avg_sales"] == 0.5
    assert row["sales_decline_pct"] == 75.0
    assert row["recorded_inventory_d1"] == 30
    assert row["estimated_days_of_inventory"] == 60.0


def test_missing_historical_observations_not_zero_filled() -> None:
    sales = _build_sales_history(hist_units=2.0, rec_units=0.5, on_hand_d1=30)
    # Remove 20 of the 28 historical window observations -> only 8 remain (< min_window_obs=14)
    mask = (sales["date"] >= "2026-07-08") & (sales["date"] <= "2026-07-27")
    sales.loc[mask, "units_sold"] = float("nan")
    sku = _sku_master_row()
    res = generate_discount_recommendations(sales, sku, "2026-09-02", "STR-TEST")
    assert res.empty


def test_eligibility_thresholds_and_margin_safe_rounding() -> None:
    # 75% decline -> target 15%; price=100, cost=60 (40% margin -> safe cap = floor(0.75*40)=30%)
    sales = _build_sales_history(hist_units=2.0, rec_units=0.5, on_hand_d1=30)
    sku = _sku_master_row(price=100.0, cost=60.0)
    res = generate_discount_recommendations(sales, sku, "2026-09-02", "STR-TEST")
    row = res.iloc[0]
    assert row["target_discount_pct"] == 15
    assert row["margin_protected_cap_pct"] == 30
    assert row["recommended_discount_pct"] == 15
    assert row["discounted_price_inr"] == 85.0
    assert row["remaining_unit_margin_inr"] == 25.0
    assert not row["discount_withheld"]

    # Thin margin: price=95, cost=82.42 (margin=12.58 -> 13.24% -> cap=floor(9.93)=9%)
    sku_thin = _sku_master_row(price=95.0, cost=82.42)
    res_thin = generate_discount_recommendations(sales, sku_thin, "2026-09-02", "STR-TEST")
    thin_row = res_thin.iloc[0]
    assert thin_row["margin_protected_cap_pct"] == 9
    assert thin_row["recommended_discount_pct"] == 9
    assert thin_row["discounted_price_inr"] == 86.45
    assert thin_row["remaining_unit_margin_inr"] == 4.03


def test_invalid_cost_and_price_withholds_discount() -> None:
    sales = _build_sales_history(hist_units=2.0, rec_units=0.5, on_hand_d1=30)
    sku_bad = _sku_master_row(price=50.0, cost=60.0)
    res = generate_discount_recommendations(sales, sku_bad, "2026-09-02", "STR-TEST")
    assert len(res) == 1
    assert bool(res.iloc[0]["discount_withheld"]) is True
    assert res.iloc[0]["recommended_discount_pct"] == 0
    assert bool(res.iloc[0]["actionable"]) is False


def test_unsafe_multibuy_rejected_and_safe_multibuy_allowed() -> None:
    # Unsafe for 33.333% and 50%: 30% margin -> safe cap 22%
    unsafe = evaluate_custom_discount(100.0, 70.0, Decimal("33.333"))
    assert unsafe["margin_safe"] is False

    # Safe for BOGO (50%): 70% margin -> retains 20.00 >= 17.50 (25% of 70)
    sales = _build_sales_history(hist_units=5.0, rec_units=0.5, on_hand_d1=35)
    sku_high_margin = _sku_master_row(price=100.0, cost=30.0)
    res = generate_discount_recommendations(sales, sku_high_margin, "2026-09-02", "STR-TEST")
    assert res.iloc[0]["recommended_offer_type"] == "Buy 1 Get 1 Free"


def test_verification_status_stale_feedback_stockout_and_r5_exclusion() -> None:
    sales = _build_sales_history(hist_units=2.0, rec_units=0.5, on_hand_d1=30)
    sku = _sku_master_row()

    # 1. Unverified
    res_unv = generate_discount_recommendations(sales, sku, "2026-09-02", "STR-TEST")
    assert res_unv.iloc[0]["verification_status"] == VERIFICATION_REQUIRED
    assert bool(res_unv.iloc[0]["actionable"]) is False

    # 2. Stale feedback from 2026-09-01 must NOT activate actionable promotion on 2026-09-02
    stale_fb = {"SKU-TEST": {"status": "Stock physically available", "audit_date": "2026-09-01"}}
    res_stale = generate_discount_recommendations(sales, sku, "2026-09-02", "STR-TEST", feedback_map=stale_fb)
    assert res_stale.iloc[0]["verification_status"] == VERIFICATION_REQUIRED
    assert bool(res_stale.iloc[0]["actionable"]) is False

    # 3. Current audit verified available -> actionable
    cur_fb = {"SKU-TEST": {"status": "Stock physically available", "audit_date": "2026-09-02"}}
    res_ok = generate_discount_recommendations(sales, sku, "2026-09-02", "STR-TEST", feedback_map=cur_fb)
    assert res_ok.iloc[0]["verification_status"] == VERIFIED_AVAILABLE
    assert bool(res_ok.iloc[0]["actionable"]) is True

    # 4. Confirmed stock-out -> excluded
    so_fb = {"SKU-TEST": {"status": "Physical shelf stock-out confirmed", "audit_date": "2026-09-02"}}
    res_so = generate_discount_recommendations(sales, sku, "2026-09-02", "STR-TEST", feedback_map=so_fb)
    assert res_so.iloc[0]["verification_status"] == EXCLUDED_STOCKOUT
    assert bool(res_so.iloc[0]["actionable"]) is False

    # 5. Active R5 phantom alert without physical availability confirmation -> excluded
    res_r5 = generate_discount_recommendations(
        sales, sku, "2026-09-02", "STR-TEST", r5_alert_skus={"SKU-TEST"}
    )
    assert res_r5.iloc[0]["verification_status"] == EXCLUDED_R5_ALERT
    assert bool(res_r5.iloc[0]["actionable"]) is False


def test_promotion_decision_persistence_isolated_from_feedback(tmp_path: Path) -> None:
    db_file = tmp_path / "test_promo.db"
    save_manager_feedback("STR-5J19", "SKU-NQ41ZN", "2026-09-02", "Stock physically available", db_path=db_file)
    save_promotion_decision(
        store_id="STR-5J19",
        sku_id="SKU-NQ41ZN",
        audit_date="2026-09-02",
        decision="Approved",
        offer_type="Percentage Price Discount",
        discount_pct=20,
        notes="Endcap display",
        db_path=db_file,
    )
    latest = get_latest_promotion_decisions("STR-5J19", audit_date="2026-09-02", db_path=db_file)
    assert latest["SKU-NQ41ZN"]["decision"] == "Approved"
    assert latest["SKU-NQ41ZN"]["discount_pct"] == 20
    hist = get_promotion_decision_history("STR-5J19", db_path=db_file)
    assert len(hist) == 1


def test_smart_offers_dashboard_page_renders(tmp_path: Path, monkeypatch) -> None:
    temp_db = tmp_path / "dash_smart_offers.db"
    monkeypatch.setattr(feedback_store, "DEFAULT_FEEDBACK_DB_PATH", temp_db)

    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    at.sidebar.radio("nav_page").set_value("Smart Offers & Promotions")
    at.run()
    assert not at.exception
    assert len(at.dataframe) >= 1


def test_promotion_calendar_d1_safeguard_and_descriptive_context() -> None:
    sales = _build_sales_history(hist_units=2.0, rec_units=0.5, on_hand_d1=30)
    sku = _sku_master_row()
    cal = pd.DataFrame(
        [
            {
                "promo_id": "PRM-PAST",
                "promo_name": "Past Promo",
                "promo_type": "price_off",
                "scope_level": "sku",
                "scope_value": "SKU-TEST",
                "store_scope": "all",
                "store_scope_value": "",
                "start_date": "2026-08-10",
                "end_date": "2026-08-15",
                "discount_pct": 10,
            },
            {
                "promo_id": "PRM-FUTURE",
                "promo_name": "Future Promo",
                "promo_type": "bogo",
                "scope_level": "sku",
                "scope_value": "SKU-TEST",
                "store_scope": "all",
                "store_scope_value": "",
                "start_date": "2026-09-02",
                "end_date": "2026-09-10",
                "discount_pct": 50,
            },
        ]
    )
    res = generate_discount_recommendations(
        sales, sku, "2026-09-02", "STR-TEST", promo_calendar_df=cal
    )
    note = res.iloc[0]["promo_evidence_note"]
    assert "1 past promo(s)" in note
    assert "price_off" in note
    assert "bogo" not in note


def test_feasibility_report_39_candidates_and_real_products() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "raw" / "R1_Phantom_StockOut_Detector" / "R1_Phantom_StockOut_Detector" / "data"
    parquet_path = data_dir / "daily_sales_inventory.parquet"
    sku_path = data_dir / "sku_master.csv"
    alerts_path = root / "agent_knowledge" / "agent_alerts.csv"
    if not (parquet_path.is_file() and sku_path.is_file() and alerts_path.is_file()):
        return

    from src.recommendations.discount_engine import load_store_sales_slice

    sales = load_store_sales_slice(parquet_path, "STR-5J19", "2026-09-02", lookback_days=180)
    sku_df = pd.read_csv(sku_path).drop_duplicates("sku_id")
    alerts_df = pd.read_csv(alerts_path, dtype=str)
    r5_skus = set(alerts_df[(alerts_df["store_id"] == "STR-5J19") & (alerts_df["date"] == "2026-09-02")]["sku_id"])

    res = generate_discount_recommendations(
        sales, sku_df, "2026-09-02", "STR-5J19", r5_alert_skus=r5_skus
    )
    assert len(res) == 39
    top5_skus = set(res["sku_id"].head(5).tolist())
    assert top5_skus == {"SKU-NQ41ZN", "SKU-OVKTCZ", "SKU-LZUWT0", "SKU-D5G1HE", "SKU-IDYLBQ"}
