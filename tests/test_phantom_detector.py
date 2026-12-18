"""Functional tests for strict D-1 no-look-ahead behavior in src/detection/phantom_detector.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.detection.phantom_detector import OUTPUT_COLUMNS, detect_phantom_stockouts


def test_positive_inventory_and_zero_sales_on_d_minus_1_triggers_on_d() -> None:
    """Zero-sales streak and positive stock through D-1 trigger suspicion on alert date D."""
    sales_inv = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            ),
            "store_id": ["STR-1"] * 4,
            "sku_id": ["SKU-1"] * 4,
            "units_sold": [3.0, 0.0, 0.0, 5.0],
            "on_hand_eod": [10.0, 10.0, 10.0, 0.0],
        }
    )
    demand = pd.DataFrame(
        {
            "date": sales_inv["date"],
            "store_id": sales_inv["store_id"],
            "sku_id": sales_inv["sku_id"],
            "expected_demand": [2.0, 2.0, 2.0, 2.0],
            "demand_std": [1.0, 1.0, 1.0, 1.0],
        }
    )

    out = detect_phantom_stockouts(sales_inv, demand)

    assert list(out.columns) == OUTPUT_COLUMNS
    assert list(out["zero_sales_streak"]) == [0, 0, 1, 2]
    assert pd.isna(out.loc[0, "on_hand_eod"])
    assert out.loc[1, "on_hand_eod"] == pytest.approx(10.0)
    assert out.loc[0, "suspicion_score"] == 0.0
    assert out.loc[1, "suspicion_score"] == 0.0
    assert 0.0 < out.loc[2, "suspicion_score"] < out.loc[3, "suspicion_score"] < 1.0
    assert "2 consecutive day(s) through D-1" in out.loc[3, "detection_reason"]


def test_zero_inventory_on_d_minus_1_does_not_trigger_detection() -> None:
    """Zero on_hand_eod on D-1 is a true stock-out and yields suspicion_score == 0 on D."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"]),
            "store_id": ["STR-1"] * 3,
            "sku_id": ["SKU-1"] * 3,
            "units_sold": [0.0, 0.0, 0.0],
            "on_hand_eod": [0.0, 0.0, 10.0],
            "expected_demand": [3.0, 3.0, 3.0],
            "demand_std": [1.0, 1.0, 1.0],
        }
    )

    out = detect_phantom_stockouts(df)

    assert list(out["zero_sales_streak"]) == [0, 1, 2]
    assert (out["suspicion_score"] == 0.0).all()


def test_negative_inventory_on_d_minus_1_does_not_trigger_detection() -> None:
    """Negative on_hand_eod on D-1 must not trigger phantom stock-out detection on D."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"]),
            "store_id": ["STR-1"] * 3,
            "sku_id": ["SKU-1"] * 3,
            "units_sold": [0.0, 0.0, 0.0],
            "on_hand_eod": [-2.0, -5.0, 10.0],
            "expected_demand": [3.0, 3.0, 3.0],
            "demand_std": [1.0, 1.0, 1.0],
        }
    )

    out = detect_phantom_stockouts(df)

    assert (out["suspicion_score"] == 0.0).all()


def test_missing_sales_does_not_count_as_zero_sales() -> None:
    """Missing units_sold on D-1 resets the zero-sales streak and yields 0 suspicion on D."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            ),
            "store_id": ["STR-1"] * 4,
            "sku_id": ["SKU-1"] * 4,
            "units_sold": [0.0, np.nan, 0.0, 0.0],
            "on_hand_eod": [10.0, 10.0, 10.0, 10.0],
            "expected_demand": [2.0, 2.0, 2.0, 2.0],
            "demand_std": [1.0, 1.0, 1.0, 1.0],
        }
    )

    out = detect_phantom_stockouts(df)

    assert list(out["zero_sales_streak"]) == [0, 1, 0, 1]
    assert out.loc[2, "suspicion_score"] == 0.0
    assert out.loc[3, "suspicion_score"] > 0.0


def test_missing_inventory_on_d_minus_1_does_not_trigger_detection() -> None:
    """Missing on_hand_eod on D-1 must not be treated as positive inventory on D."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"]),
            "store_id": ["STR-1"] * 3,
            "sku_id": ["SKU-1"] * 3,
            "units_sold": [0.0, 0.0, 0.0],
            "on_hand_eod": [np.nan, np.nan, 10.0],
            "expected_demand": [4.0, 4.0, 4.0],
            "demand_std": [1.0, 1.0, 1.0],
        }
    )

    out = detect_phantom_stockouts(df)

    assert list(out["zero_sales_streak"]) == [0, 1, 2]
    assert (out["suspicion_score"] == 0.0).all()


def test_separate_streaks_across_stores_and_skus() -> None:
    """D-1 zero-sales streaks are tracked independently per (store_id, sku_id)."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2026-06-01",
                    "2026-06-02",
                    "2026-06-03",
                    "2026-06-01",
                    "2026-06-02",
                    "2026-06-03",
                    "2026-06-01",
                    "2026-06-02",
                    "2026-06-03",
                ]
            ),
            "store_id": [
                "STR-1",
                "STR-1",
                "STR-1",
                "STR-1",
                "STR-1",
                "STR-1",
                "STR-2",
                "STR-2",
                "STR-2",
            ],
            "sku_id": [
                "SKU-A",
                "SKU-A",
                "SKU-A",
                "SKU-B",
                "SKU-B",
                "SKU-B",
                "SKU-A",
                "SKU-A",
                "SKU-A",
            ],
            "units_sold": [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            "on_hand_eod": [10.0] * 9,
            "expected_demand": [2.0] * 9,
            "demand_std": [1.0] * 9,
        }
    )

    out = detect_phantom_stockouts(df)

    assert list(out["zero_sales_streak"]) == [0, 1, 2, 0, 0, 1, 0, 1, 0]


def test_adaptive_detection_fast_vs_slow_and_dispersion() -> None:
    """Fast-moving SKUs score higher sooner than slow movers; high std tempers score."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2026-06-01",
                    "2026-06-02",
                    "2026-06-03",
                    "2026-06-01",
                    "2026-06-02",
                    "2026-06-03",
                    "2026-06-01",
                    "2026-06-02",
                    "2026-06-03",
                ]
            ),
            "store_id": ["STR-1"] * 9,
            "sku_id": [
                "FAST",
                "FAST",
                "FAST",
                "SLOW",
                "SLOW",
                "SLOW",
                "FAST_ERRATIC",
                "FAST_ERRATIC",
                "FAST_ERRATIC",
            ],
            "units_sold": [0.0] * 9,
            "on_hand_eod": [15.0] * 9,
            "expected_demand": [5.0, 5.0, 5.0, 0.2, 0.2, 0.2, 5.0, 5.0, 5.0],
            "demand_std": [1.5, 1.5, 1.5, 0.3, 0.3, 0.3, 8.0, 8.0, 8.0],
        }
    )

    out = detect_phantom_stockouts(df)

    fast_day2 = out.loc[1, "suspicion_score"]  # 1-day streak through D-1
    slow_day3 = out.loc[5, "suspicion_score"]  # 2-day streak through D-1
    fast_erratic_day2 = out.loc[7, "suspicion_score"]  # 1-day streak through D-1

    assert fast_day2 > slow_day3
    assert fast_day2 > fast_erratic_day2


def test_no_look_ahead_changing_d_sales_or_inventory_does_not_affect_d_alert() -> None:
    """Changing units_sold or on_hand_eod on date D does not change the alert for D."""
    base = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"]),
            "store_id": ["STR-1"] * 3,
            "sku_id": ["SKU-1"] * 3,
            "units_sold": [0.0, 0.0, 0.0],
            "on_hand_eod": [10.0, 10.0, 10.0],
            "expected_demand": [3.0, 3.0, 3.0],
            "demand_std": [1.0, 1.0, 1.0],
        }
    )

    sales_changed = base.copy()
    sales_changed.loc[2, "units_sold"] = 999.0

    inv_changed = base.copy()
    inv_changed.loc[2, "on_hand_eod"] = 0.0

    base_out = detect_phantom_stockouts(base)
    sales_out = detect_phantom_stockouts(sales_changed)
    inv_out = detect_phantom_stockouts(inv_changed)

    for mod_out in (sales_out, inv_out):
        assert mod_out.loc[2, "zero_sales_streak"] == base_out.loc[2, "zero_sales_streak"]
        assert mod_out.loc[2, "on_hand_eod"] == pytest.approx(
            base_out.loc[2, "on_hand_eod"]
        )
        assert mod_out.loc[2, "suspicion_score"] == pytest.approx(
            base_out.loc[2, "suspicion_score"]
        )
        assert mod_out.loc[2, "detection_reason"] == base_out.loc[2, "detection_reason"]


def test_missing_d_minus_1_row_resets_prior_state_never_uses_d_minus_2() -> None:
    """When D-1 is missing, D must have zero_sales_streak == 0 and NaN on_hand_eod."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-04"]),
            "store_id": ["STR-1"] * 3,
            "sku_id": ["SKU-1"] * 3,
            "units_sold": [0.0, 0.0, 0.0],
            "on_hand_eod": [10.0, 10.0, 10.0],
            "expected_demand": [3.0, 3.0, 3.0],
            "demand_std": [1.0, 1.0, 1.0],
        }
    )

    out = detect_phantom_stockouts(df)

    # 2026-06-04 (index 2) is missing 2026-06-03, so it must not inherit 2026-06-02.
    assert out.loc[1, "zero_sales_streak"] == 1
    assert out.loc[2, "zero_sales_streak"] == 0
    assert pd.isna(out.loc[2, "on_hand_eod"])
    assert out.loc[2, "suspicion_score"] == 0.0


def test_missing_demand_estimates_handled_safely() -> None:
    """Missing expected_demand yields suspicion_score == 0; missing demand_std still scores."""
    sales_inv = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-01", "2026-06-02", "2026-06-01", "2026-06-02"]
            ),
            "store_id": ["STR-1"] * 4,
            "sku_id": ["SKU-NO-EST", "SKU-NO-EST", "SKU-NO-STD", "SKU-NO-STD"],
            "units_sold": [0.0, 0.0, 0.0, 0.0],
            "on_hand_eod": [12.0, 12.0, 12.0, 12.0],
        }
    )
    demand = pd.DataFrame(
        {
            "date": sales_inv["date"],
            "store_id": sales_inv["store_id"],
            "sku_id": sales_inv["sku_id"],
            "expected_demand": [np.nan, np.nan, 4.0, 4.0],
            "demand_std": [np.nan, np.nan, np.nan, np.nan],
        }
    )

    out = detect_phantom_stockouts(sales_inv, demand)

    assert out.loc[1, "suspicion_score"] == 0.0
    assert out.loc[3, "suspicion_score"] > 0.0


def test_input_dataframes_not_modified() -> None:
    """detect_phantom_stockouts preserves original input DataFrames and row order."""
    sales_inv = pd.DataFrame(
        {
            "date": ["2026-06-02", "2026-06-01", "2026-06-01", "2026-06-02"],
            "store_id": ["STR-2", "STR-1", "STR-2", "STR-1"],
            "sku_id": ["SKU-B", "SKU-A", "SKU-B", "SKU-A"],
            "units_sold": [0.0, 0.0, 0.0, 0.0],
            "on_hand_eod": [8.0, 5.0, 8.0, 5.0],
        }
    )
    demand = pd.DataFrame(
        {
            "date": ["2026-06-01", "2026-06-02", "2026-06-01", "2026-06-02"],
            "store_id": ["STR-1", "STR-2", "STR-2", "STR-1"],
            "sku_id": ["SKU-A", "SKU-B", "SKU-B", "SKU-A"],
            "expected_demand": [2.0, 3.0, 3.0, 2.0],
            "demand_std": [1.0, 1.0, 1.0, 1.0],
        }
    )
    sales_snapshot = sales_inv.copy(deep=True)
    demand_snapshot = demand.copy(deep=True)

    out = detect_phantom_stockouts(sales_inv, demand)

    pd.testing.assert_frame_equal(sales_inv, sales_snapshot)
    pd.testing.assert_frame_equal(demand, demand_snapshot)
    assert list(out["store_id"]) == ["STR-2", "STR-1", "STR-2", "STR-1"]
    assert out.loc[0, "zero_sales_streak"] == 1
    assert out.loc[3, "zero_sales_streak"] == 1


def test_validation_rejects_missing_columns() -> None:
    """Missing required columns raise descriptive ValueError."""
    bad_df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01"]),
            "store_id": ["STR-1"],
            "sku_id": ["SKU-1"],
            "units_sold": [0.0],
        }
    )
    with pytest.raises(ValueError, match="on_hand_eod"):
        detect_phantom_stockouts(bad_df)


def test_min_streak_and_3d_cross_store_downweighting() -> None:
    """Enforces min_streak=5 and downweights SKUs with >=90% 3-day cross-store zero sales."""
    dates = pd.date_range("2026-06-01", "2026-06-07", freq="D")
    rows: list[dict[str, object]] = []
    # 10 stores: SKU-DELISTED has 0 sales in all 10 stores for 6 days (06-01..06-06);
    # SKU-PHANTOM has 0 sales in STR-01 only, and positive sales in STR-02..STR-10.
    for i in range(1, 11):
        sid = f"STR-{i:02d}"
        for dt in dates:
            rows.append(
                {
                    "date": dt,
                    "store_id": sid,
                    "sku_id": "SKU-DELISTED",
                    "units_sold": 0.0,
                    "on_hand_eod": 10.0,
                    "expected_demand": 3.0,
                    "demand_std": 1.0,
                }
            )
            rows.append(
                {
                    "date": dt,
                    "store_id": sid,
                    "sku_id": "SKU-PHANTOM",
                    "units_sold": 0.0 if sid == "STR-01" else 2.0,
                    "on_hand_eod": 10.0,
                    "expected_demand": 3.0,
                    "demand_std": 1.0,
                }
            )
    df = pd.DataFrame(rows)

    out = detect_phantom_stockouts(
        df,
        min_streak=5,
        cross_store_window_days=3,
        cross_store_zero_threshold=0.90,
    )

    str1_d05 = out[(out["store_id"] == "STR-01") & (out["date"] == "2026-06-05")]
    str1_d06 = out[(out["store_id"] == "STR-01") & (out["date"] == "2026-06-06")]

    # Day 06-05 has prior_streak=4 (<5) -> raw_stat == 0.0.
    assert (str1_d05["raw_stat"] == 0.0).all()
    # Day 06-06 has prior_streak=5: SKU-PHANTOM keeps full raw_stat; SKU-DELISTED (100% zero) -> 0.0.
    phantom_score = str1_d06.loc[str1_d06["sku_id"] == "SKU-PHANTOM", "raw_stat"].iloc[0]
    delisted_score = str1_d06.loc[str1_d06["sku_id"] == "SKU-DELISTED", "raw_stat"].iloc[0]
    assert phantom_score > 0.0
    assert delisted_score == 0.0
