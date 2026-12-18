"""Functional tests for src/ranking/ranker.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ranking.ranker import OUTPUT_COLUMNS, rank_phantom_stockouts


def _make_candidates(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Build a valid detection_candidates DataFrame with sensible defaults."""
    defaults = {
        "date": pd.Timestamp("2026-06-10"),
        "store_id": "STR-1",
        "sku_id": "SKU-1",
        "zero_sales_streak": 3,
        "expected_demand": 2.0,
        "demand_std": 1.0,
        "on_hand_eod": 10.0,
        "suspicion_score": 0.8,
        "detection_reason": "Zero sales through D-1.",
    }
    records = [{**defaults, **row} for row in rows]
    return pd.DataFrame(records)


def test_business_risk_score_and_revenue_calculation() -> None:
    """Computes estimated_daily_revenue and business_risk_score accurately."""
    candidates = _make_candidates(
        [
            {
                "sku_id": "SKU-A",
                "expected_demand": 4.0,
                "suspicion_score": 0.75,
                "zero_sales_streak": 2,
                "on_hand_eod": 12.0,
            }
        ]
    )
    sku_master = pd.DataFrame(
        {
            "sku_id": ["SKU-A"],
            "unit_price_inr": [200.0],
            "unit_margin_inr": [50.0],
        }
    )

    out = rank_phantom_stockouts(candidates, sku_master)

    assert list(out.columns) == OUTPUT_COLUMNS
    assert len(out) == 1
    assert out.loc[0, "estimated_daily_revenue"] == pytest.approx(800.0)
    assert out.loc[0, "business_risk_score"] == pytest.approx(600.0)
    assert out.loc[0, "confidence"] == pytest.approx(0.75)
    assert out.loc[0, "rank"] == 1
    assert "2 day(s) through D-1" in out.loc[0, "reason"]
    assert "800.00" in out.loc[0, "reason"]


def test_ranking_order_descending_by_business_risk_score() -> None:
    """Candidates are ordered descending by business_risk_score within store-day."""
    candidates = _make_candidates(
        [
            {"sku_id": "SKU-LOW", "expected_demand": 1.0, "suspicion_score": 0.9},
            {"sku_id": "SKU-HIGH", "expected_demand": 5.0, "suspicion_score": 0.8},
            {"sku_id": "SKU-MID", "expected_demand": 3.0, "suspicion_score": 0.7},
        ]
    )
    sku_master = pd.DataFrame(
        {
            "sku_id": ["SKU-LOW", "SKU-HIGH", "SKU-MID"],
            "unit_price_inr": [100.0, 100.0, 100.0],
        }
    )

    out = rank_phantom_stockouts(candidates, sku_master)

    assert list(out["sku_id"]) == ["SKU-HIGH", "SKU-MID", "SKU-LOW"]
    assert list(out["rank"]) == [1, 2, 3]


def test_ranking_independently_across_stores_and_dates() -> None:
    """Top-N ranking and rank numbering reset independently per (date, store_id)."""
    candidates = _make_candidates(
        [
            {"date": "2026-06-10", "store_id": "STR-1", "sku_id": "SKU-1", "expected_demand": 2.0},
            {"date": "2026-06-10", "store_id": "STR-1", "sku_id": "SKU-2", "expected_demand": 5.0},
            {"date": "2026-06-10", "store_id": "STR-2", "sku_id": "SKU-1", "expected_demand": 10.0},
            {"date": "2026-06-11", "store_id": "STR-1", "sku_id": "SKU-1", "expected_demand": 3.0},
        ]
    )
    sku_master = pd.DataFrame(
        {"sku_id": ["SKU-1", "SKU-2"], "unit_price_inr": [100.0, 100.0]}
    )

    out = rank_phantom_stockouts(candidates, sku_master, top_n=1)

    assert len(out) == 3
    str1_d10 = out[(out["store_id"] == "STR-1") & (out["date"] == "2026-06-10")]
    str2_d10 = out[(out["store_id"] == "STR-2") & (out["date"] == "2026-06-10")]
    assert str1_d10["sku_id"].iloc[0] == "SKU-2"
    assert str1_d10["rank"].iloc[0] == 1
    assert str2_d10["sku_id"].iloc[0] == "SKU-1"
    assert str2_d10["rank"].iloc[0] == 1


def test_maximum_20_candidates_per_store_day_default() -> None:
    """Default top_n=20 caps recommendations at 20 per store-day."""
    rows = [
        {"sku_id": f"SKU-{i:02d}", "expected_demand": float(i + 1)}
        for i in range(25)
    ]
    candidates = _make_candidates(rows)
    sku_master = pd.DataFrame(
        {
            "sku_id": [f"SKU-{i:02d}" for i in range(25)],
            "unit_price_inr": [100.0] * 25,
        }
    )

    out = rank_phantom_stockouts(candidates, sku_master)

    assert len(out) == 20
    assert list(out["rank"]) == list(range(1, 21))
    assert out.loc[0, "sku_id"] == "SKU-24"


def test_custom_top_n_limits_results() -> None:
    """Custom top_n restricts output count per store-day."""
    rows = [{"sku_id": f"SKU-{i}", "expected_demand": float(i + 1)} for i in range(5)]
    candidates = _make_candidates(rows)
    sku_master = pd.DataFrame(
        {"sku_id": [f"SKU-{i}" for i in range(5)], "unit_price_inr": [50.0] * 5}
    )

    out = rank_phantom_stockouts(candidates, sku_master, top_n=2)

    assert len(out) == 2
    assert list(out["sku_id"]) == ["SKU-4", "SKU-3"]
    assert list(out["rank"]) == [1, 2]


def test_missing_sku_price_safely_excluded_not_zeroed() -> None:
    """SKUs with missing unit_price_inr or missing from sku_master are excluded."""
    candidates = _make_candidates(
        [
            {"sku_id": "SKU-VALID", "expected_demand": 2.0},
            {"sku_id": "SKU-NAN-PRICE", "expected_demand": 10.0},
            {"sku_id": "SKU-MISSING-MASTER", "expected_demand": 10.0},
        ]
    )
    sku_master = pd.DataFrame(
        {
            "sku_id": ["SKU-VALID", "SKU-NAN-PRICE"],
            "unit_price_inr": [100.0, np.nan],
        }
    )

    out = rank_phantom_stockouts(candidates, sku_master)

    assert list(out["sku_id"]) == ["SKU-VALID"]


def test_duplicate_sku_master_entries_raise_value_error() -> None:
    """Duplicate sku_id rows in sku_master raise ValueError."""
    candidates = _make_candidates([{"sku_id": "SKU-1"}])
    sku_master = pd.DataFrame(
        {"sku_id": ["SKU-1", "SKU-1"], "unit_price_inr": [100.0, 120.0]}
    )

    with pytest.raises(ValueError, match="duplicate"):
        rank_phantom_stockouts(candidates, sku_master)


def test_invalid_inputs_and_columns_raise_errors() -> None:
    """Missing columns, invalid top_n, negative price, and invalid types raise errors."""
    candidates = _make_candidates([{"sku_id": "SKU-1"}])
    sku_master = pd.DataFrame({"sku_id": ["SKU-1"], "unit_price_inr": [100.0]})

    with pytest.raises(ValueError, match="top_n"):
        rank_phantom_stockouts(candidates, sku_master, top_n=0)

    with pytest.raises(TypeError, match="top_n"):
        rank_phantom_stockouts(candidates, sku_master, top_n=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="unit_price_inr"):
        rank_phantom_stockouts(candidates, sku_master.drop(columns=["unit_price_inr"]))

    bad_price_master = pd.DataFrame({"sku_id": ["SKU-1"], "unit_price_inr": [-5.0]})
    with pytest.raises(ValueError, match="negative"):
        rank_phantom_stockouts(candidates, bad_price_master)

    with pytest.raises(ValueError, match="detection_reason"):
        rank_phantom_stockouts(candidates.drop(columns=["detection_reason"]), sku_master)


def test_empty_candidates_returns_empty_dataframe_with_schema() -> None:
    """Empty detection_candidates returns an empty DataFrame with expected columns."""
    empty_candidates = pd.DataFrame(
        columns=[
            "date",
            "store_id",
            "sku_id",
            "zero_sales_streak",
            "expected_demand",
            "demand_std",
            "on_hand_eod",
            "suspicion_score",
            "detection_reason",
        ]
    )
    sku_master = pd.DataFrame({"sku_id": ["SKU-1"], "unit_price_inr": [100.0]})

    out = rank_phantom_stockouts(empty_candidates, sku_master)

    assert out.empty
    assert list(out.columns) == OUTPUT_COLUMNS


def test_deterministic_tie_breaking() -> None:
    """Identical business_risk_score ties break deterministically."""
    candidates = _make_candidates(
        [
            {
                "sku_id": "SKU-C",
                "expected_demand": 2.0,
                "suspicion_score": 0.5,
                "zero_sales_streak": 2,
            },
            {
                "sku_id": "SKU-B",
                "expected_demand": 1.0,
                "suspicion_score": 1.0,
                "zero_sales_streak": 2,
            },
            {
                "sku_id": "SKU-A",
                "expected_demand": 2.0,
                "suspicion_score": 0.5,
                "zero_sales_streak": 4,
            },
        ]
    )
    # All three have business_risk_score == 100.0:
    # SKU-B has higher suspicion_score (1.0), then SKU-A vs SKU-C breaks on streak (4 > 2).
    sku_master = pd.DataFrame(
        {
            "sku_id": ["SKU-A", "SKU-B", "SKU-C"],
            "unit_price_inr": [100.0, 100.0, 100.0],
        }
    )

    out = rank_phantom_stockouts(candidates, sku_master)

    assert list(out["sku_id"]) == ["SKU-B", "SKU-A", "SKU-C"]


def test_input_dataframes_not_modified() -> None:
    """rank_phantom_stockouts does not mutate detection_candidates or sku_master."""
    candidates = _make_candidates([{"date": "2026-06-10", "sku_id": "SKU-1"}])
    sku_master = pd.DataFrame({"sku_id": ["SKU-1"], "unit_price_inr": [150.0]})

    cand_snap = candidates.copy(deep=True)
    sku_snap = sku_master.copy(deep=True)

    _ = rank_phantom_stockouts(candidates, sku_master)

    pd.testing.assert_frame_equal(candidates, cand_snap)
    pd.testing.assert_frame_equal(sku_master, sku_snap)


def test_confidence_bounds_and_validation() -> None:
    """Confidence is bounded in [0, 1] and invalid suspicion_score raises ValueError."""
    candidates = _make_candidates(
        [
            {"sku_id": "SKU-1", "suspicion_score": 1.0},
            {"sku_id": "SKU-2", "suspicion_score": 0.25},
        ]
    )
    sku_master = pd.DataFrame(
        {"sku_id": ["SKU-1", "SKU-2"], "unit_price_inr": [100.0, 100.0]}
    )

    out = rank_phantom_stockouts(candidates, sku_master)
    assert ((out["confidence"] >= 0.0) & (out["confidence"] <= 1.0)).all()
    assert list(out["confidence"]) == [1.0, 0.25]

    invalid_candidates = _make_candidates([{"sku_id": "SKU-1", "suspicion_score": 1.2}])
    with pytest.raises(ValueError, match="suspicion_score"):
        rank_phantom_stockouts(invalid_candidates, sku_master)


def test_raw_stat_ranking_mode_ignores_price_dominance() -> None:
    """In raw_stat mode, higher raw_stat ranks first regardless of unit_price_inr."""
    candidates = _make_candidates(
        [
            {
                "sku_id": "SKU-CHEAP-HIGH-STAT",
                "expected_demand": 4.0,
                "suspicion_score": 0.99,
                "raw_stat": 15.0,
            },
            {
                "sku_id": "SKU-EXPENSIVE-LOW-STAT",
                "expected_demand": 4.0,
                "suspicion_score": 0.95,
                "raw_stat": 3.0,
            },
        ]
    )
    sku_master = pd.DataFrame(
        {
            "sku_id": ["SKU-CHEAP-HIGH-STAT", "SKU-EXPENSIVE-LOW-STAT"],
            "unit_price_inr": [20.0, 2000.0],
        }
    )

    out = rank_phantom_stockouts(candidates, sku_master, ranking_mode="raw_stat")

    assert list(out["sku_id"]) == ["SKU-CHEAP-HIGH-STAT", "SKU-EXPENSIVE-LOW-STAT"]
    assert list(out["rank"]) == [1, 2]
