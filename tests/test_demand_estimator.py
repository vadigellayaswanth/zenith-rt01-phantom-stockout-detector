"""Functional tests for src/demand_estimation/estimator.py using small in-memory DataFrames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.demand_estimation.estimator import (
    OUTPUT_COLUMNS,
    estimate_demand,
    estimate_frozen_pre_streak_demand,
)


def test_historical_demand_average_and_std() -> None:
    """Computes expected_demand, demand_std, and history_days from prior sales."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            ),
            "store_id": ["STR-1"] * 4,
            "sku_id": ["SKU-1"] * 4,
            "units_sold": [2.0, 4.0, 6.0, 10.0],
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    assert out.loc[3, "history_days"] == 3
    assert out.loc[3, "expected_demand"] == pytest.approx(4.0)
    assert out.loc[3, "demand_std"] == pytest.approx(2.0)


def test_weekday_specific_demand_used_when_sufficient_history() -> None:
    """Uses weekday-specific average when >= 3 prior same-weekday observations exist."""
    # Three prior Mondays (2026-06-01, 06-08, 06-15) with sales=10.0,
    # interleaved with Tuesdays (sales=2.0), predicting Monday 2026-06-22.
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2026-06-01",
                    "2026-06-02",
                    "2026-06-08",
                    "2026-06-09",
                    "2026-06-15",
                    "2026-06-16",
                    "2026-06-22",
                ]
            ),
            "store_id": ["STR-1"] * 7,
            "sku_id": ["SKU-1"] * 7,
            "units_sold": [10.0, 2.0, 10.0, 2.0, 10.0, 2.0, 0.0],
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    # Target date 2026-06-22 (index 6) is a Monday with 3 prior Mondays -> 10.0, not overall mean.
    assert out.loc[6, "history_days"] == 6
    assert out.loc[6, "expected_demand"] == pytest.approx(10.0)
    assert out.loc[6, "demand_std"] == pytest.approx(0.0)


def test_no_look_ahead_rule() -> None:
    """Changing today's or future sales does not affect today's estimated demand."""
    base_df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            ),
            "store_id": ["STR-1"] * 4,
            "sku_id": ["SKU-1"] * 4,
            "units_sold": [4.0, 6.0, 8.0, 10.0],
        }
    )
    modified_df = base_df.copy()
    modified_df.loc[2, "units_sold"] = 999.0  # target date (2026-06-03)
    modified_df.loc[3, "units_sold"] = 888.0  # future date (2026-06-04)

    base_out = estimate_demand(base_df, lookback_window_days=28)
    mod_out = estimate_demand(modified_df, lookback_window_days=28)

    assert mod_out.loc[2, "expected_demand"] == pytest.approx(
        base_out.loc[2, "expected_demand"]
    )
    assert mod_out.loc[2, "demand_std"] == pytest.approx(base_out.loc[2, "demand_std"])
    assert mod_out.loc[2, "history_days"] == base_out.loc[2, "history_days"]


def test_calendar_day_lookback_excludes_stale_observations() -> None:
    """Observations outside [date - lookback_window_days, date) are excluded."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-08", "2026-06-10"]),
            "store_id": ["STR-1"] * 3,
            "sku_id": ["SKU-1"] * 3,
            "units_sold": [100.0, 4.0, 0.0],
        }
    )

    # For 2026-06-10 with lookback=7D, window is [2026-06-03, 2026-06-10):
    # 2026-06-01 is outside the calendar window; only 2026-06-08 contributes.
    out = estimate_demand(df, lookback_window_days=7)

    assert out.loc[2, "history_days"] == 1
    assert out.loc[2, "expected_demand"] == pytest.approx(4.0)


def test_missing_historical_sales_excluded_not_zero_filled() -> None:
    """Missing units_sold values are excluded from averages and history_days."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02", "2026-06-03"]),
            "store_id": ["STR-1"] * 3,
            "sku_id": ["SKU-1"] * 3,
            "units_sold": [6.0, np.nan, 4.0],
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    # Day 3 only sees day 1 (6.0), since day 2 is NaN.
    assert out.loc[2, "history_days"] == 1
    assert out.loc[2, "expected_demand"] == pytest.approx(6.0)


def test_no_historical_observations_returns_nan_and_zero_history() -> None:
    """Rows with zero usable history return NaN demand/std and history_days == 0."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02"]),
            "store_id": ["STR-1", "STR-1"],
            "sku_id": ["SKU-1", "SKU-1"],
            "units_sold": [np.nan, 5.0],
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    assert out.loc[0, "history_days"] == 0
    assert pd.isna(out.loc[0, "expected_demand"])
    assert pd.isna(out.loc[0, "demand_std"])

    # Day 2 also has 0 usable history because day 1 was NaN.
    assert out.loc[1, "history_days"] == 0
    assert pd.isna(out.loc[1, "expected_demand"])
    assert pd.isna(out.loc[1, "demand_std"])


def test_genuine_zero_sales_history_produces_zero_demand() -> None:
    """Observed zero-sales days produce expected_demand == 0.0 with history_days > 0."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            ),
            "store_id": ["STR-1"] * 4,
            "sku_id": ["SKU-1"] * 4,
            "units_sold": [0.0, 0.0, 0.0, 5.0],
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    assert out.loc[3, "history_days"] == 3
    assert out.loc[3, "expected_demand"] == pytest.approx(0.0)
    assert out.loc[3, "demand_std"] == pytest.approx(0.0)


def test_duplicate_store_sku_date_raises_value_error() -> None:
    """Duplicate (store_id, sku_id, date) rows raise ValueError."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-01"]),
            "store_id": ["STR-1", "STR-1"],
            "sku_id": ["SKU-1", "SKU-1"],
            "units_sold": [2.0, 3.0],
        }
    )

    with pytest.raises(ValueError, match="duplicate"):
        estimate_demand(df)


@pytest.mark.parametrize("missing_col", ["store_id", "sku_id"])
def test_missing_identifiers_raise_value_error(missing_col: str) -> None:
    """Missing values in store_id or sku_id raise ValueError."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02"]),
            "store_id": ["STR-1", "STR-1"],
            "sku_id": ["SKU-1", "SKU-1"],
            "units_sold": [2.0, 3.0],
        }
    )
    df.loc[1, missing_col] = None

    with pytest.raises(ValueError, match=missing_col):
        estimate_demand(df)


def test_promotion_days_excluded_from_historical_demand() -> None:
    """Promotion days are excluded from baseline demand and history_days."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            ),
            "store_id": ["STR-1"] * 4,
            "sku_id": ["SKU-1"] * 4,
            "units_sold": [2.0, 50.0, 4.0, 1.0],
            "on_promo": [0, 1, 0, 0],
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    assert out.loc[3, "history_days"] == 2
    assert out.loc[3, "expected_demand"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    "promo_values",
    [
        [False, True, False, False],
        [0, 1, 0, 0],
        ["false", "True", "0", "0"],
        ["0", "1", None, "FALSE"],
    ],
)
def test_supported_promotion_indicator_formats(promo_values: list[object]) -> None:
    """Boolean, numeric 0/1, and supported string promotion indicators are parsed."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04"]
            ),
            "store_id": ["STR-1"] * 4,
            "sku_id": ["SKU-1"] * 4,
            "units_sold": [2.0, 50.0, 4.0, 1.0],
            "on_promo": promo_values,
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    assert out.loc[3, "history_days"] == 2
    assert out.loc[3, "expected_demand"] == pytest.approx(3.0)


@pytest.mark.parametrize("bad_promo", ["yes", 2, -1])
def test_invalid_promotion_indicator_raises_value_error(bad_promo: object) -> None:
    """Unrecognized promotion indicator values raise ValueError."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02"]),
            "store_id": ["STR-1", "STR-1"],
            "sku_id": ["SKU-1", "SKU-1"],
            "units_sold": [2.0, 3.0],
            "on_promo": [0, bad_promo],
        }
    )

    with pytest.raises(ValueError, match="on_promo"):
        estimate_demand(df)


def test_input_dataframe_not_modified() -> None:
    """estimate_demand does not mutate the caller's input DataFrame."""
    df = pd.DataFrame(
        {
            "date": ["2026-06-02", "2026-06-01"],
            "store_id": ["STR-1", "STR-1"],
            "sku_id": ["SKU-1", "SKU-1"],
            "units_sold": [4.0, 2.0],
            "on_promo": ["0", "1"],
        }
    )
    snapshot = df.copy(deep=True)

    _ = estimate_demand(df)

    pd.testing.assert_frame_equal(df, snapshot)


def test_output_columns_and_row_order_preserved() -> None:
    """Output contains required columns and preserves unsorted input row order."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-02", "2026-06-01", "2026-06-02", "2026-06-01"]
            ),
            "store_id": ["STR-2", "STR-1", "STR-1", "STR-2"],
            "sku_id": ["SKU-B", "SKU-A", "SKU-A", "SKU-B"],
            "units_sold": [10.0, 2.0, 5.0, 8.0],
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    assert list(out.columns) == OUTPUT_COLUMNS
    assert list(out["store_id"]) == ["STR-2", "STR-1", "STR-1", "STR-2"]
    assert list(out["sku_id"]) == ["SKU-B", "SKU-A", "SKU-A", "SKU-B"]
    assert list(out["date"]) == list(df["date"])
    assert out.loc[0, "expected_demand"] == pytest.approx(8.0)
    assert out.loc[2, "expected_demand"] == pytest.approx(2.0)


def test_single_historical_observation_returns_valid_demand_and_nan_std() -> None:
    """A single prior observation yields valid expected_demand and NaN demand_std."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02"]),
            "store_id": ["STR-1", "STR-1"],
            "sku_id": ["SKU-1", "SKU-1"],
            "units_sold": [7.0, 3.0],
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    assert out.loc[1, "history_days"] == 1
    assert out.loc[1, "expected_demand"] == pytest.approx(7.0)
    assert pd.isna(out.loc[1, "demand_std"])


def test_weekday_nan_std_falls_back_to_overall_std() -> None:
    """When weekday std is NaN, demand_std falls back to valid overall_std."""
    # lookback=7 -> min_weekday_obs=1; 2026-06-01 (Mon) is in [2026-06-01, 2026-06-08).
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-06-01", "2026-06-02", "2026-06-03", "2026-06-08"]
            ),
            "store_id": ["STR-1"] * 4,
            "sku_id": ["SKU-1"] * 4,
            "units_sold": [10.0, 2.0, 4.0, 0.0],
        }
    )

    out = estimate_demand(df, lookback_window_days=7)

    expected_overall_std = float(np.std([10.0, 2.0, 4.0], ddof=1))
    assert out.loc[3, "history_days"] == 3
    assert out.loc[3, "expected_demand"] == pytest.approx(10.0)
    assert out.loc[3, "demand_std"] == pytest.approx(expected_overall_std)


def test_categorical_store_and_sku_ids_supported() -> None:
    """Categorical store_id and sku_id columns with unused categories work cleanly."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-06-01", "2026-06-02"]),
            "store_id": pd.Categorical(
                ["STR-1", "STR-1"], categories=["STR-1", "STR-UNUSED"]
            ),
            "sku_id": pd.Categorical(
                ["SKU-1", "SKU-1"], categories=["SKU-1", "SKU-UNUSED"]
            ),
            "units_sold": [5.0, 2.0],
        }
    )

    out = estimate_demand(df, lookback_window_days=28)

    assert len(out) == 2
    assert out.loc[1, "history_days"] == 1
    assert out.loc[1, "expected_demand"] == pytest.approx(5.0)
    assert pd.isna(out.loc[1, "demand_std"])


def test_frozen_pre_streak_demand_stays_fixed_and_requires_min_history() -> None:
    """Frozen pre-streak demand stays constant during a streak and requires >= 7 history days."""
    # 7 days of sales=4.0 (2026-06-01..06-07), followed by 6 zero-sales days (06-08..06-13).
    dates = pd.date_range("2026-06-01", "2026-06-13", freq="D")
    sales = [4.0] * 7 + [0.0] * 6
    df = pd.DataFrame(
        {
            "date": dates,
            "store_id": ["STR-1"] * len(dates),
            "sku_id": ["SKU-1"] * len(dates),
            "units_sold": sales,
        }
    )

    out = estimate_frozen_pre_streak_demand(
        df, lookback_window_days=28, min_history_days=7
    )

    # First 7 days have < 7 prior days -> NaN expected_demand.
    assert out.loc[:6, "expected_demand"].isna().all()
    # From 06-08 (streak start S) onward, expected_demand freezes at 4.0 throughout the streak.
    assert np.allclose(out.loc[7:, "expected_demand"], 4.0)
    assert (out.loc[7:, "history_days"] == 7).all()
