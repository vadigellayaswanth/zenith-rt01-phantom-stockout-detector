"""End-to-end integration tests for the R5 production pipeline in src/pipeline.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.pipeline import SUBMISSION_COLUMNS, run_detection_pipeline


def _write_synthetic_dataset(
    data_dir: Path,
    sales_rows: list[dict[str, object]],
    sku_rows: list[dict[str, object]],
    store_ids: list[str] | None = None,
) -> None:
    """Write a minimal organiser-schema dataset into ``data_dir``."""
    data_dir.mkdir(parents=True, exist_ok=True)
    sales_df = pd.DataFrame(sales_rows)
    sales_df["date"] = pd.to_datetime(sales_df["date"])
    sales_df.to_parquet(data_dir / "daily_sales_inventory.parquet", index=False)

    pd.DataFrame(sku_rows).to_csv(data_dir / "sku_master.csv", index=False)

    if store_ids is None:
        store_ids = sorted(sales_df["store_id"].unique().tolist())
    store_df = pd.DataFrame(
        {
            "store_id": store_ids,
            "store_name": [f"Store {s}" for s in store_ids],
            "opening_date": ["2022-01-01"] * len(store_ids),
        }
    )
    store_df.to_csv(data_dir / "store_master.csv", index=False)

    pd.DataFrame(
        {
            "promo_id": ["PRM-1"],
            "start_date": ["2026-05-01"],
            "end_date": ["2026-05-02"],
        }
    ).to_csv(data_dir / "promotion_calendar.csv", index=False)

    pd.DataFrame(
        {
            "date": ["2026-01-26"],
            "holiday_name": ["Republic Day"],
        }
    ).to_csv(data_dir / "holiday_calendar.csv", index=False)


def _build_base_series(
    start: str = "2026-05-01",
    end: str = "2026-06-08",
    store_id: str = "STR-01",
    sku_id: str = "SKU-01",
    zero_from: str = "2026-06-01",
    include_peer_store: bool = True,
) -> list[dict[str, object]]:
    """Build daily sales/inventory records with positive demand then zero sales.

    When ``include_peer_store`` is True, also adds an active peer store
    ``STR-PEER`` selling the SKU so cross-store zero share stays below 90%.
    """
    rows: list[dict[str, object]] = []
    zero_ts = pd.Timestamp(zero_from)
    for dt in pd.date_range(start, end, freq="D"):
        is_zero = dt >= zero_ts
        rows.append(
            {
                "date": dt,
                "store_id": store_id,
                "sku_id": sku_id,
                "units_sold": 0 if is_zero else 4,
                "on_hand_eod": 12,
                "on_promo": 0,
            }
        )
        if include_peer_store:
            rows.append(
                {
                    "date": dt,
                    "store_id": "STR-PEER",
                    "sku_id": sku_id,
                    "units_sold": 4,
                    "on_hand_eod": 12,
                    "on_promo": 0,
                }
            )
    return rows


def test_pipeline_integration_and_output_schema(tmp_path: Path) -> None:
    """Pipeline integrates all R5 stages and returns exact submission schema."""
    data_dir = tmp_path / "data"
    rows = _build_base_series(start="2026-05-01", end="2026-06-08", zero_from="2026-06-01")
    sku_rows = [{"sku_id": "SKU-01", "unit_price_inr": 150.0}]
    _write_synthetic_dataset(data_dir, rows, sku_rows)

    out = run_detection_pipeline(
        data_dir=data_dir,
        start_date="2026-06-06",
        end_date="2026-06-08",
    )

    assert list(out.columns) == SUBMISSION_COLUMNS
    assert len(out) == 3
    assert out["date"].str.match(r"^\d{4}-\d{2}-\d{2}$").all()
    assert ((out["confidence"] >= 0.0) & (out["confidence"] <= 1.0)).all()
    assert (out["rank"] == 1).all()
    assert out["reason"].str.contains("through D-1").all()


def test_pipeline_preserves_d_minus_1_no_look_ahead(tmp_path: Path) -> None:
    """Changing units_sold or on_hand_eod on date D does not alter D's recommendations."""
    dir_base = tmp_path / "base"
    dir_mod = tmp_path / "mod"
    rows = _build_base_series(start="2026-05-01", end="2026-06-08", zero_from="2026-06-01")
    sku_rows = [{"sku_id": "SKU-01", "unit_price_inr": 150.0}]

    _write_synthetic_dataset(dir_base, rows, sku_rows)

    mod_rows = [dict(r) for r in rows]
    for r in mod_rows:
        if r["date"] == pd.Timestamp("2026-06-08") and r["store_id"] == "STR-01":
            r["units_sold"] = 999
            r["on_hand_eod"] = 0
    _write_synthetic_dataset(dir_mod, mod_rows, sku_rows)

    base_out = run_detection_pipeline(dir_base, "2026-06-08", "2026-06-08")
    mod_out = run_detection_pipeline(dir_mod, "2026-06-08", "2026-06-08")

    pd.testing.assert_frame_equal(base_out, mod_out)


def test_pipeline_preserves_long_streaks_crossing_window_boundary(
    tmp_path: Path,
) -> None:
    """Streaks starting before the 28-day demand warm-up preserve frozen demand and full streak."""
    data_dir = tmp_path / "data"
    # Positive sales 2026-05-01..2026-05-11 (11 days >= 7), zero sales 2026-05-12..2026-06-15.
    rows = _build_base_series(
        start="2026-05-01",
        end="2026-06-15",
        zero_from="2026-05-12",
    )
    sku_rows = [{"sku_id": "SKU-01", "unit_price_inr": 100.0}]
    _write_synthetic_dataset(data_dir, rows, sku_rows)

    out = run_detection_pipeline(data_dir, "2026-06-15", "2026-06-15")

    # On 2026-06-15, streak through 06-14 is 34 days (even > 28 days!), frozen at 4.0/day.
    assert len(out) == 1
    assert "34 day(s) through D-1" in out.loc[0, "reason"]


def test_pipeline_enforces_min_streak_5_and_3d_cross_store_downweight(
    tmp_path: Path,
) -> None:
    """Streaks < 5 are ignored; chain-wide (>=90%) 3-day zero SKUs are suppressed."""
    data_dir = tmp_path / "data"
    rows: list[dict[str, object]] = []
    dates = pd.date_range("2026-05-01", "2026-06-07", freq="D")
    for i in range(1, 11):
        sid = f"STR-{i:02d}"
        for dt in dates:
            is_zero = dt >= pd.Timestamp("2026-06-01")
            rows.append(
                {
                    "date": dt,
                    "store_id": sid,
                    "sku_id": "SKU-DELISTED",
                    "units_sold": 0 if is_zero else 4,
                    "on_hand_eod": 12,
                    "on_promo": 0,
                }
            )
            rows.append(
                {
                    "date": dt,
                    "store_id": sid,
                    "sku_id": "SKU-PHANTOM",
                    "units_sold": 0 if (is_zero and sid == "STR-01") else 4,
                    "on_hand_eod": 12,
                    "on_promo": 0,
                }
            )
    sku_rows = [
        {"sku_id": "SKU-DELISTED", "unit_price_inr": 500.0},
        {"sku_id": "SKU-PHANTOM", "unit_price_inr": 100.0},
    ]
    _write_synthetic_dataset(data_dir, rows, sku_rows)

    # On 2026-06-05 (prior_streak=4 < 5): no predictions.
    out_d05 = run_detection_pipeline(data_dir, "2026-06-05", "2026-06-05")
    assert out_d05.empty

    # On 2026-06-06 (prior_streak=5): only SKU-PHANTOM in STR-01 survives; SKU-DELISTED is 100% zero -> 0.
    out_d06 = run_detection_pipeline(data_dir, "2026-06-06", "2026-06-06")
    assert list(out_d06["sku_id"]) == ["SKU-PHANTOM"]
    assert list(out_d06["store_id"]) == ["STR-01"]


def test_pipeline_filters_to_date_window(tmp_path: Path) -> None:
    """Output contains only dates within [start_date, end_date]."""
    data_dir = tmp_path / "data"
    rows = _build_base_series(
        start="2026-05-01",
        end="2026-06-10",
        zero_from="2026-06-01",
    )
    sku_rows = [{"sku_id": "SKU-01", "unit_price_inr": 100.0}]
    _write_synthetic_dataset(data_dir, rows, sku_rows)

    out = run_detection_pipeline(data_dir, "2026-06-06", "2026-06-08")

    assert sorted(out["date"].unique().tolist()) == [
        "2026-06-06",
        "2026-06-07",
        "2026-06-08",
    ]


def test_pipeline_handles_empty_candidate_set(tmp_path: Path) -> None:
    """When no suspicious candidates exist, returns empty DataFrame with schema."""
    data_dir = tmp_path / "data"
    rows = _build_base_series(
        start="2026-05-01",
        end="2026-06-08",
        zero_from="2026-12-31",
        include_peer_store=False,
    )
    sku_rows = [{"sku_id": "SKU-01", "unit_price_inr": 100.0}]
    _write_synthetic_dataset(data_dir, rows, sku_rows)

    csv_path = tmp_path / "out" / "empty.csv"
    out = run_detection_pipeline(
        data_dir, "2026-06-06", "2026-06-08", output_path=csv_path
    )

    assert out.empty
    assert list(out.columns) == SUBMISSION_COLUMNS
    assert csv_path.is_file()
    written = pd.read_csv(csv_path)
    assert list(written.columns) == SUBMISSION_COLUMNS
    assert written.empty


def test_pipeline_caps_at_top_20_per_store_day(tmp_path: Path) -> None:
    """Recommendations are capped at 20 per store per day."""
    data_dir = tmp_path / "data"
    rows: list[dict[str, object]] = []
    sku_rows: list[dict[str, object]] = []
    for i in range(25):
        sku_id = f"SKU-{i:02d}"
        rows.extend(
            _build_base_series(
                start="2026-05-10",
                end="2026-06-06",
                store_id="STR-01",
                sku_id=sku_id,
                zero_from="2026-06-01",
            )
        )
        sku_rows.append({"sku_id": sku_id, "unit_price_inr": float(50 + i)})
    _write_synthetic_dataset(data_dir, rows, sku_rows)

    out = run_detection_pipeline(data_dir, "2026-06-06", "2026-06-06", top_n=20)

    assert len(out) == 20
    assert list(out["rank"]) == list(range(1, 21))


def test_pipeline_preserves_all_25_stores_with_candidates(tmp_path: Path) -> None:
    """All 25 stores are preserved when each has an eligible store-specific phantom SKU."""
    data_dir = tmp_path / "data"
    store_ids = [f"STR-{i:02d}" for i in range(1, 26)]
    dates = pd.date_range("2026-05-15", "2026-06-06", freq="D")
    rows: list[dict[str, object]] = []
    sku_rows: list[dict[str, object]] = []
    # Each store i has its own SKU-i at 0 sales from 06-01, while all other 24 stores sell it.
    for i, target_store in enumerate(store_ids, start=1):
        sku_id = f"SKU-{i:02d}"
        sku_rows.append({"sku_id": sku_id, "unit_price_inr": 100.0})
        for sid in store_ids:
            for dt in dates:
                is_zero = (sid == target_store) and (dt >= pd.Timestamp("2026-06-01"))
                rows.append(
                    {
                        "date": dt,
                        "store_id": sid,
                        "sku_id": sku_id,
                        "units_sold": 0 if is_zero else 4,
                        "on_hand_eod": 12,
                        "on_promo": 0,
                    }
                )
    _write_synthetic_dataset(data_dir, rows, sku_rows, store_ids=store_ids)

    out = run_detection_pipeline(data_dir, "2026-06-06", "2026-06-06")

    assert sorted(out["store_id"].unique().tolist()) == store_ids
    assert len(out) == 25


def test_pipeline_writes_formatted_csv(tmp_path: Path) -> None:
    """When output_path is supplied, writes a valid formatted CSV file."""
    data_dir = tmp_path / "data"
    rows = _build_base_series(start="2026-05-10", end="2026-06-07", zero_from="2026-06-01")
    sku_rows = [{"sku_id": "SKU-01", "unit_price_inr": 120.0}]
    _write_synthetic_dataset(data_dir, rows, sku_rows)

    csv_path = tmp_path / "submission" / "R1_predictions_dev.csv"
    out = run_detection_pipeline(
        data_dir, "2026-06-06", "2026-06-07", output_path=csv_path
    )

    assert csv_path.is_file()
    loaded = pd.read_csv(csv_path)
    assert list(loaded.columns) == SUBMISSION_COLUMNS
    assert len(loaded) == len(out)
    assert loaded["date"].tolist() == ["2026-06-06", "2026-06-07"]


def test_pipeline_does_not_modify_source_files(tmp_path: Path) -> None:
    """Source Parquet and CSV files on disk are not modified by the pipeline."""
    data_dir = tmp_path / "data"
    rows = _build_base_series(start="2026-05-10", end="2026-06-07", zero_from="2026-06-01")
    sku_rows = [{"sku_id": "SKU-01", "unit_price_inr": 120.0}]
    _write_synthetic_dataset(data_dir, rows, sku_rows)

    file_bytes_before = {
        p.name: p.read_bytes() for p in sorted(data_dir.iterdir()) if p.is_file()
    }

    _ = run_detection_pipeline(data_dir, "2026-06-06", "2026-06-07")

    file_bytes_after = {
        p.name: p.read_bytes() for p in sorted(data_dir.iterdir()) if p.is_file()
    }
    assert file_bytes_before == file_bytes_after
