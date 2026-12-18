"""Rule-based, margin-aware Smart Discount & Offer Recommendation Engine.

Operates independently of the validated R5 phantom stock-out detection pipeline.
Strictly enforces D-1 temporal boundaries: for audit date D, all sales,
inventory, and historical promotion observations are restricted to <= D-1.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import pandas as pd

TWO_PLACES = Decimal("0.01")
HUNDRED = Decimal("100")
SAFE_MARGIN_RETENTION = Decimal("0.25")
SAFE_DISCOUNT_CAP_RATIO = Decimal("0.75")

MIN_HIST_AVG_SALES = 0.5
MIN_SALES_DECLINE_PCT = 30.0
MIN_INVENTORY_COVER_DAYS = 14.0
MIN_MULTIBUY_ON_HAND = 6
BOGO_MIN_INVENTORY_DAYS = 60.0
BOGO_MIN_DECLINE_PCT = 80.0
B2G1_MIN_INVENTORY_DAYS = 30.0
B2G1_MIN_DECLINE_PCT = 60.0
LIMITED_PERIOD_MIN_DAYS = 45.0

VERIFIED_AVAILABLE = "Verified Available"
VERIFICATION_REQUIRED = "Physical Verification Required"
EXCLUDED_STOCKOUT = "Excluded (Stock-Out / Discrepancy)"
EXCLUDED_R5_ALERT = "Excluded (Unresolved R5 Phantom Alert)"

STOCKOUT_OR_DISCREPANCY_STATUSES = {
    "Physical shelf stock-out confirmed",
    "Inventory discrepancy confirmed",
}


def _quantize_2(val: Decimal) -> Decimal:
    return val.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def _to_decimal(value: Any) -> Decimal | None:
    if value is None or pd.isna(value):
        return None
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite():
        return None
    return d


def load_store_sales_slice(
    parquet_path: Path,
    store_id: str,
    audit_date: str | pd.Timestamp,
    lookback_days: int = 56,
) -> pd.DataFrame:
    """Load filtered PyArrow sales/inventory for one store strictly through D-1."""
    if not parquet_path.is_file():
        return pd.DataFrame(
            columns=["date", "store_id", "sku_id", "units_sold", "on_hand_eod", "on_promo"]
        )
    d_ts = pd.Timestamp(audit_date).normalize()
    cutoff_ts = d_ts - pd.Timedelta(days=1)
    start_ts = d_ts - pd.Timedelta(days=lookback_days)
    df = pd.read_parquet(
        parquet_path,
        columns=["date", "store_id", "sku_id", "units_sold", "on_hand_eod", "on_promo"],
        filters=[
            ("store_id", "==", store_id),
            ("date", ">=", start_ts),
            ("date", "<=", cutoff_ts),
        ],
    )
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def evaluate_custom_discount(
    unit_price_inr: Any,
    unit_cost_inr: Any,
    proposed_discount_pct: Any,
) -> dict[str, Any]:
    """Evaluate a proposed discount % using Decimal arithmetic and 25% margin floor."""
    price = _to_decimal(unit_price_inr)
    cost = _to_decimal(unit_cost_inr)
    disc = _to_decimal(proposed_discount_pct)

    if price is None or cost is None or disc is None or price <= 0 or cost < 0 or price <= cost:
        return {
            "valid": False,
            "margin_safe": False,
            "original_margin": Decimal("0.00"),
            "max_breakeven_pct": Decimal("0.00"),
            "safe_cap_pct": 0,
            "discounted_price": Decimal("0.00"),
            "remaining_margin": Decimal("0.00"),
            "min_required_margin": Decimal("0.00"),
            "reason": "Invalid or non-positive price/cost margin.",
        }

    orig_margin = price - cost
    max_breakeven = (orig_margin / price) * HUNDRED
    safe_cap_pct = int((max_breakeven * SAFE_DISCOUNT_CAP_RATIO).to_integral_value(rounding=ROUND_FLOOR))
    min_required_margin = _quantize_2(orig_margin * SAFE_MARGIN_RETENTION)

    if disc < 0 or disc >= HUNDRED:
        return {
            "valid": False,
            "margin_safe": False,
            "original_margin": _quantize_2(orig_margin),
            "max_breakeven_pct": _quantize_2(max_breakeven),
            "safe_cap_pct": safe_cap_pct,
            "discounted_price": _quantize_2(price),
            "remaining_margin": _quantize_2(orig_margin),
            "min_required_margin": min_required_margin,
            "reason": "Discount percentage must be between 0% and 99.99%.",
        }

    discounted_price = _quantize_2(price * (HUNDRED - disc) / HUNDRED)
    remaining_margin = _quantize_2(discounted_price - cost)
    margin_safe = remaining_margin >= min_required_margin and remaining_margin > Decimal("0.00")

    return {
        "valid": True,
        "margin_safe": margin_safe,
        "original_margin": _quantize_2(orig_margin),
        "max_breakeven_pct": _quantize_2(max_breakeven),
        "safe_cap_pct": safe_cap_pct,
        "discounted_price": discounted_price,
        "remaining_margin": remaining_margin,
        "min_required_margin": min_required_margin,
        "reason": (
            "Passes 25% minimum margin retention."
            if margin_safe
            else f"Exceeds margin-safe limit (retains INR {remaining_margin:.2f} < required INR {min_required_margin:.2f})."
        ),
    }


def _target_discount_rule(decline_pct: float, days_of_inventory: float) -> tuple[int, str]:
    if decline_pct >= 80.0 and days_of_inventory >= 60.0:
        return 20, "Sales decline >= 80% with >= 60 days inventory coverage (target 20%)."
    if decline_pct >= 80.0:
        return 15, "Sales decline >= 80% with < 60 days inventory coverage (target 15%)."
    if decline_pct >= 60.0:
        return 15, "Sales decline 60% to < 80% (target 15%)."
    if decline_pct >= 40.0:
        return 10, "Sales decline 40% to < 60% (target 10%)."
    return 5, "Sales decline 30% to < 40% (target 5%)."


def _compute_promo_lift_map(
    sales_df: pd.DataFrame,
    d_ts: pd.Timestamp,
    min_promo_obs: int = 5,
    min_non_promo_obs: int = 10,
) -> dict[str, dict[str, Any]]:
    """Compute descriptive historical promo vs non-promo association strictly <= D-1."""
    if sales_df.empty or "on_promo" not in sales_df.columns:
        return {}
    past = sales_df[(sales_df["date"] < d_ts) & sales_df["units_sold"].notna() & sales_df["on_promo"].notna()]
    if past.empty:
        return {}

    agg = (
        past.groupby(["sku_id", "on_promo"], observed=True)["units_sold"]
        .agg(["count", "mean"])
        .reset_index()
    )
    promo_rows = agg[agg["on_promo"] == 1].set_index("sku_id")
    non_promo_rows = agg[agg["on_promo"] == 0].set_index("sku_id")

    lift_map: dict[str, dict[str, Any]] = {}
    for sku_id in promo_rows.index.intersection(non_promo_rows.index):
        promo_count = int(promo_rows.loc[sku_id, "count"])
        non_promo_count = int(non_promo_rows.loc[sku_id, "count"])
        promo_mean = float(promo_rows.loc[sku_id, "mean"])
        non_promo_mean = float(non_promo_rows.loc[sku_id, "mean"])
        if promo_count >= min_promo_obs and non_promo_count >= min_non_promo_obs and non_promo_mean > 0:
            lift_pct = ((promo_mean - non_promo_mean) / non_promo_mean) * 100.0
            lift_map[str(sku_id)] = {
                "promo_obs": promo_count,
                "non_promo_obs": non_promo_count,
                "promo_avg": round(promo_mean, 2),
                "non_promo_avg": round(non_promo_mean, 2),
                "promo_lift_pct": round(lift_pct, 1),
                "promo_evidence_note": (
                    f"Historical association (not causal/guaranteed): promo avg {promo_mean:.2f}/d "
                    f"(n={promo_count}) vs non-promo {non_promo_mean:.2f}/d (n={non_promo_count}), {lift_pct:+.1f}%."
                ),
            }
    return lift_map


def _compute_calendar_promo_context(
    promo_calendar_df: pd.DataFrame | None,
    d_ts: pd.Timestamp,
    store_info: dict[str, str] | None,
    candidates: list[dict[str, Any]],
) -> dict[str, str]:
    """Summarize historical promotion_calendar.csv entries strictly <= D-1 as descriptive context."""
    if promo_calendar_df is None or promo_calendar_df.empty or not candidates:
        return {}

    d_minus_1 = d_ts - pd.Timedelta(days=1)
    cal = promo_calendar_df.copy()
    cal["start_dt"] = pd.to_datetime(cal["start_date"], errors="coerce").dt.normalize()
    cal["end_dt"] = pd.to_datetime(cal["end_date"], errors="coerce").dt.normalize()
    # Strict D-1 temporal guard: only promotions that started on or before D-1
    cal = cal[cal["start_dt"].notna() & (cal["start_dt"] <= d_minus_1)]
    if cal.empty:
        return {}

    # Filter by store scope if store_info is available
    s_info = store_info or {}
    if "store_scope" in cal.columns:
        def _store_matches(row: dict[str, Any]) -> bool:
            scope = str(row.get("store_scope", "all") or "all").strip().lower()
            if scope == "all":
                return True
            val = str(row.get("store_scope_value", "") or "")
            allowed = {v.strip().lower() for v in val.split("|") if v.strip()}
            store_val = str(s_info.get(scope, "") or "").strip().lower()
            return bool(store_val and store_val in allowed)

        cal = cal[[_store_matches(r) for r in cal.to_dict(orient="records")]]
        if cal.empty:
            return {}

    cal["effective_end_dt"] = cal["end_dt"].clip(upper=d_minus_1)
    rec_start = d_ts - pd.Timedelta(days=28)

    context_map: dict[str, str] = {}
    for cand in candidates:
        sku_id = str(cand["sku_id"])
        cat = str(cand.get("category", "") or "")
        sub_cat = str(cand.get("sub_category", "") or "")
        matched = cal[
            ((cal["scope_level"] == "sku") & (cal["scope_value"] == sku_id))
            | ((cal["scope_level"] == "category") & (cal["scope_value"] == cat))
            | ((cal["scope_level"] == "sub_category") & (cal["scope_value"] == sub_cat))
        ]
        if matched.empty:
            continue
        matched = matched.sort_values("start_dt", ascending=False)
        latest = matched.iloc[0]
        recent_overlap = bool((matched["effective_end_dt"] >= rec_start).any())
        recent_tag = " (overlapped recent D-28..D-1 window)" if recent_overlap else ""
        context_map[sku_id] = (
            f"Calendar history (<= D-1, descriptive only): {len(matched)} past promo(s), "
            f"latest {latest.get('promo_type', 'promo')} ({latest.get('discount_pct', 0)}% off, "
            f"ended {latest['effective_end_dt'].strftime('%Y-%m-%d')}){recent_tag}."
        )
    return context_map


def _select_offer_type(
    price: Decimal,
    cost: Decimal,
    recommended_discount_pct: int,
    on_hand_d1: float,
    days_of_inventory: float,
    decline_pct: float,
    shelf_life_class: str,
) -> tuple[str, str]:
    """Choose an explainable, margin-safe offer type without inventing bundles/expiry."""
    bogo_eval = evaluate_custom_discount(price, cost, Decimal("50"))
    b2g1_eval = evaluate_custom_discount(price, cost, Decimal("33.333"))

    if (
        bogo_eval["margin_safe"]
        and on_hand_d1 >= MIN_MULTIBUY_ON_HAND
        and days_of_inventory >= BOGO_MIN_INVENTORY_DAYS
        and decline_pct >= BOGO_MIN_DECLINE_PCT
    ):
        return (
            "Buy 1 Get 1 Free",
            "Effective 50% discount passes the 25% margin-retention check for deep overstock.",
        )

    if (
        b2g1_eval["margin_safe"]
        and on_hand_d1 >= MIN_MULTIBUY_ON_HAND
        and days_of_inventory >= B2G1_MIN_INVENTORY_DAYS
        and decline_pct >= B2G1_MIN_DECLINE_PCT
    ):
        return (
            "Buy 2 Get 1 Free",
            "Effective 33.333% discount passes the 25% margin-retention check for multi-unit slow-movers.",
        )

    if shelf_life_class in {"short", "chilled", "frozen"} or days_of_inventory >= LIMITED_PERIOD_MIN_DAYS:
        return (
            "Limited-Period Promotional Offer",
            f"Recommended {recommended_discount_pct}% limited-period offer (shelf-life context: {shelf_life_class or 'unknown'}, not an expiry date).",
        )

    return (
        "Percentage Price Discount",
        f"Margin-protected {recommended_discount_pct}% price discount.",
    )


def generate_discount_recommendations(
    sales_df: pd.DataFrame,
    sku_master: pd.DataFrame,
    audit_date: str | pd.Timestamp,
    store_id: str,
    feedback_map: dict[str, dict[str, Any]] | None = None,
    r5_alert_skus: set[str] | None = None,
    min_window_obs: int = 14,
    promo_calendar_df: pd.DataFrame | None = None,
    store_info: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Generate margin-aware slow-mover discount & offer recommendations through D-1."""
    output_cols = [
        "store_id",
        "audit_date",
        "sku_id",
        "sku_name",
        "category",
        "sub_category",
        "brand",
        "shelf_life_class",
        "hist_obs_days",
        "recent_obs_days",
        "hist_avg_sales",
        "recent_avg_sales",
        "sales_decline_pct",
        "recorded_inventory_d1",
        "estimated_days_of_inventory",
        "unit_price_inr",
        "unit_cost_inr",
        "original_unit_margin_inr",
        "max_breakeven_discount_pct",
        "margin_protected_cap_pct",
        "target_discount_pct",
        "recommended_discount_pct",
        "discounted_price_inr",
        "remaining_unit_margin_inr",
        "discount_withheld",
        "recommended_offer_type",
        "verification_status",
        "actionable",
        "manager_feedback_status",
        "manager_feedback_date",
        "promo_lift_pct",
        "promo_evidence_note",
        "explanation",
    ]
    if sales_df.empty or sku_master.empty:
        return pd.DataFrame(columns=output_cols)

    d_ts = pd.Timestamp(audit_date).normalize()
    audit_str = d_ts.strftime("%Y-%m-%d")
    d_minus_1 = d_ts - pd.Timedelta(days=1)
    hist_start = d_ts - pd.Timedelta(days=56)
    hist_end = d_ts - pd.Timedelta(days=29)
    rec_start = d_ts - pd.Timedelta(days=28)

    work = sales_df.copy()
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    if "store_id" in work.columns:
        work = work[work["store_id"] == store_id]
    # Strict D-1 temporal guard: discard any record on or after audit_date D
    work = work[work["date"] <= d_minus_1]
    if work.empty:
        return pd.DataFrame(columns=output_cols)

    hist_win = work[(work["date"] >= hist_start) & (work["date"] <= hist_end) & work["units_sold"].notna()]
    rec_win = work[(work["date"] >= rec_start) & (work["date"] <= d_minus_1) & work["units_sold"].notna()]
    d1_rows = work[(work["date"] == d_minus_1) & work["on_hand_eod"].notna()][["sku_id", "on_hand_eod"]].drop_duplicates("sku_id")

    if hist_win.empty or rec_win.empty or d1_rows.empty:
        return pd.DataFrame(columns=output_cols)

    hist_agg = (
        hist_win.groupby("sku_id", observed=True)["units_sold"]
        .agg(hist_obs_days="count", hist_avg_sales="mean")
        .reset_index()
    )
    recent_agg = (
        rec_win.groupby("sku_id", observed=True)["units_sold"]
        .agg(recent_obs_days="count", recent_avg_sales="mean")
        .reset_index()
    )

    merged = (
        d1_rows.rename(columns={"on_hand_eod": "recorded_inventory_d1"})
        .merge(hist_agg, on="sku_id", how="inner")
        .merge(recent_agg, on="sku_id", how="inner")
        .merge(sku_master.drop_duplicates("sku_id"), on="sku_id", how="left")
    )

    # Phase 2 slow-moving eligibility filter
    merged = merged[
        (merged["recorded_inventory_d1"] > 0)
        & (merged["hist_obs_days"] >= min_window_obs)
        & (merged["recent_obs_days"] >= min_window_obs)
        & (merged["hist_avg_sales"] >= MIN_HIST_AVG_SALES)
        & (merged["recent_avg_sales"] > 0)
    ].copy()
    if merged.empty:
        return pd.DataFrame(columns=output_cols)

    merged["sales_decline_pct"] = (
        (merged["hist_avg_sales"] - merged["recent_avg_sales"]) / merged["hist_avg_sales"]
    ) * 100.0
    merged["estimated_days_of_inventory"] = merged["recorded_inventory_d1"] / merged["recent_avg_sales"]

    merged = merged[
        (merged["sales_decline_pct"] >= MIN_SALES_DECLINE_PCT)
        & (merged["estimated_days_of_inventory"] >= MIN_INVENTORY_COVER_DAYS)
    ].copy()
    if merged.empty:
        return pd.DataFrame(columns=output_cols)

    feedback_lookup = feedback_map or {}
    r5_set = r5_alert_skus or set()
    promo_lift_map = _compute_promo_lift_map(work, d_ts)
    candidate_dicts = merged.to_dict(orient="records")
    calendar_ctx_map = _compute_calendar_promo_context(
        promo_calendar_df=promo_calendar_df,
        d_ts=d_ts,
        store_info=store_info,
        candidates=candidate_dicts,
    )

    records: list[dict[str, Any]] = []
    for row in candidate_dicts:
        sku_id = str(row["sku_id"])
        decline_pct = float(row["sales_decline_pct"])
        days_inv = float(row["estimated_days_of_inventory"])
        on_hand_d1 = float(row["recorded_inventory_d1"])
        shelf_life = str(row.get("shelf_life_class", "") or "")

        feedback_entry = feedback_lookup.get(sku_id, {})
        feedback_status = str(feedback_entry.get("status", "") or "")
        feedback_date = str(feedback_entry.get("audit_date", "") or "")
        is_current_audit_fb = feedback_date == audit_str

        # Verification status & R5 cross-check
        if is_current_audit_fb and feedback_status in STOCKOUT_OR_DISCREPANCY_STATUSES:
            ver_status = EXCLUDED_STOCKOUT
            actionable = False
            ver_note = f"Excluded: manager logged '{feedback_status}' on {feedback_date}."
        elif sku_id in r5_set and not (is_current_audit_fb and feedback_status == "Stock physically available"):
            ver_status = EXCLUDED_R5_ALERT
            actionable = False
            ver_note = "Excluded: active R5 phantom stock-out alert without physical availability confirmation."
        elif is_current_audit_fb and feedback_status == "Stock physically available":
            ver_status = VERIFIED_AVAILABLE
            actionable = True
            ver_note = f"Physically confirmed available by manager on {feedback_date}."
        else:
            ver_status = VERIFICATION_REQUIRED
            actionable = False
            if feedback_entry and not is_current_audit_fb:
                ver_note = (
                    f"Physical verification required: prior feedback ('{feedback_status}' from {feedback_date}) "
                    "is stale and not valid for the current audit."
                )
            else:
                ver_note = "Physical verification required before activating any promotional discount."

        # Phase 3: Margin-aware discount rules with Decimal arithmetic
        price_d = _to_decimal(row.get("unit_price_inr"))
        cost_d = _to_decimal(row.get("unit_cost_inr"))
        base_eval = evaluate_custom_discount(price_d, cost_d, Decimal("0"))

        target_pct, target_reason = _target_discount_rule(decline_pct, days_inv)
        if not base_eval["valid"]:
            discount_withheld = True
            rec_pct = 0
            disc_eval = base_eval
            offer_type = "Withheld (Invalid Price/Cost)"
            offer_reason = base_eval["reason"]
            actionable = False
        else:
            discount_withheld = False
            safe_cap = int(base_eval["safe_cap_pct"])
            rec_pct = min(target_pct, max(0, safe_cap))
            disc_eval = evaluate_custom_discount(price_d, cost_d, Decimal(rec_pct))
            # Ensure rounded discounted price still retains >= 25% of original margin
            while rec_pct > 0 and not disc_eval["margin_safe"]:
                rec_pct -= 1
                disc_eval = evaluate_custom_discount(price_d, cost_d, Decimal(rec_pct))

            if rec_pct == 0:
                discount_withheld = True
                offer_type = "Withheld (Margin Too Thin)"
                offer_reason = "No positive discount retains at least 25% of original unit gross margin."
            else:
                assert price_d is not None and cost_d is not None
                offer_type, offer_reason = _select_offer_type(
                    price=price_d,
                    cost=cost_d,
                    recommended_discount_pct=rec_pct,
                    on_hand_d1=on_hand_d1,
                    days_of_inventory=days_inv,
                    decline_pct=decline_pct,
                    shelf_life_class=shelf_life,
                )

        promo_info = promo_lift_map.get(sku_id, {})
        cal_note = calendar_ctx_map.get(sku_id, "")
        evidence_parts = []
        if promo_info:
            evidence_parts.append(promo_info["promo_evidence_note"])
        if cal_note:
            evidence_parts.append(cal_note)
        combined_evidence = (
            " ".join(evidence_parts)
            if evidence_parts
            else "Insufficient historical promotional/non-promotional observations through D-1."
        )
        explanation = f"{target_reason} {offer_reason} {ver_note}"
        if evidence_parts:
            explanation += f" {' '.join(evidence_parts)}"

        records.append(
            {
                "store_id": store_id,
                "audit_date": audit_str,
                "sku_id": sku_id,
                "sku_name": str(row.get("sku_name", "") or ""),
                "category": str(row.get("category", "") or ""),
                "sub_category": str(row.get("sub_category", "") or ""),
                "brand": str(row.get("brand", "") or ""),
                "shelf_life_class": shelf_life,
                "hist_obs_days": int(row["hist_obs_days"]),
                "recent_obs_days": int(row["recent_obs_days"]),
                "hist_avg_sales": round(float(row["hist_avg_sales"]), 2),
                "recent_avg_sales": round(float(row["recent_avg_sales"]), 2),
                "sales_decline_pct": round(decline_pct, 2),
                "recorded_inventory_d1": int(on_hand_d1),
                "estimated_days_of_inventory": round(days_inv, 1),
                "unit_price_inr": float(price_d) if price_d is not None else float("nan"),
                "unit_cost_inr": float(cost_d) if cost_d is not None else float("nan"),
                "original_unit_margin_inr": float(disc_eval["original_margin"]),
                "max_breakeven_discount_pct": float(disc_eval["max_breakeven_pct"]),
                "margin_protected_cap_pct": int(disc_eval["safe_cap_pct"]),
                "target_discount_pct": int(target_pct),
                "recommended_discount_pct": int(rec_pct),
                "discounted_price_inr": float(disc_eval["discounted_price"]),
                "remaining_unit_margin_inr": float(disc_eval["remaining_margin"]),
                "discount_withheld": bool(discount_withheld),
                "recommended_offer_type": offer_type,
                "verification_status": ver_status,
                "actionable": bool(actionable),
                "manager_feedback_status": feedback_status if feedback_status else "None",
                "manager_feedback_date": feedback_date if feedback_date else "None",
                "promo_lift_pct": promo_info.get("promo_lift_pct"),
                "promo_evidence_note": combined_evidence,
                "explanation": explanation,
            }
        )

    out = pd.DataFrame(records, columns=output_cols)
    out = out.sort_values(
        ["actionable", "sales_decline_pct", "estimated_days_of_inventory", "sku_id"],
        ascending=[False, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return out
