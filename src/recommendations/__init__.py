"""Smart Discount & Offer Recommendation Engine for physically available slow-movers."""

from src.recommendations.discount_engine import (
    evaluate_custom_discount,
    generate_discount_recommendations,
    load_store_sales_slice,
)

__all__ = [
    "evaluate_custom_discount",
    "generate_discount_recommendations",
    "load_store_sales_slice",
]
