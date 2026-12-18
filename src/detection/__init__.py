"""Phantom stock-out detection and statistical streak scoring package."""

from src.detection.detector import compute_streak_score, detect_phantom_stockouts

__all__ = ["compute_streak_score", "detect_phantom_stockouts"]
