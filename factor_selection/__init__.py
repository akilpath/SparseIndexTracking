"""Corielli & Marcellino (2006) factor-based stock selection package."""

from .selector import (
    FactorSelectionResult,
    ShortfallMode,
    StandardizeMode,
    estimate_pca_factors,
    select_stocks,
)

__all__ = [
    "FactorSelectionResult",
    "ShortfallMode",
    "StandardizeMode",
    "estimate_pca_factors",
    "select_stocks",
]
