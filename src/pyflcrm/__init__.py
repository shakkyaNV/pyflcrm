"""Functional linear Cox regression in Python."""

from .cox import ConvergenceWarning, CoxPH
from .fpca import FPCA, local_linear_smooth, trapezoid_weights
from .model import FLCRM, ScoreTest, score_test
from .persistence import Grid, persistence_surface
from .validation import concordance_index, cross_val_risk, logrank_test

__version__ = "0.1.0"

__all__ = [
    "FLCRM",
    "FPCA",
    "ConvergenceWarning",
    "CoxPH",
    "Grid",
    "ScoreTest",
    "concordance_index",
    "cross_val_risk",
    "local_linear_smooth",
    "logrank_test",
    "persistence_surface",
    "score_test",
    "trapezoid_weights",
]
