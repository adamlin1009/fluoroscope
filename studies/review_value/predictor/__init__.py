"""Frozen review-value learner. Scoring requires only NumPy, SciPy and fitted parameters."""

from .runtime import AXES, predict

__all__ = ["AXES", "predict"]
