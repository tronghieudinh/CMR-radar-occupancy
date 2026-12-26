"""Constant-miss-rate thresholding for radar occupancy grids.

Public API (see README):
    MissRateController       fit a threshold with E[P_M] <= alpha (frame- or block-level), apply it as a mask
    shift_ratio, shift_bound diagnostic and bound of Proposition 3
    required_units           data requirement (frames, blocks or driving days) for a target alpha
    path_loss                reachable-miss indicator of Proposition 4 (planner-independent collision bound)
    build_calibrator         calibrators of the paper (all fitted on validation frames)
"""
from .core.calibrators import build as build_calibrator  # noqa: F401
from .core.threshold import MissRateController  # noqa: F401
from .core.validity import path_loss, required_units, shift_bound, shift_ratio  # noqa: F401

__version__ = "2.0"
