"""Core CoPro implementation used by CoPro_AnalogGym.

This package intentionally exposes only the CoPro algorithm and its lightweight data structures.
"""

from .trajectory import Trajectory
from .copro import CoPro, CoProConfig

__all__ = [
    "Trajectory",
    "CoPro",
    "CoProConfig",
]
