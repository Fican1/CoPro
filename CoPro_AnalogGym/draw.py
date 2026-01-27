"""Deprecated plotting utilities.

This repository is prepared as a CoPro-only open-source release.
All plotting helpers and baseline-specific visualization code have been removed.

If you need plotting, implement it outside the training loop and keep it separate
from the core algorithm.
"""

from __future__ import annotations

from typing import Any, Dict


def log_step(*args: Any, **kwargs: Any) -> Dict[str, Any]:
    return {}


def plot_progress(*args: Any, **kwargs: Any):
    return None
