"""Reproducible manual-review preprocessing of compatible EEG XDF recordings."""

import os
import tempfile
from pathlib import Path

# MNE enables cached Numba functions during import. A dedicated writable cache
# keeps the package usable when site-packages is read-only (containers, shared
# installations, and restricted execution environments).
os.environ.setdefault(
    "NUMBA_CACHE_DIR",
    str(Path(tempfile.gettempdir()) / "eeg_preprocessing_numba_cache"),
)

from .config import PIPELINE_VERSION

__all__ = ["PIPELINE_VERSION"]
