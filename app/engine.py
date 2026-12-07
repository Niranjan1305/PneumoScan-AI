"""Backwards-compatible re-export of PneumoScanEngine from app.backend.engine."""

from pathlib import Path
import sys

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
  sys.path.insert(0, _PROJECT_ROOT)

from app.backend.engine import (  # noqa: E402, F401
    DISCLAIMER_CORE,
    FULL_DISCLAIMER,
    LUNG_ZONE_NAMES,
    PneumoScanEngine,
    classify_confidence_tier,
    compute_lung_zone_activations,
    parse_dicom_age_years,
)

__all__ = [
    "DISCLAIMER_CORE",
    "FULL_DISCLAIMER",
    "LUNG_ZONE_NAMES",
    "PneumoScanEngine",
    "classify_confidence_tier",
    "compute_lung_zone_activations",
    "parse_dicom_age_years",
]
