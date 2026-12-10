"""
RAW-Lite NB3 — Reconstruct Lightroom-ready 32-bit float Linear DNGs from 8-bit JPEGs
using Nano Banana 3 exposure bracketing, DIS optical flow, and empirical curve calibration.
"""

__version__ = "0.1.0"

from raw_lite.align_fuse import (
    BracketInfo,
    CalibratedBracket,
    FusionResult,
    align_bracket_dis,
    fuse_brackets,
    linear_to_srgb,
    load_brackets_from_manifest,
    load_deedited_anchor_path,
    load_rgb_u8,
    srgb_to_linear,
)
from raw_lite.dng_export import export_linear_dng, export_linear_tiff

__all__ = [
    "__version__",
    "BracketInfo",
    "CalibratedBracket",
    "FusionResult",
    "align_bracket_dis",
    "fuse_brackets",
    "linear_to_srgb",
    "srgb_to_linear",
    "load_brackets_from_manifest",
    "load_deedited_anchor_path",
    "load_rgb_u8",
    "export_linear_dng",
    "export_linear_tiff",
]
