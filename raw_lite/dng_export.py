"""
raw_lite.dng_export — Export 32-bit float scene-linear RGB to:
  1. Lightroom-compatible 32-bit float Linear TIFF (`raw_lite.tif`)
  2. Lightroom- and LibRaw-compatible 32-bit float Linear DNG (`raw_lite.dng`)
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np
import tifffile

logger = logging.getLogger(__name__)

# Standard CIE XYZ (D65) -> Linear sRGB matrix (row-major 3x3)
XYZ_D65_TO_LINEAR_SRGB: tuple[float, ...] = (
    3.2404542, -1.5371385, -0.4985314,
    -0.9692660, 1.8760108, 0.0415560,
    0.0556434, -0.2040259, 1.0572252,
)


def _float_to_srational(val: float, denom: int = 10000) -> tuple[int, int]:
    frac = Fraction(val).limit_denominator(denom)
    return (int(frac.numerator), int(frac.denominator))


def _float_to_rational(val: float, denom: int = 10000) -> tuple[int, int]:
    frac = Fraction(max(val, 0.0)).limit_denominator(denom)
    return (int(frac.numerator), int(frac.denominator))


def _sanitize_linear_rgb(linear_rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(linear_rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=16.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def export_linear_tiff(
    linear_rgb: np.ndarray,
    output_path: Path,
    software: str = "RAW-Lite NB3",
) -> Path:
    """Export uncompressed 32-bit IEEE float32 Linear sRGB TIFF."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = _sanitize_linear_rgb(linear_rgb)

    tifffile.imwrite(
        str(output_path),
        arr,
        photometric="rgb",
        planarconfig="contig",
        compression=None,
        software=software,
        description="Linear sRGB 32-bit float HDR (RAW-Lite NB3)",
        metadata=None,
    )
    logger.info("Wrote 32-bit float Linear TIFF: %s (shape=%s, peak=%.3f)", output_path, arr.shape, float(arr.max()))
    return output_path


def export_linear_dng(
    linear_rgb: np.ndarray,
    output_path: Path,
    baseline_exposure: float = 0.0,
    camera_model: str = "RAW-Lite NB3",
    use_exiftool: bool = True,
) -> Path:
    """Export a Lightroom- and LibRaw-compatible 32-bit float Linear DNG (DNG 1.4)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arr = _sanitize_linear_rgb(linear_rgb)
    h, w, _ = arr.shape

    color_matrix_flat: list[int] = []
    for val in XYZ_D65_TO_LINEAR_SRGB:
        n, d = _float_to_srational(val, denom=10000)
        color_matrix_flat.extend([n, d])

    as_shot_neutral_flat: list[int] = []
    for val in (1.0, 1.0, 1.0):
        n, d = _float_to_rational(val, denom=10000)
        as_shot_neutral_flat.extend([n, d])

    be_n, be_d = _float_to_srational(baseline_exposure, denom=1000)

    extratags = [
        (254, "I", 1, 0, False),
        (271, "s", 0, "RAW-Lite", False),
        (272, "s", 0, camera_model, False),
        (274, "H", 1, 1, False),
        (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 4, 0, 0), False),
        (50708, "s", 0, camera_model, False),
        (50714, "H", 3, (0, 0, 0), False),
        (50717, "I", 3, (1, 1, 1), False),
        (50718, "2I", 2, (1, 1, 1, 1), False),
        (50719, "I", 2, (0, 0), False),
        (50720, "I", 2, (w, h), False),
        (50721, "2i", 9, tuple(color_matrix_flat), False),
        (50728, "2I", 3, tuple(as_shot_neutral_flat), False),
        (50730, "2i", 1, (be_n, be_d), False),
        (50778, "H", 1, 21, False),
        (50829, "I", 4, (0, 0, h, w), False),
        (50879, "H", 1, 0, False),
    ]

    photometric_val = getattr(tifffile.PHOTOMETRIC, "LINEARRAW", 34892)

    tifffile.imwrite(
        str(output_path),
        arr,
        photometric=photometric_val,
        planarconfig="contig",
        compression=None,
        software="RAW-Lite NB3",
        extratags=extratags,
        metadata=None,
    )

    if use_exiftool and shutil.which("exiftool"):
        proc = subprocess.run(
            ["exiftool", "-s", "-DNGVersion", "-PhotometricInterpretation", "-SampleFormat", "-BitsPerSample", str(output_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            logger.info("exiftool DNG verification:\n%s", proc.stdout.strip())
        else:
            logger.warning("exiftool check returned %d: %s", proc.returncode, proc.stderr.strip())

    logger.info("Wrote 32-bit float Linear DNG: %s (shape=%s, peak=%.3f)", output_path, arr.shape, float(arr.max()))
    return output_path
