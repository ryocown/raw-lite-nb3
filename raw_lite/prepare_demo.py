"""
raw_lite.prepare_demo — Pack a user's public-safe JPEG + 32-bit float RAW-Lite TIFF
(and optional camera RAW) into web-friendly log-encoded uint16 binary assets +
`demo_manifest.json` for the interactive GitHub Pages darkroom in `docs/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rawpy
import tifffile
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

DEFAULT_MIN_EV = -12.0
DEFAULT_MAX_EV = 4.0


def encode_uint16_log_bin(
    linear_rgb: np.ndarray,
    out_path: Path,
    min_ev: float = DEFAULT_MIN_EV,
    max_ev: float = DEFAULT_MAX_EV,
) -> dict[str, Any]:
    """
    Encode float32 scene-linear RGB (H, W, 3) into a little-endian uint16
    log2-encoded binary file matching docs/app.js (`uint16_log_bin` format):
        eps = 2**min_ev
        norm = (log2(max(x, 0) + eps) - min_ev) / (max_ev - min_ev)
        u16 = round(clip(norm, 0, 1) * 65535)
    """
    arr = np.maximum(np.nan_to_num(linear_rgb.astype(np.float32), nan=0.0, posinf=16.0, neginf=0.0), 0.0)
    eps = 2.0 ** min_ev
    norm = (np.log2(arr + eps) - min_ev) / (max_ev - min_ev)
    u16 = np.round(np.clip(norm, 0.0, 1.0) * 65535.0).astype("<u2")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    u16.tofile(str(out_path))
    h, w, c = arr.shape
    return {
        "format": "uint16_log_bin",
        "url": f"assets/{out_path.name}",
        "width": int(w),
        "height": int(h),
        "channels": int(c),
        "min_ev": float(min_ev),
        "max_ev": float(max_ev),
    }


def _resize_to_max_edge(img: np.ndarray, max_edge: int) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = img.shape[:2]
    scale = min(1.0, float(max_edge) / max(h, w, 1))
    tw = max(1, int(round(w * scale)))
    th = max(1, int(round(h * scale)))
    if (th, tw) != (h, w):
        img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    return img, (tw, th)


def _decode_raw_linear(raw_path: Path, target_size: tuple[int, int]) -> np.ndarray:
    """Decode a camera RAW file via rawpy into scene-linear float32 RGB matched to target_size (W, H)."""
    with rawpy.imread(str(raw_path)) as raw:
        rgb16 = raw.postprocess(
            output_bps=16,
            gamma=(1, 1),
            no_auto_bright=True,
            use_camera_wb=True,
            highlight_mode=getattr(rawpy.HighlightMode, "Unclip", rawpy.HighlightMode.Ignore),
        )
    lin = rgb16.astype(np.float32) / 65535.0
    tw, th = target_size
    if (lin.shape[1], lin.shape[0]) != (tw, th):
        lin = cv2.resize(lin, (tw, th), interpolation=cv2.INTER_AREA)
    return lin.astype(np.float32)


def prepare_demo_bundle(
    jpeg_path: Path,
    raw_lite_path: Path,
    out_dir: Path = Path("docs"),
    raw_path: Path | None = None,
    max_edge: int = 1200,
    title: str = "Custom Photo (RAW-Lite NB3)",
    subtitle: str = "Edited 8-bit JPEG vs. NB3 32-bit Float RAW-Lite",
    metrics_path: Path | None = None,
) -> Path:
    """
    Generate `docs/assets/*` and `docs/demo_manifest.json` from a user's
    public-safe JPEG + `raw_lite.tif` (+ optional camera RAW).
    Returns path to written `demo_manifest.json`.
    """
    jpeg_path = Path(jpeg_path)
    raw_lite_path = Path(raw_lite_path)
    out_dir = Path(out_dir)
    assets_dir = out_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(jpeg_path) as im:
        jpeg_rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    jpeg_resized, (tw, th) = _resize_to_max_edge(jpeg_rgb, max_edge)
    jpeg_out = assets_dir / "input_jpeg.jpg"
    Image.fromarray(jpeg_resized).save(jpeg_out, format="JPEG", quality=92, subsampling=0)
    logger.info("Saved demo JPEG: %s (%dx%d)", jpeg_out, tw, th)

    rl_arr = tifffile.imread(str(raw_lite_path)).astype(np.float32)
    if rl_arr.shape[:2] != (th, tw):
        rl_arr = cv2.resize(rl_arr, (tw, th), interpolation=cv2.INTER_AREA)
    rl_meta = encode_uint16_log_bin(rl_arr, assets_dir / "raw_lite.bin")
    logger.info("Saved demo RAW-Lite binary: %s (peak=%.3f)", assets_dir / "raw_lite.bin", float(rl_arr.max()))

    true_raw_meta = None
    if raw_path is not None and Path(raw_path).exists():
        raw_lin = _decode_raw_linear(Path(raw_path), (tw, th))
        mid_mask = (jpeg_resized.max(axis=-1) < 235) & (jpeg_resized.min(axis=-1) > 20)
        if np.any(mid_mask):
            scale = float(np.median(rl_arr[mid_mask]) / max(float(np.median(raw_lin[mid_mask])), 1e-5))
            raw_lin = (raw_lin * scale).astype(np.float32)
        true_raw_meta = encode_uint16_log_bin(raw_lin, assets_dir / "true_raw.bin")
        logger.info("Saved demo True RAW binary: %s (peak=%.3f)", assets_dir / "true_raw.bin", float(raw_lin.max()))

    metrics_obj = None
    if metrics_path is not None and Path(metrics_path).exists():
        metrics_obj = json.loads(Path(metrics_path).read_text(encoding="utf-8"))

    manifest = {
        "version": 1,
        "mode": "custom",
        "title": title,
        "subtitle": subtitle,
        "assets": {
            "jpeg": f"assets/{jpeg_out.name}",
            "raw_lite": rl_meta,
            "true_raw": true_raw_meta,
        },
        "metrics": metrics_obj,
    }
    manifest_path = out_dir / "demo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote demo manifest: %s", manifest_path)
    return manifest_path
