"""
raw_lite.benchmark — Quantitative and visual verification benchmark comparing:
  (a) 8-bit input JPEG
  (b) Reconstructed 32-bit float Linear TIFF / Linear DNG
  (c) Optional ground-truth camera RAW (decoded via rawpy in linear float)
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rawpy
import tifffile
from PIL import Image, ImageOps

from raw_lite.align_fuse import linear_to_srgb, srgb_to_linear

logger = logging.getLogger(__name__)


def _srgb_to_lab(srgb: np.ndarray) -> np.ndarray:
    lin = srgb_to_linear(np.clip(srgb, 0.0, 1.0))
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    x, y, z = X / 0.95047, Y / 1.00000, Z / 1.08883
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0

    def f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(x), f(y), f(z)
    return np.stack([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], axis=-1).astype(np.float32)


def _psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    diff = (a.astype(np.float64) - b.astype(np.float64)) ** 2
    mse = float(np.mean(diff[mask])) if (mask is not None and np.any(mask)) else float(np.mean(diff))
    return 99.0 if mse <= 1e-12 else float(10.0 * math.log10(1.0 / mse))


def _delta_e(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    de = np.sqrt(np.sum((_srgb_to_lab(a) - _srgb_to_lab(b)) ** 2, axis=-1))
    return float(np.mean(de[mask])) if (mask is not None and np.any(mask)) else float(np.mean(de))


def _wb_gains(kelvin_shift: float) -> np.ndarray:
    """Approximate linear RGB multipliers for a +/-2000K white balance shift."""
    t = kelvin_shift / 2000.0
    r = float(np.exp(0.22 * t))
    b = float(np.exp(-0.28 * t))
    return np.array([r, 1.0, b], dtype=np.float32)


def _measure_effective_bits(linear_rgb: np.ndarray, patch_slice: tuple[slice, slice]) -> dict[str, float]:
    """Apply a 6.25x contrast stretch on a smooth patch and measure unique levels & empty-bin banding."""
    srgb = linear_to_srgb(linear_rgb[patch_slice])
    med = float(np.median(srgb))
    stretched = np.clip((srgb - med) * 6.25 + 0.5, 0.0, 1.0)
    u12 = np.round(stretched * 4095.0).astype(np.int32)
    unique_per_ch = [len(np.unique(u12[..., c])) for c in range(3)]
    eff_bits = float(np.mean([math.log2(max(u, 1)) for u in unique_per_ch]))

    u8 = np.round(stretched * 255.0).astype(np.int32)
    empty_fracs = []
    for c in range(3):
        vals = u8[..., c].ravel()
        lo, hi = int(vals.min()), int(vals.max())
        if hi > lo + 4:
            hist = np.bincount(vals, minlength=256)[lo : hi + 1]
            empty_fracs.append(float((hist == 0).mean()))
    empty_pct = float(np.mean(empty_fracs) * 100.0) if empty_fracs else 0.0
    return {"effective_bits_per_channel": round(eff_bits, 2), "empty_bin_banding_pct": round(empty_pct, 1)}


def _find_smooth_patch(anchor_u8: np.ndarray, patch_size: int = 160) -> tuple[slice, slice]:
    h, w = anchor_u8.shape[:2]
    gray = cv2.cvtColor(anchor_u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    best_score = float("inf")
    best_yx = (0, 0)
    step = max(32, patch_size // 2)
    for y in range(0, max(1, h - patch_size), step):
        for x in range(0, max(1, w - patch_size), step):
            g = gray[y : y + patch_size, x : x + patch_size]
            if g.mean() < 35 or g.mean() > 225 or g.std() < 1.5:
                continue
            score = float(grad[y : y + patch_size, x : x + patch_size].mean())
            if score < best_score:
                best_score = score
                best_yx = (y, x)
    y0, x0 = best_yx
    return slice(y0, min(h, y0 + patch_size)), slice(x0, min(w, x0 + patch_size))


def check_dng_validity(dng_path: Path) -> dict[str, Any]:
    """Verify Linear DNG structural validity using tifffile, rawpy, and optional exiftool."""
    report: dict[str, Any] = {"path": str(dng_path), "exists": dng_path.exists(), "pass": False}
    if not dng_path.exists():
        return report

    arr = tifffile.imread(str(dng_path))
    report["shape"] = list(arr.shape)
    report["dtype"] = str(arr.dtype)
    report["has_nan_or_inf"] = bool(np.isnan(arr).any() or np.isinf(arr).any())
    report["peak_radiance"] = round(float(arr.max()), 4)
    report["hdr_pct_above_1"] = round(float((arr.max(axis=-1) > 1.0).mean() * 100.0), 2)

    try:
        with rawpy.imread(str(dng_path)) as raw:
            rgb = raw.postprocess(output_bps=16, no_auto_bright=True, gamma=(1, 1))
            report["rawpy_ok"] = True
            report["rawpy_type"] = str(raw.raw_type)
            report["rawpy_shape"] = list(rgb.shape)
    except Exception as exc:
        report["rawpy_ok"] = False
        report["rawpy_error"] = str(exc)

    if shutil.which("exiftool"):
        proc = subprocess.run(
            ["exiftool", "-j", "-DNGVersion", "-PhotometricInterpretation", "-SampleFormat", "-BitsPerSample", str(dng_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            try:
                report["exiftool"] = json.loads(proc.stdout)[0]
            except Exception:
                pass

    report["pass"] = (
        arr.dtype == np.float32
        and not report["has_nan_or_inf"]
        and bool(report.get("rawpy_ok", False))
    )
    return report


def run_benchmark(
    jpeg_path: Path,
    raw_lite_path: Path,
    out_dir: Path,
    dng_path: Path | None = None,
    raw_path: Path | None = None,
) -> dict[str, Any]:
    """Run quantitative + visual benchmark and save `metrics.json` and `comparison.png`."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(jpeg_path) as im:
        jpeg_u8 = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)
    jpeg_lin = srgb_to_linear(jpeg_u8.astype(np.float32) / 255.0)
    rl_lin = tifffile.imread(str(raw_lite_path)).astype(np.float32)

    h, w = jpeg_u8.shape[:2]
    if rl_lin.shape[:2] != (h, w):
        rl_lin = cv2.resize(rl_lin, (w, h), interpolation=cv2.INTER_AREA)

    patch = _find_smooth_patch(jpeg_u8)
    bit_depth = {
        "jpeg": _measure_effective_bits(jpeg_lin, patch),
        "raw_lite": _measure_effective_bits(rl_lin, patch),
    }

    report: dict[str, Any] = {
        "image_shape": [h, w, 3],
        "hdr_stats": {
            "peak_radiance": round(float(rl_lin.max()), 4),
            "hdr_pct_above_1": round(float((rl_lin.max(axis=-1) > 1.0).mean() * 100.0), 2),
        },
        "effective_bit_depth": bit_depth,
    }

    if dng_path is not None:
        report["dng_check"] = check_dng_validity(Path(dng_path))

    # Optional comparison against ground-truth camera RAW
    raw_lin = None
    if raw_path is not None and Path(raw_path).exists():
        with rawpy.imread(str(raw_path)) as raw:
            rgb16 = raw.postprocess(
                output_bps=16,
                gamma=(1, 1),
                no_auto_bright=True,
                use_camera_wb=True,
                highlight_mode=getattr(rawpy.HighlightMode, "Unclip", rawpy.HighlightMode.Ignore),
            )
        raw_lin = rgb16.astype(np.float32) / 65535.0
        if raw_lin.shape[:2] != (h, w):
            raw_lin = cv2.resize(raw_lin, (w, h), interpolation=cv2.INTER_AREA)
        # Scale RAW median midtone luminance to match RAW-Lite for fair exposure comparison
        mid_mask = (jpeg_u8.max(axis=-1) < 235) & (jpeg_u8.min(axis=-1) > 20)
        if np.any(mid_mask):
            scale = float(np.median(rl_lin[mid_mask]) / max(float(np.median(raw_lin[mid_mask])), 1e-5))
            raw_lin = raw_lin * scale

        bit_depth["true_raw"] = _measure_effective_bits(raw_lin, patch)

        hi_mask = jpeg_u8.max(axis=-1) >= 240
        lo_mask = jpeg_u8.min(axis=-1) <= 15

        def _eval_edit(fn, mask=None) -> dict[str, Any]:
            ref = linear_to_srgb(fn(raw_lin))
            j_e = linear_to_srgb(fn(jpeg_lin))
            r_e = linear_to_srgb(fn(rl_lin))
            return {
                "jpeg": {"psnr": round(_psnr(j_e, ref, mask), 2), "delta_e": round(_delta_e(j_e, ref, mask), 2)},
                "raw_lite": {"psnr": round(_psnr(r_e, ref, mask), 2), "delta_e": round(_delta_e(r_e, ref, mask), 2)},
            }

        report["vs_true_raw"] = {
            "baseline_0ev": _eval_edit(lambda x: x),
            "highlight_minus_2_5ev": _eval_edit(lambda x: x * (2.0 ** -2.5), hi_mask if np.any(hi_mask) else None),
            "shadow_plus_2_5ev": _eval_edit(lambda x: x * (2.0 ** 2.5), lo_mask if np.any(lo_mask) else None),
            "wb_plus_2000k": _eval_edit(lambda x: x * _wb_gains(+2000.0)),
            "wb_minus_2000k": _eval_edit(lambda x: x * _wb_gains(-2000.0)),
        }

    # Save visual comparison strip (0 EV, -2.5 EV, +2.5 EV)
    tw = min(480, w)
    th = max(1, int(round(tw * h / max(w, 1))))
    sources = [("8-bit JPEG", jpeg_lin), ("NB3 RAW-Lite", rl_lin)]
    if raw_lin is not None:
        sources.append(("True RAW", raw_lin))

    rows = []
    for label, gain in [("0 EV", 1.0), ("-2.5 EV Highlights", 2.0 ** -2.5), ("+2.5 EV Shadows", 2.0 ** 2.5)]:
        cols = []
        for s_name, s_lin in sources:
            disp = (linear_to_srgb(s_lin * gain) * 255.0).clip(0, 255).astype(np.uint8)
            tile = cv2.resize(disp, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"{s_name} | {label}", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cols.append(tile)
        rows.append(np.concatenate(cols, axis=1))
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "comparison.png")

    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved benchmark report to %s", out_dir)
    return report
