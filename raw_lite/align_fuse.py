"""
raw_lite.align_fuse — Sub-pixel alignment (DIS optical flow with clipped-region
damping), empirical per-channel transfer-curve calibration, and 32-bit float
scene-linear HDR exposure fusion.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.interpolate import PchipInterpolator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Color & math helpers
# ---------------------------------------------------------------------------

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Exact sRGB EOTF: [0, 1] sRGB -> [0, 1] linear RGB (float32)."""
    x = np.clip(x.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """Exact sRGB OETF: [0, 1] linear RGB -> [0, 1] sRGB (float32)."""
    x = np.clip(x.astype(np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055).astype(
        np.float32
    )


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Hermite smoothstep from edge0 to edge1."""
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _match_histogram_uint8(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Match single-channel uint8 image `src` CDF to `ref` CDF."""
    src_hist = np.bincount(src.ravel(), minlength=256).astype(np.float64)
    ref_hist = np.bincount(ref.ravel(), minlength=256).astype(np.float64)
    src_cdf = np.cumsum(src_hist) / max(src_hist.sum(), 1.0)
    ref_cdf = np.cumsum(ref_hist) / max(ref_hist.sum(), 1.0)
    lut = np.interp(src_cdf, ref_cdf, np.arange(256)).astype(np.uint8)
    return lut[src]


def _exposure_match_gray_u8(bracket_rgb: np.ndarray, anchor_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Bring bracket luminance onto the anchor's exposure scale using a robust
    scalar gain estimated strictly on mutually-unclipped pixels, then apply
    gentle CLAHE to both so DIS optical flow sees consistent local contrast
    without global CDF shift artifacts.
    """
    a_gray_u8 = cv2.cvtColor(anchor_rgb, cv2.COLOR_RGB2GRAY)
    b_gray_u8 = cv2.cvtColor(bracket_rgb, cv2.COLOR_RGB2GRAY)

    a_lin = srgb_to_linear(a_gray_u8.astype(np.float32) / 255.0)
    b_lin = srgb_to_linear(b_gray_u8.astype(np.float32) / 255.0)

    overlap = (a_gray_u8 >= 20) & (a_gray_u8 <= 235) & (b_gray_u8 >= 20) & (b_gray_u8 <= 235)
    if int(overlap.sum()) >= 200:
        gain = float(np.median(a_lin[overlap] / np.maximum(b_lin[overlap], 1e-5)))
        gain = float(np.clip(gain, 1.0 / 64.0, 64.0))
        b_matched_u8 = np.clip(np.round(linear_to_srgb(b_lin * gain) * 255.0), 0, 255).astype(np.uint8)
    else:
        b_matched_u8 = _match_histogram_uint8(b_gray_u8, a_gray_u8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(a_gray_u8), clahe.apply(b_matched_u8)


# ---------------------------------------------------------------------------
# Data structures & manifest loading
# ---------------------------------------------------------------------------

@dataclass
class BracketInfo:
    path: Path
    prompt_ev: float
    label: str


@dataclass
class CalibratedBracket:
    info: BracketInfo
    aligned_rgb_u8f: np.ndarray
    linear_rgb: np.ndarray
    measured_ev: float
    measured_ev_rgb: tuple[float, float, float]
    flow_mag: np.ndarray
    warp_residual: np.ndarray
    mean_flow_px: float
    p95_flow_px: float
    mean_residual: float
    n_calib_pixels: int


@dataclass
class FusionResult:
    linear_rgb: np.ndarray
    anchor_linear: np.ndarray
    brackets: list[CalibratedBracket]
    peak_radiance: float
    p999_radiance: float
    hdr_fraction: float
    anchor_weight_map: np.ndarray
    neg_ev_weight_map: np.ndarray
    pos_ev_weight_map: np.ndarray


def _parse_ev_value(val: Any, fallback_name: str = "") -> float | None:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        m = re.search(r"([+-]?\d+(?:\.\d+)?)", val)
        if m:
            return float(m.group(1))
    if fallback_name:
        m = re.search(r"(?:ev[_\-]?|bracket[_\-]?)([+-]?\d+(?:\.\d+)?)", fallback_name, re.IGNORECASE)
        if m:
            return float(m.group(1))
        m2 = re.search(r"([+-]\d+(?:\.\d+)?)", fallback_name)
        if m2:
            return float(m2.group(1))
    return None


def _resolve_bracket_path(raw_path: str, manifest_path: Path, project_root: Path | None = None) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    bases = [manifest_path.parent]
    if project_root is not None:
        bases.append(project_root)
    bases.append(Path.cwd())
    for base in bases:
        candidate = base / p
        if candidate.exists():
            return candidate
    return manifest_path.parent / p.name


def load_brackets_from_manifest(
    manifest_path: Path,
    project_root: Path | None = None,
) -> list[BracketInfo]:
    """Load exposure bracket paths & prompt EVs from manifest.json."""
    manifest_path = Path(manifest_path)
    brackets: list[BracketInfo] = []

    if manifest_path.exists():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries: list[Any] = []
        if isinstance(data, list):
            entries = data
        elif isinstance(data, dict):
            for key in ("brackets", "exposure_brackets", "files", "images", "items", "outputs"):
                if key in data and isinstance(data[key], list):
                    entries = data[key]
                    break
                if key in data and isinstance(data[key], dict):
                    for k, v in data[key].items():
                        if isinstance(v, str):
                            entries.append({"label": k, "path": v, "ev": _parse_ev_value(k, v)})
                        elif isinstance(v, dict):
                            entry = dict(v)
                            entry.setdefault("label", k)
                            entries.append(entry)
                    break

        for idx, item in enumerate(entries):
            if isinstance(item, str):
                p = _resolve_bracket_path(item, manifest_path, project_root)
                ev = _parse_ev_value(None, p.stem)
                if any(skip in p.stem.lower() for skip in ("depth", "sprite", "grid")):
                    continue
                if p.exists() and ev is not None:
                    brackets.append(BracketInfo(path=p, prompt_ev=ev, label=p.stem))
                continue

            if not isinstance(item, dict):
                continue

            kind = str(item.get("type", item.get("kind", item.get("role", "")))).lower()
            label = str(item.get("label", item.get("name", f"bracket_{idx}")))
            raw_path = item.get("path") or item.get("file") or item.get("filename") or item.get("output_path")
            if not raw_path:
                continue
            if "depth" in kind or "depth" in label.lower() or "depth" in str(raw_path).lower():
                continue
            if "sprite" in kind or "sheet" in kind:
                continue

            p = _resolve_bracket_path(str(raw_path), manifest_path, project_root)
            ev = None
            for ev_key in ("ev", "ev_target", "ev_offset", "target_ev", "exposure_ev", "exposure", "stops"):
                if ev_key in item and item[ev_key] is not None:
                    ev = _parse_ev_value(item[ev_key], label)
                    if ev is not None:
                        break
            if ev is None:
                ev = _parse_ev_value(label, p.stem)
            if ev is None:
                ev = 0.0

            if p.exists():
                brackets.append(BracketInfo(path=p, prompt_ev=ev, label=label))
            else:
                logger.warning("Bracket path listed in manifest not found: %s", p)

    if not brackets and manifest_path.parent.exists():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            for p in sorted(manifest_path.parent.glob(ext)):
                low = p.stem.lower()
                if any(skip in low for skip in ("depth", "sprite", "sheet", "grid", "anchor", "input", "deedit")):
                    continue
                ev = _parse_ev_value(None, p.stem)
                if ev is not None:
                    brackets.append(BracketInfo(path=p, prompt_ev=ev, label=p.stem))

    brackets.sort(key=lambda b: b.prompt_ev)
    return brackets


def load_deedited_anchor_path(
    manifest_path: Path,
    project_root: Path | None = None,
) -> Path | None:
    """Return path to de-edited 0 EV anchor if specified in manifest.json."""
    manifest_path = Path(manifest_path)
    if not manifest_path.exists():
        return None
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("deedited_anchor"), dict):
        raw_p = data["deedited_anchor"].get("path")
        if raw_p:
            p = _resolve_bracket_path(str(raw_p), manifest_path, project_root)
            if p.exists():
                return p
    return None


def load_rgb_u8(path: Path) -> np.ndarray:
    """Load an image as uint8 RGB (H, W, 3), respecting EXIF orientation."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Sub-pixel alignment via OpenCV DIS Optical Flow
# ---------------------------------------------------------------------------

def align_bracket_dis(
    anchor_rgb: np.ndarray,
    bracket_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Resize bracket to anchor dimensions and sub-pixel align it onto the anchor
    using OpenCV DIS optical flow on exposure-matched grayscale images, with
    clipped-region flow damping to prevent sky/shadow drift.
    """
    h, w = anchor_rgb.shape[:2]
    bh, bw = bracket_rgb.shape[:2]

    if (bh, bw) != (h, w):
        interp = cv2.INTER_AREA if (bh > h or bw > w) else cv2.INTER_LANCZOS4
        bracket_resized = cv2.resize(bracket_rgb, (w, h), interpolation=interp)
    else:
        bracket_resized = bracket_rgb

    anchor_norm, bracket_norm = _exposure_match_gray_u8(bracket_resized, anchor_rgb)

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setGradientDescentIterations(25)
    dis.setVariationalRefinementIterations(5)
    dis.setVariationalRefinementAlpha(20.0)
    dis.setVariationalRefinementDelta(5.0)
    dis.setVariationalRefinementGamma(10.0)

    flow = dis.calc(anchor_norm, bracket_norm, None)

    a_gray = cv2.cvtColor(anchor_rgb, cv2.COLOR_RGB2GRAY)
    b_gray = cv2.cvtColor(bracket_resized, cv2.COLOR_RGB2GRAY)
    valid_flow = (a_gray >= 12) & (a_gray <= 238) & (b_gray >= 12) & (b_gray <= 238)
    if int(valid_flow.sum()) >= 500:
        med_dx = float(np.median(flow[..., 0][valid_flow]))
        med_dy = float(np.median(flow[..., 1][valid_flow]))
    else:
        med_dx, med_dy = 0.0, 0.0

    valid_soft = cv2.GaussianBlur(valid_flow.astype(np.float32), (0, 0), sigmaX=7.0)
    flow[..., 0] = valid_soft * flow[..., 0] + (1.0 - valid_soft) * med_dx
    flow[..., 1] = valid_soft * flow[..., 1] + (1.0 - valid_soft) * med_dy

    rel_dx = flow[..., 0] - med_dx
    rel_dy = flow[..., 1] - med_dy
    rel_mag = np.hypot(rel_dx, rel_dy).astype(np.float32)
    max_local_disp = min(14.0, 0.02 * max(h, w))
    scale = np.where(rel_mag > max_local_disp, max_local_disp / np.maximum(rel_mag, 1e-6), 1.0).astype(np.float32)
    flow[..., 0] = med_dx + rel_dx * scale
    flow[..., 1] = med_dy + rel_dy * scale
    flow_mag = np.hypot(flow[..., 0], flow[..., 1]).astype(np.float32)

    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = grid_x + flow[..., 0]
    map_y = grid_y + flow[..., 1]

    warped_rgb_f32 = cv2.remap(
        bracket_resized.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_rgb_f32 = np.clip(warped_rgb_f32, 0.0, 255.0)

    warped_norm = cv2.remap(
        bracket_norm.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    residual = np.abs(anchor_norm.astype(np.float32) - warped_norm) / 255.0
    residual = cv2.GaussianBlur(residual, (0, 0), sigmaX=1.5).astype(np.float32)

    return warped_rgb_f32, flow_mag, residual


# ---------------------------------------------------------------------------
# Empirical per-channel transfer curve calibration
# ---------------------------------------------------------------------------

def _enforce_monotone_slope(
    x: np.ndarray, y: np.ndarray, min_slope: float = 0.55, max_slope: float = 1.65
) -> np.ndarray:
    y_out = y.copy().astype(np.float64)
    n = len(x)
    if n < 2:
        return y_out

    mid = n // 2
    for i in range(mid + 1, n):
        dx = x[i] - x[i - 1]
        y_out[i] = np.clip(y_out[i], y_out[i - 1] + min_slope * dx, y_out[i - 1] + max_slope * dx)
    for i in range(mid - 1, -1, -1):
        dx = x[i + 1] - x[i]
        y_out[i] = np.clip(y_out[i], y_out[i + 1] - max_slope * dx, y_out[i + 1] - min_slope * dx)
    return y_out


def calibrate_bracket_transfer(
    anchor_rgb_u8: np.ndarray,
    anchor_linear: np.ndarray,
    warped_bracket_f32: np.ndarray,
    warp_residual: np.ndarray,
    prompt_ev: float,
) -> tuple[np.ndarray, float, tuple[float, float, float], int]:
    """
    Empirically calibrate a smooth, strictly monotonic per-channel transfer curve
    mapping warped bracket pixel values [0, 255] -> scene-linear anchor radiance.
    """
    h, w, _ = anchor_rgb_u8.shape
    a_f = anchor_rgb_u8.astype(np.float32)
    b_f = warped_bracket_f32

    res_thresh = max(0.18, float(np.percentile(warp_residual, 85)))
    good_align = warp_residual <= res_thresh

    def _make_mask(a_lo: float, a_hi: float, b_lo: float, b_hi: float) -> np.ndarray:
        a_ok = np.all((a_f >= a_lo) & (a_f <= a_hi), axis=-1)
        b_ok = np.all((b_f >= b_lo) & (b_f <= b_hi), axis=-1)
        return a_ok & b_ok & good_align

    mask = _make_mask(40.0, 215.0, 40.0, 215.0)
    if int(mask.sum()) < 500:
        mask = _make_mask(25.0, 235.0, 15.0, 240.0)
    if int(mask.sum()) < 100:
        mask = np.all((a_f >= 15.0) & (a_f <= 240.0) & (b_f >= 10.0) & (b_f <= 245.0), axis=-1)

    n_pixels = int(mask.sum())
    ys, xs = np.nonzero(mask)
    if n_pixels > 150_000:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_pixels, size=150_000, replace=False)
        ys, xs = ys[idx], xs[idx]

    b_lin = srgb_to_linear(b_f / 255.0)
    eps = 1e-6

    mapped_linear = np.empty((h, w, 3), dtype=np.float32)
    ev_channels: list[float] = []

    lut_b = np.linspace(0.0, 255.0, 4096, dtype=np.float64)
    lut_lb = srgb_to_linear((lut_b / 255.0).astype(np.float32)).astype(np.float64)
    lut_x = np.log2(np.maximum(lut_lb, eps))

    for c in range(3):
        if len(ys) < 32:
            ev_c = float(prompt_ev)
            ev_channels.append(ev_c)
            mapped_linear[..., c] = (b_lin[..., c] * (2.0 ** (-ev_c))).astype(np.float32)
            continue

        x_samples = np.log2(np.maximum(b_lin[ys, xs, c].astype(np.float64), eps))
        y_samples = np.log2(np.maximum(anchor_linear[ys, xs, c].astype(np.float64), eps))

        ev_c = float(np.median(x_samples - y_samples))
        ev_channels.append(ev_c)

        n_bins = min(32, max(6, len(x_samples) // 250))
        edges = np.quantile(x_samples, np.linspace(0.02, 0.98, n_bins + 1))

        bx_list: list[float] = []
        by_list: list[float] = []
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            if hi <= lo + 1e-4:
                continue
            in_bin = (x_samples >= lo) & (x_samples <= hi)
            if int(in_bin.sum()) < 15:
                continue
            bx_list.append(float(np.median(x_samples[in_bin])))
            by_list.append(float(np.median(y_samples[in_bin])))

        if len(bx_list) < 4:
            lut_y = lut_x - ev_c
        else:
            bx = np.asarray(bx_list, dtype=np.float64)
            by = np.asarray(by_list, dtype=np.float64)
            by = _enforce_monotone_slope(bx, by, min_slope=0.60, max_slope=1.55)

            if len(by) >= 5:
                kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
                by = np.convolve(np.pad(by, 1, mode="edge"), kernel, mode="valid")
                by = _enforce_monotone_slope(bx, by, min_slope=0.60, max_slope=1.55)

            pchip = PchipInterpolator(bx, by, extrapolate=False)
            global_slope = float(np.polyfit(bx, by, 1)[0])
            extrap_slope = float(np.clip(0.5 * global_slope + 0.5 * 1.0, 0.85, 1.15))

            lut_y = np.empty_like(lut_x)
            in_range = (lut_x >= bx[0]) & (lut_x <= bx[-1])
            below = lut_x < bx[0]
            above = lut_x > bx[-1]

            lut_y[in_range] = pchip(lut_x[in_range])
            lut_y[below] = by[0] + extrap_slope * (lut_x[below] - bx[0])
            lut_y[above] = by[-1] + extrap_slope * (lut_x[above] - bx[-1])

        lut_lin = np.power(2.0, lut_y)
        lut_lin[0] = 0.0

        mapped_c = np.interp(b_f[..., c].ravel(), lut_b, lut_lin).reshape(h, w)
        mapped_linear[..., c] = np.maximum(mapped_c, 0.0).astype(np.float32)

    measured_ev = float(np.median(ev_channels))
    return mapped_linear, measured_ev, (ev_channels[0], ev_channels[1], ev_channels[2]), n_pixels


# ---------------------------------------------------------------------------
# 32-bit float scene-linear exposure fusion
# ---------------------------------------------------------------------------

def fuse_brackets(
    anchor_rgb_u8: np.ndarray,
    brackets: list[BracketInfo],
    output_dir: Path | None = None,
) -> FusionResult:
    """Full align + empirically calibrate + fuse pipeline."""
    h, w, _ = anchor_rgb_u8.shape
    anchor_f = anchor_rgb_u8.astype(np.float32)
    anchor_linear = srgb_to_linear(anchor_f / 255.0)

    calibrated: list[CalibratedBracket] = []
    for info in brackets:
        logger.info("Loading bracket %s (prompt EV=%+.2f): %s", info.label, info.prompt_ev, info.path)
        b_rgb = load_rgb_u8(info.path)
        warped_f32, flow_mag, warp_res = align_bracket_dis(anchor_rgb_u8, b_rgb)
        lin_rgb, meas_ev, ev_rgb, n_pix = calibrate_bracket_transfer(
            anchor_rgb_u8, anchor_linear, warped_f32, warp_res, info.prompt_ev
        )
        mean_flow = float(flow_mag.mean())
        p95_flow = float(np.percentile(flow_mag, 95))
        mean_res = float(warp_res.mean())
        logger.info(
            "  -> aligned: mean_flow=%.2fpx (p95=%.2fpx), residual=%.4f | "
            "calibrated EV=%+.2f (R=%+.2f, G=%+.2f, B=%+.2f) from %d px",
            mean_flow, p95_flow, mean_res, meas_ev, ev_rgb[0], ev_rgb[1], ev_rgb[2], n_pix,
        )
        calibrated.append(
            CalibratedBracket(
                info=info,
                aligned_rgb_u8f=warped_f32,
                linear_rgb=lin_rgb,
                measured_ev=meas_ev,
                measured_ev_rgb=ev_rgb,
                flow_mag=flow_mag,
                warp_residual=warp_res,
                mean_flow_px=mean_flow,
                p95_flow_px=p95_flow,
                mean_residual=mean_res,
                n_calib_pixels=n_pix,
            )
        )

    calibrated.sort(key=lambda b: b.measured_ev)

    a_max = anchor_f.max(axis=-1)
    a_min = anchor_f.min(axis=-1)

    m_hi = smoothstep(225.0, 248.0, a_max)
    m_lo = 1.0 - smoothstep(8.0, 28.0, a_min)
    m_mid = np.clip(1.0 - m_hi - m_lo, 0.0, 1.0)

    a_gray = cv2.cvtColor(anchor_rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(a_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(a_gray, cv2.CV_32F, 0, 1, ksize=3)
    smoothness = np.exp(-((np.hypot(gx, gy) / 0.08) ** 2)).astype(np.float32)

    neg_brackets = [b for b in calibrated if b.measured_ev < -0.20]
    pos_brackets = [b for b in calibrated if b.measured_ev > 0.20]

    w_anchor = np.ones((h, w), dtype=np.float32)
    if neg_brackets:
        w_anchor *= (1.0 - m_hi)
    if pos_brackets:
        w_anchor *= (1.0 - 0.98 * m_lo)

    w_list: list[np.ndarray] = [w_anchor]
    img_list: list[np.ndarray] = [anchor_linear]
    is_neg_list: list[bool] = [False]
    is_pos_list: list[bool] = [False]

    darkest_neg = neg_brackets[0] if neg_brackets else None
    brightest_pos = pos_brackets[-1] if pos_brackets else None

    for b in calibrated:
        b_max = b.aligned_rgb_u8f.max(axis=-1)
        b_min = b.aligned_rgb_u8f.min(axis=-1)
        b_lum = (
            0.2126 * b.aligned_rgb_u8f[..., 0]
            + 0.7152 * b.aligned_rgb_u8f[..., 1]
            + 0.0722 * b.aligned_rgb_u8f[..., 2]
        )

        well_hi = 1.0 - smoothstep(230.0, 252.0, b_max)
        well_lo = smoothstep(5.0, 25.0, b_min)
        bell = np.exp(-0.5 * ((b_lum - 128.0) / 80.0) ** 2).astype(np.float32)
        well = well_hi * well_lo * (0.25 + 0.75 * bell)
        align_conf = np.exp(-((b.warp_residual / 0.08) ** 2)).astype(np.float32)

        w_b = np.zeros((h, w), dtype=np.float32)

        if b.measured_ev < -0.20:
            hi_well = well_hi * (0.25 + 0.75 * bell)
            if b is darkest_neg:
                hi_well = np.maximum(hi_well, 0.05)
            w_b += m_hi * hi_well * 1.5

        if b.measured_ev > 0.20:
            lo_well = well_lo * (0.25 + 0.75 * bell)
            if b is brightest_pos:
                lo_well = np.maximum(lo_well, 0.05)
            w_b += m_lo * lo_well * 1.2 * (0.35 + 0.65 * align_conf)

        if abs(b.measured_ev) <= 2.3:
            ev_prox = float(np.exp(-0.5 * (abs(b.measured_ev) / 1.8) ** 2))
            dither_w = (0.04 + 0.16 * smoothness) * ev_prox
            w_b += m_mid * well * align_conf * dither_w

        w_list.append(w_b)
        img_list.append(b.linear_rgb)
        is_neg_list.append(b.measured_ev < -0.20)
        is_pos_list.append(b.measured_ev > 0.20)

    w_feathered = [cv2.GaussianBlur(w_i, (0, 0), sigmaX=2.0).astype(np.float32) for w_i in w_list]
    if neg_brackets:
        hard_clip = smoothstep(248.0, 254.0, a_max)
        w_feathered[0] = w_feathered[0] * (1.0 - hard_clip)

    w_sum = np.zeros((h, w), dtype=np.float32)
    for w_i in w_feathered:
        w_sum += w_i
    w_sum = np.maximum(w_sum, 1e-6)

    fused = np.zeros((h, w, 3), dtype=np.float32)
    for w_i, img_i in zip(w_feathered, img_list):
        fused += (w_i / w_sum)[..., None] * img_i

    fused = np.nan_to_num(fused, nan=0.0, posinf=16.0, neginf=0.0)
    fused = np.maximum(fused, 0.0).astype(np.float32)

    anchor_w_norm = (w_feathered[0] / w_sum).astype(np.float32)
    neg_w_norm = np.zeros((h, w), dtype=np.float32)
    pos_w_norm = np.zeros((h, w), dtype=np.float32)
    for w_i, is_neg, is_pos in zip(w_feathered, is_neg_list, is_pos_list):
        if is_neg:
            neg_w_norm += w_i / w_sum
        if is_pos:
            pos_w_norm += w_i / w_sum

    max_ch = fused.max(axis=-1)
    result = FusionResult(
        linear_rgb=fused,
        anchor_linear=anchor_linear,
        brackets=calibrated,
        peak_radiance=float(max_ch.max()),
        p999_radiance=float(np.percentile(max_ch, 99.9)),
        hdr_fraction=float((max_ch > 1.0).mean()),
        anchor_weight_map=anchor_w_norm,
        neg_ev_weight_map=neg_w_norm,
        pos_ev_weight_map=pos_w_norm,
    )

    if output_dir is not None:
        save_diagnostics(result, anchor_rgb_u8, Path(output_dir))

    return result


# ---------------------------------------------------------------------------
# Diagnostic visualizations
# ---------------------------------------------------------------------------

def save_diagnostics(result: FusionResult, anchor_rgb_u8: np.ndarray, output_dir: Path) -> None:
    """Save false-color HDR > 1.0 map, blending weight map, and alignment diagnostic map."""
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = anchor_rgb_u8.shape[:2]
    scale = min(1.0, 1200.0 / max(w, 1))
    dw, dh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    max_ch = result.linear_rgb.max(axis=-1)
    base_gray = cv2.cvtColor(anchor_rgb_u8, cv2.COLOR_RGB2GRAY)
    base_rgb = np.stack([base_gray * 0.55] * 3, axis=-1).astype(np.uint8)

    hdr_mask = max_ch > 1.0
    if hdr_mask.any():
        hdr_ev = np.clip(np.log2(np.maximum(max_ch, 1.0)) / 3.5, 0.0, 1.0)
        hdr_color_bgr = cv2.applyColorMap((hdr_ev * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        hdr_color_rgb = cv2.cvtColor(hdr_color_bgr, cv2.COLOR_BGR2RGB)
        hdr_vis = np.where(hdr_mask[..., None], hdr_color_rgb, base_rgb)
    else:
        hdr_vis = base_rgb

    hdr_vis_small = cv2.resize(hdr_vis, (dw, dh), interpolation=cv2.INTER_AREA)
    cv2.putText(
        hdr_vis_small,
        f"HDR > 1.0: {result.hdr_fraction*100:.2f}% px | peak={result.peak_radiance:.2f} | p99.9={result.p999_radiance:.2f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    Image.fromarray(hdr_vis_small).save(output_dir / "diag_hdr_map.png")

    w_vis = np.stack(
        [
            np.clip(result.neg_ev_weight_map * 255.0, 0, 255),
            np.clip(result.anchor_weight_map * 255.0, 0, 255),
            np.clip(result.pos_ev_weight_map * 255.0, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    w_vis_small = cv2.resize(w_vis, (dw, dh), interpolation=cv2.INTER_AREA)
    cv2.putText(
        w_vis_small,
        "Weights: R=Neg-EV (Highlights)  G=Anchor (Midtones)  B=Pos-EV (Shadows)",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    Image.fromarray(w_vis_small).save(output_dir / "diag_weights.png")

    if result.brackets:
        panel_w = min(512, dw // 2)
        panel_h = max(1, int(round(panel_w * h / max(w, 1))))
        rows = []
        for b in result.brackets:
            fm_u8 = (np.clip(b.flow_mag / 12.0, 0.0, 1.0) * 255.0).astype(np.uint8)
            fm_rgb = cv2.cvtColor(cv2.applyColorMap(fm_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
            fm_rgb = cv2.resize(fm_rgb, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            cv2.putText(
                fm_rgb,
                f"{b.info.label} (meas {b.measured_ev:+.2f} EV) flow mean={b.mean_flow_px:.1f}px p95={b.p95_flow_px:.1f}px",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

            res_u8 = (np.clip(b.warp_residual / 0.25, 0.0, 1.0) * 255.0).astype(np.uint8)
            res_rgb = cv2.cvtColor(cv2.applyColorMap(res_u8, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
            res_rgb = cv2.resize(res_rgb, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            cv2.putText(
                res_rgb,
                f"warp residual mean={b.mean_residual:.4f}",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            rows.append(np.concatenate([fm_rgb, res_rgb], axis=1))
        Image.fromarray(np.concatenate(rows, axis=0)).save(output_dir / "diag_alignment.png")
