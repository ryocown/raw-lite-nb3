"""
raw_lite.brackets — Nano Banana 3 (gemini-nano-banana-3) neutral de-edit,
2x2 exposure bracket sprite sheet, and optional metric depth generator.
"""

from __future__ import annotations

import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

MODEL_ID = "gemini-nano-banana-3"

# Approximate per-image cost estimates (USD, Standard API)
ESTIMATED_IMAGE_COST_USD: dict[str, float] = {
    "1K": 0.067,
    "2K": 0.134,
    "4K": 0.240,
    "8K": 0.480,
}

SUPPORTED_ASPECT_RATIOS: list[tuple[str, float]] = [
    ("1:1", 1.0),
    ("2:3", 2.0 / 3.0),
    ("3:2", 3.0 / 2.0),
    ("3:4", 3.0 / 4.0),
    ("4:3", 4.0 / 3.0),
    ("4:5", 4.0 / 5.0),
    ("5:4", 5.0 / 4.0),
    ("9:16", 9.0 / 16.0),
    ("16:9", 16.0 / 9.0),
]

DEEDIT_PROMPT = (
    "You are an inverse photo-editing and camera-sensor reconstruction engine. "
    "The provided photograph is an edited/color-graded 8-bit JPEG export that may have stylized "
    "white balance shifts, split-toning, boosted exposure, and contrast curves baked in. "
    "Analyze the baked-in edits and REVERT them to reconstruct the original, unedited, "
    "neutral straight-out-of-camera RAW photograph (as captured by a full-frame camera sensor "
    "at natural neutral white balance with a flat, natural tone curve). "
    "Specifically:\n"
    "- Remove artificial color casts, split-toning, and stylized grading; restore natural "
    "neutral white balance, true-to-life highlights, foliage, sky, and skin/fabric tones.\n"
    "- Undo pushed exposure and S-curve contrast so midtones, highlights, and shadows sit at "
    "natural straight-out-of-camera levels with recovered highlight nuance.\n"
    "- Keep 100% of the exact pixel geometry, framing, subject pose, edges, and perspective "
    "strictly locked and pixel-aligned to the input image.\n"
    "No cropping, no borders, no text, no re-styling."
)


def build_sprite_prompt(aspect_ratio: str) -> str:
    return (
        "You are a precision optical exposure simulator for an unedited full-frame camera RAW sensor. "
        "Generate a seamless 2x2 grid contact sheet containing FOUR exact re-exposed versions "
        "of the provided photograph in natural, ungraded straight-out-of-camera color, "
        "with ZERO borders, ZERO gutters, ZERO frames, ZERO gaps, and ZERO text or labels anywhere on the image. "
        "Every single pixel of the subject, framing, lens geometry, and perspective MUST remain "
        "100% geometrically identical across all four quadrants — only the camera shutter exposure changes:\n"
        "- Top-left quadrant: -3.0 EV (deep underexposure, 3 full stops darker than input — "
        "8x less light; recover bright sky, clouds, and specular highlights completely without white clipping; "
        "midtones and shadows fall very dark).\n"
        "- Top-right quadrant: -1.5 EV (clear underexposure, 1.5 full stops darker than input — "
        "nearly 3x less light; recover bright highlights cleanly while keeping midtones rich).\n"
        "- Bottom-left quadrant: +1.5 EV (moderate overexposure, 1.5 stops brighter than input; "
        "lift deep shadows and dark textures cleanly with natural photographic detail; "
        "brightest highlights naturally clip brighter).\n"
        "- Bottom-right quadrant: +3.0 EV (bright overexposure, 3 stops brighter than input; "
        "strongly lift the deepest shadows with realistic photographic detail and natural noise; "
        "highlights blow out cleanly).\n"
        f"Maintain exact {aspect_ratio} aspect ratio for each quadrant (total grid is also {aspect_ratio}). "
        "Do not add any dividing lines, white margins, borders, or annotations."
    )


DEPTH_PROMPT = (
    "Generate a pixel-aligned metric depth map for this exact photograph, "
    "with 100% identical framing, geometry, and silhouettes. "
    "Use a strict Inferno RGB colormap contract representing inverse metric depth (disparity): "
    "bright yellow-white (RGB 252,255,164) = closest foreground, "
    "orange-red (RGB 237,105,37) = primary midground subject, "
    "magenta-purple (RGB 120,28,109) = distant background elements, "
    "dark indigo to pure black (RGB 0,0,4) = far horizon and sky at infinity. "
    "Smooth continuous depth gradients with crisp edges around subjects. "
    "No text, no colorbar legend, no borders."
)


def infer_aspect_ratio(width: int, height: int) -> str:
    """Pick the closest supported NB3 aspect ratio string for (width, height)."""
    target = width / max(height, 1)
    best_name, _ = min(SUPPORTED_ASPECT_RATIOS, key=lambda item: abs(item[1] - target))
    return best_name


def extract_image_from_response(response: Any) -> Image.Image:
    for cand in getattr(response, "candidates", []) or []:
        content = getattr(cand, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                return Image.open(io.BytesIO(inline.data)).convert("RGB")
    raise RuntimeError("No image found in Gemini API response")


def extract_usage(response: Any) -> dict[str, Any]:
    um = getattr(response, "usage_metadata", None)
    if not um:
        return {}
    return {
        "prompt_token_count": getattr(um, "prompt_token_count", None),
        "candidates_token_count": getattr(um, "candidates_token_count", None),
        "total_token_count": getattr(um, "total_token_count", None),
    }


def call_nb3(
    client: genai.Client,
    input_img: Image.Image,
    prompt: str,
    image_size: str,
    aspect_ratio: str,
    model_id: str = MODEL_ID,
) -> tuple[Image.Image, dict[str, Any], float]:
    t0 = time.time()
    config = types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=types.ImageConfig(
            aspect_ratio=aspect_ratio,
            image_size=image_size,
        ),
    )
    response = client.models.generate_content(
        model=model_id,
        contents=[prompt, input_img],
        config=config,
    )
    elapsed = time.time() - t0
    return extract_image_from_response(response), extract_usage(response), elapsed


def slice_2x2_sprite(sprite: Image.Image, trim_px: int = 0) -> dict[float, Image.Image]:
    """Slice a 2x2 sprite sheet into (-3.0, -1.5, +1.5, +3.0) EV quadrants."""
    w, h = sprite.size
    mx, my = w // 2, h // 2
    return {
        -3.0: sprite.crop((trim_px, trim_px, mx - trim_px, my - trim_px)),
        -1.5: sprite.crop((mx + trim_px, trim_px, w - trim_px, my - trim_px)),
        1.5: sprite.crop((trim_px, my + trim_px, mx - trim_px, h - trim_px)),
        3.0: sprite.crop((mx + trim_px, my + trim_px, w - trim_px, h - trim_px)),
    }


def measure_luma_stats(img: Image.Image) -> dict[str, Any]:
    arr = np.asarray(img, dtype=np.float32)
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    return {
        "mean_rgb": [round(float(x), 1) for x in arr.mean(axis=(0, 1))],
        "mean_luma": round(float(luma.mean()), 2),
        "median_luma": round(float(np.median(luma)), 2),
        "p05": round(float(np.percentile(luma, 5)), 2),
        "p95": round(float(np.percentile(luma, 95)), 2),
        "pct_clipped_hi": round(float((arr.max(axis=-1) >= 245).mean() * 100), 2),
        "pct_crushed_lo": round(float((arr.min(axis=-1) <= 15).mean() * 100), 2),
    }


def generate_brackets(
    input_path: Path,
    out_dir: Path,
    sprite_size: str = "4K",
    deedit: bool = True,
    deedit_size: str = "2K",
    depth: bool = False,
    aspect_ratio: str = "auto",
    trim_px: int = 0,
    model_id: str = MODEL_ID,
) -> Path:
    """
    Generate neutral de-edit (optional), 2x2 exposure brackets, and depth map (optional),
    saving sliced PNGs and `manifest.json` in `out_dir`. Returns path to `manifest.json`.
    """
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY not found in environment or .env file. "
            "Copy .env.example to .env and add your Google AI Studio API key."
        )

    input_path = Path(input_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(input_path) as im:
        input_img = ImageOps.exif_transpose(im).convert("RGB")

    ar = infer_aspect_ratio(*input_img.size) if aspect_ratio == "auto" else aspect_ratio
    anchor_stats = measure_luma_stats(input_img)
    logger.info("Loaded input %s (%dx%d, aspect=%s)", input_path, input_img.width, input_img.height, ar)

    client = genai.Client()
    api_calls: list[dict[str, Any]] = []
    run_cost = 0.0

    manifest: dict[str, Any] = {
        "model": model_id,
        "anchor_path": str(input_path),
        "anchor_size": list(input_img.size),
        "aspect_ratio": ar,
        "anchor_stats": anchor_stats,
        "deedited_anchor": None,
        "generation_mode": f"deedit_{deedit_size}_plus_sprite_{sprite_size}" if deedit else f"sprite_{sprite_size}",
        "brackets": [],
        "depth": None,
        "api_calls": api_calls,
    }

    bracket_source_img = input_img

    if deedit:
        logger.info("Calling %s for %s neutral de-edit pass...", model_id, deedit_size)
        de_img, usage, elapsed = call_nb3(client, input_img, DEEDIT_PROMPT, deedit_size, ar, model_id)
        de_path = out_dir / "deedited_0ev.png"
        de_img.save(de_path)
        cost = ESTIMATED_IMAGE_COST_USD.get(deedit_size, 0.134)
        run_cost += cost
        api_calls.append(
            {
                "type": f"deedit_{deedit_size}",
                "model": model_id,
                "image_size": deedit_size,
                "output_resolution": list(de_img.size),
                "elapsed_sec": round(elapsed, 2),
                "usage": usage,
                "estimated_cost_usd": cost,
            }
        )
        manifest["deedited_anchor"] = {
            "ev_target": 0.0,
            "path": str(de_path.name),
            "width": de_img.width,
            "height": de_img.height,
            "stats": measure_luma_stats(de_img),
            "image_size_param": deedit_size,
        }
        bracket_source_img = de_img
        logger.info("Saved de-edited 0 EV anchor: %s (%dx%d, %.1fs)", de_path, de_img.width, de_img.height, elapsed)

    sprite_prompt = build_sprite_prompt(ar)
    logger.info("Calling %s for %s 2x2 exposure bracket sprite sheet...", model_id, sprite_size)
    sprite_img, usage, elapsed = call_nb3(client, bracket_source_img, sprite_prompt, sprite_size, ar, model_id)
    sprite_path = out_dir / f"sprite_{sprite_size.lower()}.png"
    sprite_img.save(sprite_path)
    cost = ESTIMATED_IMAGE_COST_USD.get(sprite_size, 0.240)
    run_cost += cost
    api_calls.append(
        {
            "type": f"sprite_{sprite_size}",
            "model": model_id,
            "image_size": sprite_size,
            "output_resolution": list(sprite_img.size),
            "elapsed_sec": round(elapsed, 2),
            "usage": usage,
            "estimated_cost_usd": cost,
        }
    )
    manifest["sprite_path"] = str(sprite_path.name)

    quadrants = slice_2x2_sprite(sprite_img, trim_px=trim_px)
    for ev, q_img in quadrants.items():
        q_name = f"ev_{ev:+.1f}.png"
        q_path = out_dir / q_name
        q_img.save(q_path)
        manifest["brackets"].append(
            {
                "ev_target": ev,
                "path": q_name,
                "width": q_img.width,
                "height": q_img.height,
                "stats": measure_luma_stats(q_img),
                "image_size_param": sprite_size,
            }
        )
    logger.info("Sliced 4 exposure brackets from %s (%.1fs)", sprite_path, elapsed)

    if depth:
        logger.info("Calling %s for 1K Inferno metric depth map...", model_id)
        d_img, usage, elapsed = call_nb3(client, bracket_source_img, DEPTH_PROMPT, "1K", ar, model_id)
        d_path = out_dir / "depth_1k.png"
        d_img.save(d_path)
        cost = ESTIMATED_IMAGE_COST_USD["1K"]
        run_cost += cost
        api_calls.append(
            {
                "type": "depth_1K",
                "model": model_id,
                "image_size": "1K",
                "output_resolution": list(d_img.size),
                "elapsed_sec": round(elapsed, 2),
                "usage": usage,
                "estimated_cost_usd": cost,
            }
        )
        manifest["depth"] = {
            "path": d_path.name,
            "width": d_img.width,
            "height": d_img.height,
            "colormap": "inferno",
            "image_size_param": "1K",
        }
        logger.info("Saved 1K depth map: %s (%.1fs)", d_path, elapsed)

    manifest["estimated_run_cost_usd"] = round(run_cost, 3)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote manifest: %s (estimated cost $%.3f)", manifest_path, run_cost)
    return manifest_path
