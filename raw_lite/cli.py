"""
raw_lite.cli — Command-line interface for RAW-Lite NB3.

Subcommands:
  raw-lite run <input.jpg> -o <out_dir> [...]
  raw-lite benchmark --jpeg <input.jpg> --raw-lite <out/raw_lite.tif> [...]
  raw-lite prepare-demo --jpeg <input.jpg> --raw-lite <out/raw_lite.tif> [...]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from raw_lite.align_fuse import (
    align_bracket_dis,
    fuse_brackets,
    load_brackets_from_manifest,
    load_deedited_anchor_path,
    load_rgb_u8,
)
from raw_lite.benchmark import run_benchmark
from raw_lite.brackets import MODEL_ID, generate_brackets
from raw_lite.dng_export import export_linear_dng, export_linear_tiff
from raw_lite.prepare_demo import prepare_demo_bundle

logger = logging.getLogger("raw_lite")


def _cmd_run(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    input_path: Path = args.input
    out_dir: Path = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        logger.error("Input image not found: %s", input_path)
        return 1

    if args.skip_brackets:
        manifest_path = args.manifest or (out_dir / "brackets" / "manifest.json")
        if not manifest_path.exists():
            logger.error("Manifest not found for --skip-brackets: %s", manifest_path)
            return 1
    else:
        brackets_dir = out_dir / "brackets"
        manifest_path = generate_brackets(
            input_path=input_path,
            out_dir=brackets_dir,
            sprite_size=args.size,
            deedit=args.deedit,
            deedit_size=args.deedit_size,
            depth=args.depth,
            aspect_ratio=args.aspect_ratio,
            model_id=args.model,
        )

    orig_anchor_rgb = load_rgb_u8(input_path)
    deedited_path = load_deedited_anchor_path(manifest_path)
    deedited_info = None
    if deedited_path is not None:
        logger.info("Aligning neutral de-edited 0 EV anchor (%s) to input geometry...", deedited_path.name)
        de_warped, de_flow, de_res = align_bracket_dis(orig_anchor_rgb, load_rgb_u8(deedited_path))
        fusion_anchor_rgb = np.clip(np.round(de_warped), 0, 255).astype(np.uint8)
        deedited_info = {
            "path": str(deedited_path),
            "mean_flow_px": round(float(de_flow.mean()), 3),
            "p95_flow_px": round(float(np.percentile(de_flow, 95)), 3),
            "mean_residual": round(float(de_res.mean()), 4),
        }
    else:
        fusion_anchor_rgb = orig_anchor_rgb

    brackets = load_brackets_from_manifest(manifest_path)
    if not brackets:
        logger.error("No exposure brackets found in %s", manifest_path)
        return 1

    result = fuse_brackets(fusion_anchor_rgb, brackets, output_dir=out_dir)
    tiff_path = export_linear_tiff(result.linear_rgb, out_dir / "raw_lite.tif")
    dng_path = export_linear_dng(result.linear_rgb, out_dir / "raw_lite.dng")

    summary = {
        "input": str(input_path),
        "shape": list(orig_anchor_rgb.shape),
        "deedited_anchor": deedited_info,
        "outputs": {
            "linear_tiff": str(tiff_path),
            "linear_dng": str(dng_path),
        },
        "hdr_stats": {
            "peak_radiance": round(result.peak_radiance, 4),
            "p999_radiance": round(result.p999_radiance, 4),
            "hdr_fraction_above_1": round(result.hdr_fraction, 6),
        },
        "brackets": [
            {
                "label": b.info.label,
                "prompt_ev": b.info.prompt_ev,
                "measured_ev": round(b.measured_ev, 4),
                "measured_ev_rgb": [round(x, 4) for x in b.measured_ev_rgb],
                "mean_flow_px": round(b.mean_flow_px, 3),
            }
            for b in result.brackets
        ],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "fusion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Done in %.1fs | Linear DNG: %s | Peak radiance: %.3f (%.2f%% px > 1.0)",
        summary["elapsed_sec"],
        dng_path,
        result.peak_radiance,
        result.hdr_fraction * 100.0,
    )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_benchmark(
        jpeg_path=args.jpeg,
        raw_lite_path=args.raw_lite,
        out_dir=args.output,
        dng_path=args.dng,
        raw_path=args.raw,
    )
    print(json.dumps(report, indent=2))
    return 0


def _cmd_prepare_demo(args: argparse.Namespace) -> int:
    manifest_path = prepare_demo_bundle(
        jpeg_path=args.jpeg,
        raw_lite_path=args.raw_lite,
        out_dir=args.out_dir,
        raw_path=args.raw,
        max_edge=args.max_edge,
        title=args.title,
        subtitle=args.subtitle,
        metrics_path=args.metrics,
    )
    logger.info("Demo bundle ready: %s", manifest_path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="raw-lite",
        description="RAW-Lite NB3 — Reconstruct Lightroom-ready 32-bit float Linear DNGs from 8-bit JPEGs",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    # raw-lite run
    p_run = sub.add_parser("run", help="Generate NB3 brackets, align, fuse, and export 32-bit float Linear TIFF & DNG")
    p_run.add_argument("input", type=Path, help="Path to input 8-bit JPEG/PNG")
    p_run.add_argument("-o", "--output", type=Path, default=Path("output"), help="Output directory (default: output/)")
    p_run.add_argument("--size", choices=["1K", "2K", "4K", "8K"], default="4K", help="2x2 sprite sheet size (default: 4K)")
    p_run.add_argument("--deedit", action=argparse.BooleanOptionalAction, default=True, help="Run neutral de-edit pass first (default: True)")
    p_run.add_argument("--deedit-size", choices=["1K", "2K", "4K"], default="2K", help="De-edit pass resolution (default: 2K)")
    p_run.add_argument("--depth", action="store_true", help="Also generate a 1K Inferno metric depth map")
    p_run.add_argument("--aspect-ratio", default="auto", help="NB3 aspect ratio (default: auto)")
    p_run.add_argument("--model", default=MODEL_ID, help=f"Gemini model ID (default: {MODEL_ID})")
    p_run.add_argument("--skip-brackets", action="store_true", help="Skip API calls and fuse existing brackets from --manifest")
    p_run.add_argument("--manifest", type=Path, default=None, help="Existing brackets manifest.json (used with --skip-brackets)")
    p_run.set_defaults(func=_cmd_run)

    # raw-lite benchmark
    p_bench = sub.add_parser("benchmark", help="Benchmark JPEG vs RAW-Lite (and optional True RAW) + validate Linear DNG")
    p_bench.add_argument("--jpeg", type=Path, required=True, help="Path to input 8-bit JPEG")
    p_bench.add_argument("--raw-lite", type=Path, required=True, help="Path to reconstructed raw_lite.tif")
    p_bench.add_argument("--dng", type=Path, default=None, help="Optional path to raw_lite.dng for DNG validation")
    p_bench.add_argument("--raw", type=Path, default=None, help="Optional path to ground-truth camera RAW")
    p_bench.add_argument("-o", "--output", type=Path, default=Path("output/benchmark"), help="Benchmark output directory")
    p_bench.set_defaults(func=_cmd_benchmark)

    # raw-lite prepare-demo
    p_demo = sub.add_parser("prepare-demo", help="Export JPEG + RAW-Lite into docs/ interactive web demo assets")
    p_demo.add_argument("--jpeg", type=Path, required=True, help="Path to public-safe input JPEG")
    p_demo.add_argument("--raw-lite", type=Path, required=True, help="Path to reconstructed raw_lite.tif")
    p_demo.add_argument("--raw", type=Path, default=None, help="Optional path to ground-truth camera RAW")
    p_demo.add_argument("--out-dir", type=Path, default=Path("docs"), help="Web demo directory (default: docs/)")
    p_demo.add_argument("--max-edge", type=int, default=1200, help="Max pixel edge for web assets (default: 1200)")
    p_demo.add_argument("--title", default="Custom Photo (RAW-Lite NB3)", help="Scene title in demo_manifest.json")
    p_demo.add_argument("--subtitle", default="Edited 8-bit JPEG vs. NB3 32-bit Float RAW-Lite", help="Scene subtitle")
    p_demo.add_argument("--metrics", type=Path, default=None, help="Optional benchmark metrics.json to embed")
    p_demo.set_defaults(func=_cmd_prepare_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
