# RAW-Lite NB3

Turn a stylized 8-bit JPEG back into a **32-bit float Linear DNG** for Lightroom using **Nano Banana 3** (`gemini-nano-banana-3`) — zero custom training, zero GPU.

[![Live Interactive Demo](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-amber?style=for-the-badge)](https://ryocown.github.io/raw-lite-nb3/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)](LICENSE)

**[Try the live demo → ryocown.github.io/raw-lite-nb3](https://ryocown.github.io/raw-lite-nb3/)**
Play with the pre-baked CC0 sample immediately, or drop your own JPEG + Gemini API key in-browser (zero backend, key stays in memory) to grade and download a real 32-bit float Linear DNG.

![Original CC0 RAW vs Stylized 8-bit JPEG vs Recovered NB3 RAW-Lite](docs/assets/triptych.jpg)

---

## Why / The Idea

Inspired by Google AI Studio's *Visual Perception with Nano Banana 3* guide (using "RGB contracts" to encode physical signals into standard 8-bit RGB channels), this project started with a simple question: an 8-bit JPEG has very limited editability because highlight headroom, shadow depth, and wide color spaces have already been compressed away — can Nano Banana 3 interpret a finished JPEG and expand those spaces back out into a Lightroom-editable "RAW-lite"?

Because NB3's decoder still outputs 8-bit images — and VAE noise breaks naive 16-bit bit-packing across channels — we sidestep the 8-bit ceiling by asking NB3 for a neutral de-edit pass plus a 2×2 sheet of pixel-aligned exposure brackets. We then empirically calibrate each bracket's actual tone curve against the anchor and fuse them into a 32-bit float Linear DNG.

---

## Results at a Glance

Benchmarked on a heavily stylized pink/violet 8-bit JPEG export against its unedited **Fujifilm X-T30 III 14-bit RAW** ([raw.pixls.us #8769](https://raw.pixls.us/getfile.php/8769/nice/Fujifilm%20-%20X-T30%20III%20-%2014bit%20compressed%20(3:2).RAF), CC0 1.0) — **$0.374 / photo**:

| Test | 8-bit Edited JPEG | NB3 RAW-Lite |
| :--- | :--- | :--- |
| **Highlight headroom** | 0 EV (clipped at white) | **+0.87 EV** above white |
| **Edit reversal (0 EV vs. RAW)** | ΔE 21.8 | **ΔE 13.9** (-36% color error) |
| **Shadows (+2.5 EV lift)** | ΔE 55.0 / 8.2 dB | **ΔE 33.2 / 10.1 dB** (-40% error) |
| **Sky banding (6.25× stretch)** | 4.1 eff. bits (82.5% empty bins) | **10.7 eff. bits** (2.5% empty; matches RAW's 10.6) |

![3x3 Stress Test: 8-bit JPEG vs NB3 RAW-Lite vs True RAW](docs/assets/comparison.jpg)

---

## How It Works

```mermaid
flowchart LR
    A[8-bit Edited JPEG] --> B[NB3 2K De-Edit]
    B --> C[NB3 4K 2x2 Bracket Sprite]
    C --> D[DIS Optical Flow]
    D --> E[Empirical Curve Fit]
    E --> F[Float32 Linear DNG / TIFF]
```

- **Zero-Shot De-Edit + 2×2 Exposure Sprite:** An optional 2K de-edit pass strips baked-in color grading; a single 4K API call then generates four pixel-locked exposure brackets (-3, -1.5, +1.5, +3 EV) in a borderless 2×2 grid.
- **Sub-Pixel Optical Flow:** OpenCV DIS optical flow (or pyramidal Lucas-Kanade in the browser Web Worker) aligns each bracket onto the anchor with clipped-region damping.
- **Empirical Curve Calibration:** Prompted EV ≠ real EV (asking for -3 / -1.5 / +1.5 / +3 EV measured -1.61 / -0.67 / -0.10 / +1.02 EV). Fitting monotonic per-channel curves on well-exposed midtones (40–215) eliminates seams and halos.
- **32-bit Float HDR Fusion & Linear DNG:** Blends midtones (dithering away 8-bit quantization) while handing clipped highlights and crushed shadows to the calibrated brackets, exporting a Lightroom-compatible uncompressed DNG 1.4 (`LinearRaw`, float32).

---

## CLI Quickstart

```bash
git clone https://github.com/ryocown/raw-lite-nb3.git && cd raw-lite-nb3
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env   # add GEMINI_API_KEY=...

# 1. Reconstruct 32-bit float Linear DNG + TIFF
raw-lite run photo.jpg -o output/ --deedit --size 4K

# 2. Optional: benchmark against original camera RAW
raw-lite benchmark --jpeg photo.jpg --raw-lite output/raw_lite.tif --dng output/raw_lite.dng --raw original.RAF -o output/benchmark/

# 3. Optional: pack assets for the GitHub Pages interactive darkroom
raw-lite prepare-demo --jpeg photo.jpg --raw-lite output/raw_lite.tif --out-dir docs --max-edge 960
```

---

## Cost & Caveats

| Resolution | 1K | 2K | 4K (Default Sprite) | 8K (Experimental) |
| :--- | :---: | :---: | :---: | :---: |
| **Standard API** | ~$0.067 | ~$0.134 | ~$0.240 | ~$0.340 |
| **Batch API (-50%)** | ~$0.034 | ~$0.067 | ~$0.120 | ~$0.170 |

Typical run: **$0.374 / photo** (2K de-edit + 4K 2×2 sprite) or **$0.441** with optional 1K depth map.

- **Generative reconstruction ≠ sensor truth:** Clipped clouds and crushed shadows are plausibly synthesized, not physically recovered photons — great for photography, not for forensics.
- **Extreme stretches:** Aggressive +2.5 EV shadow pushes can show subtle generative micro-grain compared to base-ISO 14-bit RAW.
- **Browser 8K mode:** Experimental 8K sprite fusion uses ~500 MB+ RAM in-browser and may crash mobile tabs (4K default is recommended).

---

## Prior Art & Attribution

- **Prior Art:** LinearGen (CVPR 2026), BracketDiffusion (Eurographics 2025), LEDiff (CVPR 2025), X2HDR (NeurIPS 2026), and Google AI Studio's Nano Banana 3 Visual Perception guide.
- **Demo Sample:** [raw.pixls.us #8769](https://raw.pixls.us/getfile.php/8769/nice/Fujifilm%20-%20X-T30%20III%20-%2014bit%20compressed%20(3:2).RAF) — Fujifilm X-T30 III + Tamron 17–70mm f/2.8 (ISO 320, 1/320s, f/5.0, uploaded 2025-12-01), dedicated to the public domain under [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).
- **License:** [MIT](LICENSE)
