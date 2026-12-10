# RAW-Lite NB3

**Zero-shot 8-bit JPEG to 32-bit Float Linear DNG ("RAW-Lite") reconstruction using Nano Banana 3 (`gemini-nano-banana-3`), optical flow alignment, and empirical exposure fusion.**

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](pyproject.toml)
[![Model: Nano Banana 3](https://img.shields.io/badge/Model-gemini--nano--banana--3-orange.svg)](#cost-breakdown)
[![Output: 32-bit Float Linear DNG](https://img.shields.io/badge/Output-32--bit%20Float%20Linear%20DNG-green.svg)](#architecture--pipeline)

> **[Launch Interactive Darkroom & BYOK Browser App (GitHub Pages)](./docs/index.html)** *(enable GitHub Pages from `/docs` on `main` to host live)* — explore the bundled CC0 1.0 Fujifilm X-T30 III 3-way HDR demo immediately, or drop any JPEG with your own Gemini API key to generate, grade, and download a real 32-bit Float Linear DNG directly in your browser with zero backend.

---

## 100% Client-Side BYOK Browser App (`docs/`)

No Python install or server required. The static web app in `docs/` runs the entire RAW-Lite pipeline **100% client-side in your browser** (pure zero-build ES modules hosted straight from GitHub Pages):

- **Bring Your Own Key (BYOK) & Zero Backend:** Drop any JPEG and paste your Gemini API key. Your key stays strictly in browser memory (never written to `localStorage` or sent to any third-party proxy) and calls `generativelanguage.googleapis.com` directly from your browser.
- **In-Browser De-Edit & 2×2 Bracket Engine (`docs/engine/nb3_client.js`):** Runs the optional 2K neutral de-edit pass and 2K/4K 2×2 exposure bracket sprite sheet, slices the 4 brackets locally, and shows a live preview strip with measured EV stops.
- **Web Worker Optical Flow & Float32 Fusion (`docs/engine/optical_flow.js`, `fuse_worker.js`):** Performs coarse-to-fine pyramidal dense optical flow, empirical monotonic per-channel curve calibration, and 32-bit float HDR radiance fusion off the main thread.
- **Live Mini-Lightroom Darkroom:** Drag real-time **Exposure**, **Highlights**, **Shadows**, **White Balance**, **6.25× Banding Stress Test**, **3× Loupe**, and **Clipped-Pixel Overlay** sliders over a split-screen wipe comparator with a live RGB histogram.
- **Direct Browser Linear DNG & 32-bit TIFF Export (`docs/engine/dng_writer.js`):** Pure-JS `DataView` encoder downloads a valid, Lightroom-compatible **32-bit Float Linear DNG (`.dng`)** or **32-bit Linear TIFF (`.tif`)** directly from browser memory — works for both the built-in synthetic demo and your own BYOK photos.

---

## Visual Comparison

### 0 EV Edit-Reversal & Scene-Linear Recovery
![Original CC0 RAW vs Stylized 8-bit JPEG vs Recovered NB3 RAW-Lite](docs/assets/triptych.jpg)

### Lightroom Stress-Test Matrix (0 EV, -2.5 EV Highlights, +2.5 EV Shadows)
![3x3 Stress Test: 8-bit JPEG vs NB3 RAW-Lite vs True RAW](docs/assets/comparison.jpg)

*Public CC0 1.0 benchmark: heavily stylized pink/violet 8-bit JPEG export vs. NB3 RAW-Lite 32-bit Float Linear DNG vs. original unedited Fujifilm X-T30 III 14-bit RAW ([raw.pixls.us #8769](https://raw.pixls.us/getfile.php/8769/nice/Fujifilm%20-%20X-T30%20III%20-%2014bit%20compressed%20(3:2).RAF), CC0 1.0 Public Domain).*

---

## The Problem & Core Idea

Every photographer has hit the **8-bit JPEG wall** in Lightroom or Camera Raw:
- Pull **Highlights** down by -2.5 EV and clipped clouds turn into flat gray pancakes (`255/255` has zero headroom above `1.0`).
- Push **Shadows** up by +2.5 EV and crushed blacks dissolve into blocky macro-artifacts and posterized noise.
- Stretch a smooth twilight sky or shift **White Balance** by ±2000K and 8-bit quantization explodes into harsh comb-tooth **color banding** (only ~80–90 unique tonal levels in a narrow sky window).
- Worse, if a JPEG already has a **stylized color grade or split-tone baked in**, simple curves cannot undo the shift cleanly without wrecking skin tones or highlights.

### Why Can't Nano Banana 3 Just Output a 16-bit RAW?

Nano Banana 3 (`gemini-nano-banana-3`) is remarkably strong at zero-shot visual perception and inverse rendering, but its image decoder only outputs **8-bit sRGB PNG/JPEG** (`0–255` per channel). Asking an 8-bit decoder for "16-bit HDR" directly still clips at `255` and quantizes to 256 levels.

### The Trick: "RGB Contract" Exposure Bracketing + Empirical Fusion

Instead of fighting the 8-bit ceiling in a single image, **RAW-Lite NB3** treats Nano Banana 3 like a virtual camera shutter:

1. **Neutral De-Edit Pass (optional, 2K):** Ask NB3 to analyze and revert baked-in stylized grading, white balance shifts, and S-curves back to an ungraded straight-out-of-camera 0 EV reference.
2. **Zero-Shot 2×2 Exposure Bracket Sprite Sheet (4K):** In a **single 4K API call**, generate a seamless, borderless 2×2 contact sheet of four exposure brackets (`-3.0 EV`, `-1.5 EV`, `+1.5 EV`, `+3.0 EV`) locked to the exact scene geometry — yielding four ~2K brackets (`1664×2496` each) at a fraction of the cost of 4 separate calls.
3. **Sub-Pixel Optical Flow Alignment:** Align every bracket back onto the 0 EV anchor using OpenCV DIS optical flow (with clipped-region damping so blown skies don't pull edges).
4. **Empirical Transfer Curve Calibration:** *Never trust the prompt's nominal EV numbers.* Measure each bracket's actual monotonic per-channel transfer curve against well-exposed midtones in the linearized anchor.
5. **32-bit Float HDR Fusion & Linear DNG Export:** Fuse midtones (anchor + near-EV dithering to shatter 8-bit quantization), clipped highlights (smooth handoff to negative-EV brackets extending radiance cleanly above `1.0`), and crushed shadows (handoff to positive-EV brackets) into an uncompressed **IEEE float32 Linear TIFF** and a Lightroom-compatible **32-bit Float Linear DNG** (`DNG 1.4`, `PhotometricInterpretation=34892 LinearRaw`).

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["8-bit Edited JPEG<br/>(0 EV Anchor)"] --> B["NB3 2K De-Edit<br/>(Optional Neutral 0 EV)"]
    B --> C["NB3 4K 2x2 Sprite Sheet<br/>(-3, -1.5, +1.5, +3 EV)"]
    A -.-> D["NB3 1K Depth Pass<br/>(Optional Inferno RGB)"]
    C --> E["Slice 4x ~2K Brackets"]
    E --> F["DIS Optical Flow<br/>Sub-Pixel Alignment"]
    B --> F
    F --> G["Empirical Per-Channel<br/>Transfer Curve Fitting"]
    G --> H["32-bit Float Linear<br/>HDR Radiance Fusion"]
    H --> I["raw_lite.tif<br/>(Float32 Linear sRGB)"]
    H --> J["raw_lite.dng<br/>(DNG 1.4 LinearRaw)"]
```

### Why Empirical Curve Fitting Beats Trusting Prompt EV Numbers

Generative image models do not have a calibrated mechanical shutter. When you prompt for `-3.0 EV`, `-1.5 EV`, `+1.5 EV`, and `+3.0 EV`, the model produces *monotonically ordered* exposure steps, but with compressed effective stops and subtle per-channel color shifts:

| Prompted Target | Measured Effective EV (`raw.pixls.us #8769`) | Why Calibration Matters |
| :--- | :---: | :--- |
| `-3.0 EV` | **-1.61 EV** (R -1.61, G -1.61, B -1.57) | Assuming `-3.0 EV` would over-scale sky radiance by >2.6× and create highlight halos. |
| `-1.5 EV` | **-0.67 EV** (R -0.59, G -0.67, B -0.73) | Empirical midtone fitting (`40–215`) locks the exact per-channel gain and tone curve. |
| `+1.5 EV` | **-0.10 EV** (R -0.09, G -0.10, B -0.11) | Near-0 EV bracket naturally dithers away 8-bit midtone quantization without blowing highlights. |
| `+3.0 EV` | **+1.02 EV** (R +0.96, G +1.02, B +1.05) | Recovers shadow detail cleanly without lifting the noise floor artificially. |

By sampling only well-exposed midtone pixels (`40–215` in both anchor and bracket) and fitting a smooth monotonic per-channel transfer function back to linearized sRGB, fusion seams disappear cleanly.

---

## Photographer-Friendly Results

Public CC0 1.0 benchmark: **stylized pink/violet 8-bit JPEG export** (desert red-rock peaks at golden hour) benchmarked against its **original unedited Fujifilm X-T30 III 14-bit RAW** (`raw.pixls.us #8769`):

| Metric | 8-bit Edited JPEG | NB3 RAW-Lite (Float32 DNG) | Unedited Fujifilm RAW | Photographer Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Highlight Headroom (> 1.0)** | `0.00 EV` (hard-clipped at `1.0`) | **+0.87 EV** (peak `1.831`) | Native 14-bit headroom | Recovers blue sky & cloud gradient (`+1.45 dB` PSNR, ΔE `15.32 → 11.06` at `-2.5 EV`). |
| **Edit-Reversal (0 EV vs. True RAW)** | ΔE `21.81`, PSNR `16.39 dB` | **ΔE `13.90` (-36%)**, PSNR `17.35 dB` | Ground truth (`0.00`) | Reverts stylized pink/violet sky & magenta cast back to natural blue sky & neutral asphalt. |
| **Shadow Lift (+2.5 EV)** | ΔE `55.03`, PSNR `8.18 dB` | **ΔE `33.24` (-40%)**, PSNR `10.10 dB` | Ground truth | `+1.92 dB` cleaner shadow recovery without purple shadow color shift. |
| **Smooth Sky Bit Depth (6.25× stretch)** | `4.05 bits/ch` (`82.5%` comb banding) | **10.69 bits/ch (`2.5%` empty bins)** | `10.60 bits/ch` | Eliminates 8-bit sky posterization under steep Lightroom contrast curves. |
| **White Balance Stress (±2000K)** | ΔE `21.98` (+2000K) / `24.51` (-2000K) | **ΔE `14.29` (+2000K) / `14.98` (-2000K)** | Ground truth | Survives aggressive temperature swings without channel clipping. |
| **Alignment & Compatibility** | Native JPEG | **Valid DNG 1.4 LinearRaw float32** (`0.8–2.8 px` flow) | Native `.RAF` | Passes `exiftool`, `tifffile`, and `rawpy`/LibRaw (`RawType.Stack`, 0 NaNs/Infs). |
| **API Cost (Standard)** | — | **$0.374 / photo** (2K de-edit + 4K 2×2 sprite) | — | Runs end-to-end in ~75s (`~$0.19` via 50% Batch API). |

---

## Cost Breakdown

Estimated Gemini Developer API costs for `gemini-nano-banana-3` (Standard vs. 50% Batch API pricing):

| Resolution | 1K | 2K | 4K | 8K (Mixed-Res Trick*) |
| :--- | :---: | :---: | :---: | :---: |
| **Single Call (Standard)** | ~$0.067 | ~$0.134 | ~$0.240 | ~$0.480 |
| **Single Call (Batch -50%)** | ~$0.034 | ~$0.067 | ~$0.120 | ~$0.240 |

**Typical Full RAW-Lite Run (~$0.44 / photo, Standard API):**
- 2K Neutral De-Edit Pass (`1664×2496`): **~$0.134**
- 4K 2×2 Exposure Bracket Sprite Sheet (`3328×4992` → four `1664×2496` brackets): **~$0.240**
- 1K Inferno Metric Depth Map (`832×1248`, optional): **~$0.067**
- **Total:** **~$0.441 / photo** (or **~$0.374** without depth, **~$0.22** via Batch API).

*\*The Mixed-Res 8K Trick:* Because human vision is far less sensitive to spatial resolution in blown highlights and deep shadows than in midtones, you can keep a sharp high-res (e.g., 4K–8K) anchor for midtone luminance detail while generating the 2×2 exposure bracket sprite sheet at 4K (four 2K brackets) and upsampling only the recovered highlight/shadow radiance deltas onto the full-resolution anchor.

---

## Honest Limitations & Caveats

RAW-Lite NB3 is a **generative HDR reconstruction**, not a time machine to your camera's physical sensor:

- **Hallucination vs. Sensor Ground Truth:** In regions that were 100% clipped (`255`) or completely black (`0`) in the input JPEG, the true photon count is gone forever. NB3 synthesizes *plausible, physically consistent* cloud structure, skin tones, and fabric folds — great for editorial, travel, and personal photography, but unsuitable for forensic or scientific imaging.
- **Compressed Bracket Range:** Prompting `-3/+3 EV` currently yields ~`-1.3/+1.1 EV` effective range in a single 2×2 sheet (~`+0.53 EV` highlight headroom above `1.0`). Extreme 5-stop backlit scenes still benefit from a true multi-shot camera RAW.
- **Subtle Grain Under Extreme Stretches:** Under aggressive `+2.5 EV` shadow lifts, slight generative micro-texture can appear compared to clean base-ISO 14-bit RAW files.
- **Slight Drift in Clipped/Crushed Zones:** Midtones stay sub-pixel locked (`0.18 px` median), while completely featureless clipped sky or crushed black silhouettes can exhibit `2–3 px` optical-flow softness (damped to prevent edge halos).

---

## Quickstart & CLI Usage

### 1. Install

```bash
git clone https://github.com/<your-username>/raw-lite-nb3.git
cd raw-lite-nb3
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Optional (recommended for full DNG tag verification): install `exiftool` (`sudo apt install libimage-exiftool-perl` or `brew install exiftool`).

### 2. Configure API Key

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=your_api_key_here
chmod 600 .env
```

### 3. Convert an 8-bit JPEG to 32-bit Float Linear DNG + TIFF

```bash
# Full pipeline: 2K neutral de-edit + 4K 2x2 exposure brackets + DIS optical flow + float32 DNG/TIFF
raw-lite run path/to/photo.jpg -o output/ --deedit --deedit-size 2K --size 4K --depth
```

You can also invoke via `python -m raw_lite` or re-run fusion/export without calling the API again using `--skip-brackets --manifest output/brackets/manifest.json`.

Outputs in `output/`:
- `raw_lite.dng` — Lightroom / Camera Raw compatible 32-bit float Linear DNG (`PhotometricInterpretation=34892`)
- `raw_lite.tif` — 32-bit float Linear sRGB TIFF
- `fusion_summary.json` — measured effective EVs, alignment stats, and HDR peak radiance
- `diag_hdr_map.png`, `diag_weights.png`, `diag_alignment.png` — visual diagnostics

### 4. Benchmark Against Ground-Truth RAW (Optional)

If you have the matching original camera RAW (`.ARW`, `.CR3`, `.NEF`, `.DNG`):

```bash
raw-lite benchmark \
  --jpeg path/to/edited.jpg \
  --raw-lite output/raw_lite.tif \
  --dng output/raw_lite.dng \
  --raw path/to/original.ARW \
  -o output/benchmark/
```

### 5. Swap Your Own Photo Into the Interactive Web Demo

The interactive darkroom in `docs/` ships with the real CC0 1.0 Fujifilm X-T30 III 3-way HDR demo (`docs/assets/input_jpeg.jpg`, `raw_lite.bin`, `true_raw.bin`) ready to grade out of the box (and automatically falls back to a built-in procedural HDR seascape if assets are omitted). To pack your own photo into the GitHub Pages demo (`uint16_log_bin` HDR assets + `docs/demo_manifest.json`):

```bash
raw-lite prepare-demo \
  --jpeg path/to/public_photo.jpg \
  --raw-lite output/raw_lite.tif \
  --out-dir docs \
  --max-edge 960 \
  --title "My Sunset Scene"
```

Then serve `docs/` locally (`python3 -m http.server -d docs 8080`) or push to GitHub Pages.

---

## Prior Art & References

RAW-Lite NB3 builds on ideas from recent generative HDR and single-image inverse tone-mapping research, adapted to zero-shot frontier image generation:

- **LinearGen** (CVPR 2026) — *Learning Scene-Linear Image Generation and Inverse Tone Mapping*
- **BracketDiffusion** (Eurographics 2025) — *Exposure Bracket Synthesis via Diffusion Models for Single-Image HDR*
- **LEDiff** (CVPR 2025) — *Latent Exposure Diffusion for High Dynamic Range Reconstruction*
- **X2HDR** (NeurIPS 2026) — *Generalist Single-Image to HDR Radiance Field Estimation*
- **Google AI Studio** — *Nano Banana 3 Visual Perception & RGB Contract Prompting Guide*

---

## Sample Photo Attribution

The bundled public demo and benchmark images are derived from a **CC0 1.0 Universal (Public Domain Dedication)** RAW sample from the [raw.pixls.us](https://raw.pixls.us/) Raw Samples Repository:

- **Source:** [raw.pixls.us — ID #8769](https://raw.pixls.us/getfile.php/8769/nice/Fujifilm%20-%20X-T30%20III%20-%2014bit%20compressed%20(3:2).RAF) (uploaded `2025-12-01`)
- **Camera / Lens:** Fujifilm X-T30 III + Tamron 17–70mm f/2.8 Di III-A VC RXD (`ISO 320, 1/320s, f/5.0, 14-bit compressed RAF`)
- **License:** [CC0 1.0 Universal (Public Domain)](https://creativecommons.org/publicdomain/zero/1.0/)

---

## License

MIT License — see [LICENSE](LICENSE).
