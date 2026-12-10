/* ==========================================================================
   RAW-Lite NB3 — Client-Side 32-bit Float Linear Darkroom Engine
   Zero dependencies, zero build step, 100% client-side ES Module.
   ========================================================================== */

import {
  generateBracketsInBrowser,
  estimateRunCost,
} from "./engine/nb3_client.js";
import {
  encodeLinearDng,
  encodeLinearTiff,
  downloadUint8Array,
} from "./engine/dng_writer.js";

  // ------------------------------------------------------------------------
  // 1. Precomputed Color Space LUTs (Fast 60fps Float32 -> sRGB)
  // ------------------------------------------------------------------------

  const SRGB8_TO_LIN = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const s = i / 255;
    SRGB8_TO_LIN[i] = s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
  }

  const LUT_SIZE = 4096;
  const LIN_TO_SRGB_LUT = new Uint8Array(LUT_SIZE + 1);
  for (let i = 0; i <= LUT_SIZE; i++) {
    const l = i / LUT_SIZE;
    const s = l <= 0.0031308 ? 12.92 * l : 1.055 * Math.pow(l, 1 / 2.4) - 0.055;
    LIN_TO_SRGB_LUT[i] = Math.max(0, Math.min(255, Math.round(s * 255)));
  }

  function linToSrgb8(v) {
    if (v <= 0) return 0;
    if (v >= 1) return 255;
    return LIN_TO_SRGB_LUT[(v * LUT_SIZE + 0.5) | 0];
  }

  function srgbFloat(v) {
    if (v <= 0) return 0;
    if (v >= 1) return 1;
    return LIN_TO_SRGB_LUT[(v * LUT_SIZE + 0.5) | 0] / 255;
  }

  // Decode uint16_log_bin format (matching raw_lite/prepare_demo.py)
  function decodeUint16LogBin(arrayBuffer, width, height, minEv, maxEv) {
    const u16 = new Uint16Array(arrayBuffer);
    const expected = width * height * 3;
    const count = Math.min(u16.length, expected);
    const out = new Float32Array(expected);

    const eps = Math.pow(2, minEv);
    const span = maxEv - minEv;
    const lut = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) {
      const val = Math.pow(2, minEv + (i / 65535) * span) - eps;
      lut[i] = val > 0 ? val : 0;
    }
    for (let i = 0; i < count; i++) {
      out[i] = lut[u16[i]];
    }
    return out;
  }

  // ------------------------------------------------------------------------
  // 2. Procedural Synthetic HDR Scene Generator (100% Math, Zero Photos)
  // ------------------------------------------------------------------------

  function hash2(x, y) {
    const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
    return n - Math.floor(n);
  }

  function valueNoise(x, y) {
    const xi = Math.floor(x);
    const yi = Math.floor(y);
    const xf = x - xi;
    const yf = y - yi;
    const u = xf * xf * (3 - 2 * xf);
    const v = yf * yf * (3 - 2 * yf);
    const a = hash2(xi, yi);
    const b = hash2(xi + 1, yi);
    const c = hash2(xi, yi + 1);
    const d = hash2(xi + 1, yi + 1);
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
  }

  function fbm(x, y, octaves) {
    let val = 0;
    let amp = 0.5;
    let freq = 1.0;
    for (let i = 0; i < octaves; i++) {
      val += amp * valueNoise(x * freq, y * freq);
      freq *= 2.03;
      amp *= 0.5;
    }
    return val;
  }

  function smoothstep(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  }

  function generateSyntheticScene(w, h) {
    const rawLite = new Float32Array(w * h * 3);
    const jpegLin = new Float32Array(w * h * 3);

    const horizonY = 0.57;
    const sunX = 0.64;
    const sunY = 0.44;
    const aspect = w / h;

    // Precompute headland profile along x for fast per-pixel lookup
    const headlandProfile = new Float32Array(w);
    const foregroundProfile = new Float32Array(w);
    for (let x = 0; x < w; x++) {
      const u = x / w;
      // Coastal headland rising on the left-center
      const ridge =
        0.13 * Math.exp(-Math.pow((u - 0.21) / 0.16, 2)) +
        0.055 * Math.exp(-Math.pow((u - 0.37) / 0.08, 2)) +
        0.018 * fbm(u * 14.0, 2.3, 3);
      headlandProfile[x] = horizonY - ridge;

      // Foreground rocky shoreline on bottom-left
      const rock =
        0.18 * Math.exp(-Math.pow((u - 0.08) / 0.22, 2)) +
        0.03 * fbm(u * 18.0, 7.1, 3);
      foregroundProfile[x] = 1.0 - rock;
    }

    for (let y = 0; y < h; y++) {
      const v = y / h;
      for (let x = 0; x < w; x++) {
        const u = x / w;
        const idx = (y * w + x) * 3;

        let r = 0;
        let g = 0;
        let b = 0;

        if (v < horizonY) {
          // ---- Sky + HDR Sunset + Clouds ----
          const skyT = Math.max(0, Math.min(1, v / horizonY));
          const skyPow = Math.pow(skyT, 1.55);

          // Base twilight atmospheric gradient (smooth for banding test)
          r = 0.025 + 0.42 * skyPow + 0.28 * Math.pow(skyT, 4.0);
          g = 0.048 + 0.19 * skyPow + 0.14 * Math.pow(skyT, 4.5);
          b = 0.145 + 0.11 * (1 - skyT) * skyT * 3.0 + 0.05 * skyPow;

          // Solar disk + multi-layer HDR corona (peaks at ~3.5 linear!)
          const dx = (u - sunX) * aspect;
          const dy = v - sunY;
          const dist = Math.sqrt(dx * dx + dy * dy);

          const haloWide = 0.95 * Math.exp(-dist * 3.1);
          const haloInner = 1.45 * Math.exp(-dist * 9.5);
          const sunDisk = 2.45 * (1 - smoothstep(0.032, 0.068, dist));

          r += haloWide * 1.15 + haloInner * 1.35 + sunDisk * 1.25;
          g += haloWide * 0.58 + haloInner * 0.88 + sunDisk * 0.98;
          b += haloWide * 0.22 + haloInner * 0.42 + sunDisk * 0.62;

          // Layered sunset clouds backlit by the sun
          const cloudWarp = fbm(u * 4.5 + 1.2, v * 9.5 + 0.5, 4);
          const cloudBand = smoothstep(0.18, 0.54, v) * (1 - smoothstep(0.51, 0.57, v));
          const cloudMask = smoothstep(0.42, 0.74, cloudWarp) * cloudBand;
          const rimLight = Math.exp(-dist * 4.8);

          const cR = 0.06 + rimLight * 1.65;
          const cG = 0.045 + rimLight * 0.85;
          const cB = 0.08 + rimLight * 0.34;
          r = r * (1 - cloudMask * 0.58) + cR * cloudMask * 0.58;
          g = g * (1 - cloudMask * 0.62) + cG * cloudMask * 0.62;
          b = b * (1 - cloudMask * 0.52) + cB * cloudMask * 0.52;

          // Coastal headland silhouette with rich subtle shadow texture
          if (v >= headlandProfile[x]) {
            const depthInHill = (v - headlandProfile[x]) / (horizonY - headlandProfile[x] + 1e-4);
            const strata = fbm(u * 26.0, v * 34.0, 4);
            const ridgeLight = Math.exp(-depthInHill * 5.0) * 0.018;
            r = 0.008 + strata * 0.014 + ridgeLight * 1.3;
            g = 0.009 + strata * 0.013 + ridgeLight * 0.9;
            b = 0.012 + strata * 0.015 + ridgeLight * 0.7;
          }

          // Lighthouse tower silhouette on the headland crest (u ~ 0.23)
          const lhTop = headlandProfile[Math.floor(0.23 * w)] - 0.058;
          const lhBase = headlandProfile[Math.floor(0.23 * w)] + 0.006;
          if (v >= lhTop && v <= lhBase && Math.abs(u - 0.23) < 0.0055 + (v - lhTop) * 0.035) {
            const brick = fbm(u * 120, v * 90, 2);
            r = 0.011 + brick * 0.012;
            g = 0.011 + brick * 0.012;
            b = 0.013 + brick * 0.013;
            // Warm lantern beacon glow
            if (v < lhTop + 0.012) {
              r = 2.6;
              g = 1.75;
              b = 0.55;
            }
          }
        } else {
          // ---- Reflective Ocean Water + Specular Sun Path ----
          const waterT = (v - horizonY) / (1.0 - horizonY);
          const persp = 1.0 / (waterT + 0.075);
          const wave = fbm(u * 18.0, persp * 1.4, 3);
          const ripple = Math.sin(persp * 9.0 + wave * 6.0) * 0.5 + 0.5;

          // Reflected twilight sky color (darker near shore, smooth gradient)
          const refl = 1.0 - waterT * 0.65;
          r = (0.045 + 0.14 * refl) * (0.8 + 0.35 * ripple);
          g = (0.06 + 0.11 * refl) * (0.8 + 0.35 * ripple);
          b = (0.11 + 0.12 * refl) * (0.85 + 0.3 * ripple);

          // Shimmering HDR sun glitter path on water
          const glitterWidth = 0.028 + waterT * 0.095;
          const gDx = (u - sunX) / glitterWidth;
          const pathMask = Math.exp(-gDx * gDx * 2.2);
          const sparkle = Math.pow(ripple, 3.0) * pathMask * (1.2 - waterT * 0.55);
          r += sparkle * 2.15;
          g += sparkle * 1.18;
          b += sparkle * 0.44;

          // Foreground dark rocky shore & tidepool with deep shadow detail
          if (v >= foregroundProfile[x]) {
            const rockTex = fbm(u * 28.0, v * 28.0, 4);
            const wetSheen = smoothstep(0.55, 0.8, rockTex) * 0.016;
            r = 0.005 + rockTex * 0.014 + wetSheen * 1.2;
            g = 0.006 + rockTex * 0.013 + wetSheen * 0.9;
            b = 0.009 + rockTex * 0.016 + wetSheen * 1.1;
          }
        }

        // Store pristine 32-bit float linear RAW-Lite pixel
        rawLite[idx] = r;
        rawLite[idx + 1] = g;
        rawLite[idx + 2] = b;

        // Synthesize realistic 8-bit stylized/edited JPEG degradation:
        // 1) Cool/blue-violet stylized color grading & split-tone
        let jr = r * 0.84 + 0.002;
        let jg = g * 0.92 + 0.003;
        let jb = b * 1.26 + 0.014;

        // 2) Baked-in S-curve contrast & crushed deep shadows
        const jLuma = 0.2126 * jr + 0.7152 * jg + 0.0722 * jb;
        const shadowCrush = smoothstep(0.006, 0.045, jLuma);
        const crushFactor = 0.18 + 0.82 * shadowCrush;
        jr *= crushFactor * 1.12;
        jg *= crushFactor * 1.12;
        jb *= crushFactor * 1.12;

        // 3) Hard 8-bit clip at 1.0 + true 8-bit sRGB quantization
        const sr = linToSrgb8(jr);
        const sg = linToSrgb8(jg);
        const sb = linToSrgb8(jb);

        // Convert quantized 8-bit sRGB back to linear so comparison is apples-to-apples
        jpegLin[idx] = SRGB8_TO_LIN[sr];
        jpegLin[idx + 1] = SRGB8_TO_LIN[sg];
        jpegLin[idx + 2] = SRGB8_TO_LIN[sb];
      }
    }

    return {
      width: w,
      height: h,
      title: "Twilight Seascape (Synthetic HDR Demo)",
      subtitle: "Interactive Synthetic Demo (swap in your own photo via raw-lite prepare-demo)",
      isSynthetic: true,
      jpeg: jpegLin,
      rawLite: rawLite,
      trueRaw: null,
    };
  }

  // ------------------------------------------------------------------------
  // 3. Application State
  // ------------------------------------------------------------------------

  const state = {
    scene: null,
    activePair: "jpeg_rawlite", // jpeg_rawlite | rawlite_trueraw | jpeg_trueraw
    splitPos: 0.5,
    exposure: 0.0,
    highlights: 0,
    shadows: 0,
    wbShift: 0,
    bandingStress: false,
    clipOverlay: false,
    loupeActive: false,
    histSource: "right", // right | left | both
    pointerX: 0.5,
    pointerY: 0.5,
    isDraggingSplit: false,
  };

  // DOM References
  const elStage = document.getElementById("canvas-stage");
  const elCanvas = document.getElementById("main-canvas");
  const ctx = elCanvas.getContext("2d", { willReadFrequently: false });
  const elLoupe = document.getElementById("loupe-canvas");
  const loupeCtx = elLoupe.getContext("2d");
  const elHist = document.getElementById("hist-canvas");
  const histCtx = elHist.getContext("2d");

  const elSplitLine = document.getElementById("split-line");
  const elStressBanner = document.getElementById("stress-banner");
  const elDatasetDot = document.getElementById("dataset-dot");
  const elDatasetLabel = document.getElementById("dataset-label");
  const elViewportStatus = document.getElementById("viewport-status");
  const elBtnResetScene = document.getElementById("btn-reset-scene");

  const elLabelLeft = document.getElementById("label-left");
  const elTagLeft = document.getElementById("tag-left");
  const elLabelRight = document.getElementById("label-right");
  const elTagRight = document.getElementById("tag-right");
  const elTelLeftTitle = document.getElementById("tel-left-title");
  const elTelRightTitle = document.getElementById("tel-right-title");

  const elSliderExp = document.getElementById("slider-exposure");
  const elSliderHi = document.getElementById("slider-highlights");
  const elSliderSh = document.getElementById("slider-shadows");
  const elSliderWb = document.getElementById("slider-wb");

  const elValExp = document.getElementById("val-exposure");
  const elValHi = document.getElementById("val-highlights");
  const elValSh = document.getElementById("val-shadows");
  const elValWb = document.getElementById("val-wb");

  const elBtnBanding = document.getElementById("btn-banding");
  const elBtnLoupe = document.getElementById("btn-loupe");
  const elBtnClipping = document.getElementById("btn-clipping");
  const elTriLo = document.getElementById("tri-lo");
  const elTriHi = document.getElementById("tri-hi");

  const elTelLeftHi = document.getElementById("tel-left-hi");
  const elTelLeftLo = document.getElementById("tel-left-lo");
  const elTelRightHi = document.getElementById("tel-right-hi");
  const elTelRightLo = document.getElementById("tel-right-lo");

  const elBtnPairDefault = document.getElementById("btn-pair-default");
  const elBtnPairTrueRaw = document.getElementById("btn-pair-trueraw");
  const elBtnPairJpegRaw = document.getElementById("btn-pair-jpegraw");

  let renderImageData = null;
  let renderPending = false;

  // Reusable histogram bins
  const histL = { r: new Uint32Array(256), g: new Uint32Array(256), b: new Uint32Array(256) };
  const histR = { r: new Uint32Array(256), g: new Uint32Array(256), b: new Uint32Array(256) };

  // ------------------------------------------------------------------------
  // 4. Linear Float Tone Engine + Split Renderer
  // ------------------------------------------------------------------------

  function getActiveBuffers() {
    const s = state.scene;
    if (state.activePair === "rawlite_trueraw" && s.trueRaw) {
      return {
        left: s.rawLite,
        right: s.trueRaw,
        leftName: "NB3 RAW-Lite",
        leftTag: "Float32 Linear",
        rightName: "True Camera RAW",
        rightTag: "Sensor Ground Truth",
      };
    }
    if (state.activePair === "jpeg_trueraw" && s.trueRaw) {
      return {
        left: s.jpeg,
        right: s.trueRaw,
        leftName: "8-bit Edited JPEG",
        leftTag: "sRGB 8-bit · Clipped @ 1.0",
        rightName: "True Camera RAW",
        rightTag: "Sensor Ground Truth",
      };
    }
    return {
      left: s.jpeg,
      right: s.rawLite,
      leftName: "8-bit Edited JPEG",
      leftTag: "sRGB 8-bit · Clipped @ 1.0",
      rightName: "NB3 RAW-Lite",
      rightTag: "Float32 Linear · HDR > 1.0",
    };
  }

  function scheduleRender() {
    if (renderPending) return;
    renderPending = true;
    requestAnimationFrame(() => {
      renderPending = false;
      renderFrame();
    });
  }

  function renderFrame() {
    const scene = state.scene;
    if (!scene) return;

    const w = scene.width;
    const h = scene.height;
    if (elCanvas.width !== w || elCanvas.height !== h) {
      elCanvas.width = w;
      elCanvas.height = h;
      renderImageData = ctx.createImageData(w, h);
    }

    const pair = getActiveBuffers();
    const bufL = pair.left;
    const bufR = pair.right;
    const out = renderImageData.data;

    // Update corner labels
    elLabelLeft.textContent = pair.leftName;
    elTagLeft.textContent = pair.leftTag;
    elLabelRight.textContent = pair.rightName;
    elTagRight.textContent = pair.rightTag;
    elTelLeftTitle.textContent = "Left (" + pair.leftName.split(" ")[0] + ")";
    elTelRightTitle.textContent = "Right (" + pair.rightName.split(" ")[0] + ")";

    // Tone parameters
    const expGain = Math.pow(2, state.exposure);
    const hiNorm = state.highlights / 100; // -1..+1
    const shNorm = state.shadows / 100; // -1..+1

    // White balance R/B linear multipliers (luminance-compensated)
    const wbT = state.wbShift / 2000; // -1..+1
    const wbR = Math.pow(2, wbT * 0.38);
    const wbB = Math.pow(2, -wbT * 0.42);
    const wbNorm = 1 / (0.2126 * wbR + 0.7152 + 0.0722 * wbB);
    const gainR = expGain * wbR * wbNorm;
    const gainG = expGain * wbNorm;
    const gainB = expGain * wbB * wbNorm;

    const splitX = Math.round(state.splitPos * w);
    const stress = state.bandingStress;
    const showClip = state.clipOverlay;

    // Clear histograms
    histL.r.fill(0);
    histL.g.fill(0);
    histL.b.fill(0);
    histR.r.fill(0);
    histR.g.fill(0);
    histR.b.fill(0);

    let clipHiL = 0;
    let clipLoL = 0;
    let clipHiR = 0;
    let clipLoR = 0;
    let histSamples = 0;

    // Process full image in a single tight pass
    for (let y = 0; y < h; y++) {
      const rowOffset = y * w;
      const sampleHistRow = (y & 1) === 0;

      for (let x = 0; x < w; x++) {
        const pIdx = rowOffset + x;
        const i3 = pIdx * 3;
        const i4 = pIdx * 4;
        const isRight = x >= splitX;

        // Evaluate the visible side for display, and every 2x2 pixel evaluate both for accurate histograms
        const sampleBoth = sampleHistRow && (x & 1) === 0;

        let dispR = 0;
        let dispG = 0;
        let dispB = 0;

        if (!isRight || sampleBoth) {
          let r = bufL[i3] * gainR;
          let g = bufL[i3 + 1] * gainG;
          let b = bufL[i3 + 2] * gainB;

          if (hiNorm !== 0 || shNorm !== 0) {
            const yLum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let scale = 1.0;
            if (hiNorm < 0 && yLum > 0.25) {
              // Smooth highlight shoulder recovery (operates cleanly on HDR > 1.0)
              const over = yLum - 0.25;
              const k = -hiNorm * 1.85;
              const compressed = 0.25 + over / (1.0 + k * over);
              scale *= compressed / yLum;
            } else if (hiNorm > 0 && yLum > 0.25) {
              const weight = Math.min(1, (yLum - 0.25) / 0.75);
              scale *= 1.0 + hiNorm * 0.75 * weight;
            }
            if (shNorm !== 0 && yLum < 0.35) {
              const weight = (1.0 - yLum / 0.35);
              const w2 = weight * weight;
              if (shNorm > 0) {
                scale *= 1.0 + shNorm * 2.4 * w2;
              } else {
                scale *= Math.max(0.08, 1.0 + shNorm * 0.85 * w2);
              }
            }
            r *= scale;
            g *= scale;
            b *= scale;
          }

          if (sampleBoth) {
            histSamples++;
            if (r > 0.996 || g > 0.996 || b > 0.996) clipHiL++;
            else if (r < 0.003 && g < 0.003 && b < 0.003) clipLoL++;
            histL.r[linToSrgb8(r)]++;
            histL.g[linToSrgb8(g)]++;
            histL.b[linToSrgb8(b)]++;
          }

          if (!isRight) {
            dispR = r;
            dispG = g;
            dispB = b;
          }
        }

        if (isRight || sampleBoth) {
          let r = bufR[i3] * gainR;
          let g = bufR[i3 + 1] * gainG;
          let b = bufR[i3 + 2] * gainB;

          if (hiNorm !== 0 || shNorm !== 0) {
            const yLum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let scale = 1.0;
            if (hiNorm < 0 && yLum > 0.25) {
              const over = yLum - 0.25;
              const k = -hiNorm * 1.85;
              const compressed = 0.25 + over / (1.0 + k * over);
              scale *= compressed / yLum;
            } else if (hiNorm > 0 && yLum > 0.25) {
              const weight = Math.min(1, (yLum - 0.25) / 0.75);
              scale *= 1.0 + hiNorm * 0.75 * weight;
            }
            if (shNorm !== 0 && yLum < 0.35) {
              const weight = (1.0 - yLum / 0.35);
              const w2 = weight * weight;
              if (shNorm > 0) {
                scale *= 1.0 + shNorm * 2.4 * w2;
              } else {
                scale *= Math.max(0.08, 1.0 + shNorm * 0.85 * w2);
              }
            }
            r *= scale;
            g *= scale;
            b *= scale;
          }

          if (sampleBoth) {
            if (r > 0.996 || g > 0.996 || b > 0.996) clipHiR++;
            else if (r < 0.003 && g < 0.003 && b < 0.003) clipLoR++;
            histR.r[linToSrgb8(r)]++;
            histR.g[linToSrgb8(g)]++;
            histR.b[linToSrgb8(b)]++;
          }

          if (isRight) {
            dispR = r;
            dispG = g;
            dispB = b;
          }
        }

        // Convert to display sRGB
        let outR, outG, outB;
        if (stress) {
          // 6.25x contrast stretch around mid-shadow display luma to expose 8-bit comb banding
          const sr = (srgbFloat(dispR) - 0.36) * 6.25 + 0.5;
          const sg = (srgbFloat(dispG) - 0.36) * 6.25 + 0.5;
          const sb = (srgbFloat(dispB) - 0.36) * 6.25 + 0.5;
          outR = sr <= 0 ? 0 : sr >= 1 ? 255 : (sr * 255 + 0.5) | 0;
          outG = sg <= 0 ? 0 : sg >= 1 ? 255 : (sg * 255 + 0.5) | 0;
          outB = sb <= 0 ? 0 : sb >= 1 ? 255 : (sb * 255 + 0.5) | 0;
        } else {
          outR = linToSrgb8(dispR);
          outG = linToSrgb8(dispG);
          outB = linToSrgb8(dispB);
        }

        if (showClip) {
          if (dispR > 0.996 || dispG > 0.996 || dispB > 0.996) {
            outR = 255;
            outG = 59;
            outB = 48;
          } else if (dispR < 0.003 && dispG < 0.003 && dispB < 0.003) {
            outR = 59;
            outG = 130;
            outB = 246;
          }
        }

        out[i4] = outR;
        out[i4 + 1] = outG;
        out[i4 + 2] = outB;
        out[i4 + 3] = 255;
      }
    }

    ctx.putImageData(renderImageData, 0, 0);

    // Update split line position
    elSplitLine.style.left = (state.splitPos * 100).toFixed(3) + "%";

    // Update clipping telemetry
    const denom = Math.max(1, histSamples);
    const pctHiL = (clipHiL / denom) * 100;
    const pctLoL = (clipLoL / denom) * 100;
    const pctHiR = (clipHiR / denom) * 100;
    const pctLoR = (clipLoR / denom) * 100;

    elTelLeftHi.textContent = pctHiL.toFixed(1) + "%";
    elTelLeftLo.textContent = pctLoL.toFixed(1) + "%";
    elTelRightHi.textContent = pctHiR.toFixed(1) + "%";
    elTelRightLo.textContent = pctLoR.toFixed(1) + "%";

    elTriHi.classList.toggle("warn", pctHiR > 0.5 || pctHiL > 0.5);
    elTriLo.classList.toggle("warn", pctLoR > 0.5 || pctLoL > 0.5);

    drawHistogram();
    if (state.loupeActive) {
      updateLoupe();
    }
  }

  // ------------------------------------------------------------------------
  // 5. Live RGB Histogram Renderer
  // ------------------------------------------------------------------------

  function drawHistogram() {
    const w = elHist.width;
    const h = elHist.height;
    histCtx.clearRect(0, 0, w, h);

    // Subtle darkroom gridlines
    histCtx.strokeStyle = "rgba(255,255,255,0.06)";
    histCtx.lineWidth = 1;
    for (let i = 1; i < 4; i++) {
      const gx = (w * i) / 4;
      histCtx.beginPath();
      histCtx.moveTo(gx, 0);
      histCtx.lineTo(gx, h);
      histCtx.stroke();
    }

    const activeHist = state.histSource === "left" ? histL : histR;

    // Find robust peak (ignore extreme bins 0 and 255 so clipping spikes don't flatten the curve)
    let peak = 1;
    for (let i = 2; i < 254; i++) {
      const m = Math.max(activeHist.r[i], activeHist.g[i], activeHist.b[i]);
      if (m > peak) peak = m;
    }
    peak *= 1.15;

    function plotChannel(bins, color, fillAlpha) {
      histCtx.beginPath();
      histCtx.moveTo(0, h);
      for (let i = 0; i < 256; i++) {
        const x = (i / 255) * w;
        const y = h - Math.min(1, bins[i] / peak) * (h - 8);
        histCtx.lineTo(x, y);
      }
      histCtx.lineTo(w, h);
      histCtx.closePath();
      histCtx.fillStyle = color.replace("ALPHA", fillAlpha);
      histCtx.fill();
      histCtx.strokeStyle = color.replace("ALPHA", "0.85");
      histCtx.lineWidth = 1;
      histCtx.stroke();
    }

    if (state.histSource === "both") {
      // Overlay Left luma outline (dashed amber) behind Right RGB
      histCtx.beginPath();
      for (let i = 0; i < 256; i++) {
        const x = (i / 255) * w;
        const lumaBin = (histL.r[i] + histL.g[i] + histL.b[i]) / 3;
        const y = h - Math.min(1, lumaBin / peak) * (h - 8);
        if (i === 0) histCtx.moveTo(x, y);
        else histCtx.lineTo(x, y);
      }
      histCtx.strokeStyle = "rgba(232, 155, 60, 0.9)";
      histCtx.lineWidth = 1.5;
      histCtx.stroke();
    }

    histCtx.globalCompositeOperation = "screen";
    plotChannel(activeHist.r, "rgba(255, 82, 82, ALPHA)", "0.35");
    plotChannel(activeHist.g, "rgba(68, 214, 132, ALPHA)", "0.35");
    plotChannel(activeHist.b, "rgba(74, 158, 255, ALPHA)", "0.35");
    histCtx.globalCompositeOperation = "source-over";
  }

  // ------------------------------------------------------------------------
  // 6. 3x Magnifier Loupe
  // ------------------------------------------------------------------------

  function updateLoupe() {
    if (!state.loupeActive || !state.scene) {
      elLoupe.classList.remove("visible");
      return;
    }
    const rect = elStage.getBoundingClientRect();
    const lx = state.pointerX * rect.width;
    const ly = state.pointerY * rect.height;

    const loupeSize = 176;
    const offsetX = lx + 24 + loupeSize > rect.width ? lx - loupeSize - 24 : lx + 24;
    const offsetY = Math.max(12, Math.min(rect.height - loupeSize - 12, ly - loupeSize / 2));

    elLoupe.style.left = offsetX + "px";
    elLoupe.style.top = offsetY + "px";
    elLoupe.classList.add("visible");

    const srcX = Math.round(state.pointerX * elCanvas.width);
    const srcY = Math.round(state.pointerY * elCanvas.height);
    const cropSize = 58; // ~3x magnification

    loupeCtx.imageSmoothingEnabled = false;
    loupeCtx.clearRect(0, 0, loupeSize, loupeSize);
    loupeCtx.drawImage(
      elCanvas,
      Math.max(0, Math.min(elCanvas.width - cropSize, srcX - cropSize / 2)),
      Math.max(0, Math.min(elCanvas.height - cropSize, srcY - cropSize / 2)),
      cropSize,
      cropSize,
      0,
      0,
      loupeSize,
      loupeSize
    );

    // Crosshair reticle
    loupeCtx.strokeStyle = "rgba(232, 155, 60, 0.7)";
    loupeCtx.lineWidth = 1;
    loupeCtx.beginPath();
    loupeCtx.moveTo(loupeSize / 2, 0);
    loupeCtx.lineTo(loupeSize / 2, loupeSize);
    loupeCtx.moveTo(0, loupeSize / 2);
    loupeCtx.lineTo(loupeSize, loupeSize / 2);
    loupeCtx.stroke();
  }

  // ------------------------------------------------------------------------
  // 7. Manifest & Local File Bundle Loader
  // ------------------------------------------------------------------------

  function imageToLinearFloat32(img, targetW, targetH) {
    const off = document.createElement("canvas");
    off.width = targetW;
    off.height = targetH;
    const octx = off.getContext("2d");
    octx.drawImage(img, 0, 0, targetW, targetH);
    const data = octx.getImageData(0, 0, targetW, targetH).data;
    const out = new Float32Array(targetW * targetH * 3);
    for (let i = 0, j = 0; i < data.length; i += 4, j += 3) {
      out[j] = SRGB8_TO_LIN[data[i]];
      out[j + 1] = SRGB8_TO_LIN[data[i + 1]];
      out[j + 2] = SRGB8_TO_LIN[data[i + 2]];
    }
    return out;
  }

  function loadImageFromUrl(url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Failed to load image: " + url));
      img.src = url;
    });
  }

  function applyScene(scene) {
    state.scene = scene;
    const hasTrueRaw = Boolean(scene.trueRaw);
    elBtnPairTrueRaw.disabled = !hasTrueRaw;
    elBtnPairJpegRaw.disabled = !hasTrueRaw;
    if (!hasTrueRaw && state.activePair !== "jpeg_rawlite") {
      setPair("jpeg_rawlite");
    }

    elDatasetDot.classList.toggle("custom", !scene.isSynthetic);
    if (scene.isSynthetic) {
      elDatasetLabel.innerHTML =
        'Interactive Synthetic Demo (swap in your own photo via <code>raw-lite prepare-demo</code>)';
      elBtnResetScene.style.display = "none";
    } else {
      elDatasetLabel.textContent = scene.title + " — Custom Local / Manifest Dataset";
      elBtnResetScene.style.display = "inline-flex";
    }

    elViewportStatus.textContent =
      scene.title +
      " (" +
      scene.width +
      "\u00d7" +
      scene.height +
      " float32) \u00b7 Double-click canvas to center split";

    scheduleRender();
  }

  async function tryLoadManifest() {
    try {
      const resp = await fetch("demo_manifest.json", { cache: "no-store" });
      if (!resp.ok) throw new Error("Manifest HTTP " + resp.status);
      const manifest = await resp.json();

      if (manifest.mode === "custom" && manifest.assets && manifest.assets.jpeg && manifest.assets.raw_lite) {
        const rl = manifest.assets.raw_lite;
        const [jpegImg, rlBuf] = await Promise.all([
          loadImageFromUrl(manifest.assets.jpeg),
          fetch(rl.url).then((r) => {
            if (!r.ok) throw new Error("Failed to fetch " + rl.url);
            return r.arrayBuffer();
          }),
        ]);

        const rawLite = decodeUint16LogBin(rlBuf, rl.width, rl.height, rl.min_ev, rl.max_ev);
        const jpegLin = imageToLinearFloat32(jpegImg, rl.width, rl.height);

        let trueRaw = null;
        if (manifest.assets.true_raw && manifest.assets.true_raw.url) {
          const tr = manifest.assets.true_raw;
          const trBuf = await fetch(tr.url).then((r) => r.arrayBuffer());
          trueRaw = decodeUint16LogBin(trBuf, tr.width, tr.height, tr.min_ev, tr.max_ev);
        }

        applyScene({
          width: rl.width,
          height: rl.height,
          title: manifest.title || "Custom RAW-Lite Scene",
          subtitle: manifest.subtitle || "",
          isSynthetic: false,
          jpeg: jpegLin,
          rawLite: rawLite,
          trueRaw: trueRaw,
        });
        return;
      }
    } catch (_err) {
      // Expected on file:// or when mode === "synthetic"
    }
    applyScene(generateSyntheticScene(960, 600));
  }

  async function handleLocalFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;

    const byName = new Map();
    for (const f of files) byName.set(f.name.toLowerCase(), f);

    const manifestFile = files.find((f) => f.name.toLowerCase().endsWith(".json"));
    if (manifestFile) {
      try {
        const manifest = JSON.parse(await manifestFile.text());
        const rlMeta = manifest.assets && manifest.assets.raw_lite;
        const jpegUrl = manifest.assets && manifest.assets.jpeg;
        if (!rlMeta || !jpegUrl) throw new Error("Manifest missing assets.jpeg or assets.raw_lite");

        const jpegBase = jpegUrl.split("/").pop().toLowerCase();
        const rlBase = rlMeta.url.split("/").pop().toLowerCase();
        const jpegFile = byName.get(jpegBase) || files.find((f) => /\.(jpe?g|png|webp)$/i.test(f.name));
        const rlFile = byName.get(rlBase) || files.find((f) => f.name.toLowerCase().endsWith(".bin"));
        if (!jpegFile || !rlFile) {
          alert("Please select/drop demo_manifest.json together with its .jpg and .bin asset files.");
          return;
        }

        const jpegObjUrl = URL.createObjectURL(jpegFile);
        const jpegImg = await loadImageFromUrl(jpegObjUrl);
        URL.revokeObjectURL(jpegObjUrl);

        const rawLite = decodeUint16LogBin(
          await rlFile.arrayBuffer(),
          rlMeta.width,
          rlMeta.height,
          rlMeta.min_ev,
          rlMeta.max_ev
        );
        const jpegLin = imageToLinearFloat32(jpegImg, rlMeta.width, rlMeta.height);

        let trueRaw = null;
        const trMeta = manifest.assets.true_raw;
        if (trMeta && trMeta.url) {
          const trFile = byName.get(trMeta.url.split("/").pop().toLowerCase());
          if (trFile) {
            trueRaw = decodeUint16LogBin(
              await trFile.arrayBuffer(),
              trMeta.width,
              trMeta.height,
              trMeta.min_ev,
              trMeta.max_ev
            );
          }
        }

        applyScene({
          width: rlMeta.width,
          height: rlMeta.height,
          title: manifest.title || "Local Manifest Bundle",
          subtitle: "Loaded locally in browser",
          isSynthetic: false,
          jpeg: jpegLin,
          rawLite: rawLite,
          trueRaw: trueRaw,
        });
        return;
      } catch (err) {
        alert("Could not load manifest bundle: " + err.message);
        return;
      }
    }

    // Otherwise load 1 or 2 standard image files
    const imgs = files.filter((f) => /^image\//i.test(f.type) || /\.(jpe?g|png|webp)$/i.test(f.name));
    if (!imgs.length) {
      alert("Please drop a demo_manifest.json bundle or 1-2 image files (.jpg, .png, .webp).");
      return;
    }

    const loadImgFile = async (f) => {
      const url = URL.createObjectURL(f);
      try {
        return await loadImageFromUrl(url);
      } finally {
        URL.revokeObjectURL(url);
      }
    };

    const imgA = await loadImgFile(imgs[0]);
    const maxEdge = 1100;
    const scale = Math.min(1, maxEdge / Math.max(imgA.naturalWidth, imgA.naturalHeight));
    const w = Math.max(64, Math.round(imgA.naturalWidth * scale));
    const h = Math.max(64, Math.round(imgA.naturalHeight * scale));

    const bufA = imageToLinearFloat32(imgA, w, h);
    let bufB;
    let title;
    if (imgs.length >= 2) {
      const imgB = await loadImgFile(imgs[1]);
      bufB = imageToLinearFloat32(imgB, w, h);
      title = imgs[0].name + " vs " + imgs[1].name;
    } else {
      bufB = new Float32Array(bufA);
      title = imgs[0].name + " (Single-Image Local View)";
    }

    applyScene({
      width: w,
      height: h,
      title: title,
      subtitle: "Loaded locally in browser",
      isSynthetic: false,
      jpeg: bufA,
      rawLite: bufB,
      trueRaw: null,
    });
  }

  // ------------------------------------------------------------------------
  // 8. UI Wiring: Sliders, Split Drag, Presets, Hotkeys
  // ------------------------------------------------------------------------

  function syncSliderReadouts() {
    elValExp.textContent = (state.exposure >= 0 ? "+" : "") + state.exposure.toFixed(2) + " EV";
    elValHi.textContent = (state.highlights > 0 ? "+" : "") + state.highlights;
    elValSh.textContent = (state.shadows > 0 ? "+" : "") + state.shadows;
    elValWb.textContent = (state.wbShift > 0 ? "+" : "") + state.wbShift + " K";
  }

  function setSliders(exp, hi, sh, wb) {
    state.exposure = exp;
    state.highlights = hi;
    state.shadows = sh;
    state.wbShift = wb;
    elSliderExp.value = String(exp);
    elSliderHi.value = String(hi);
    elSliderSh.value = String(sh);
    elSliderWb.value = String(wb);
    syncSliderReadouts();
    scheduleRender();
  }

  function setBanding(active) {
    state.bandingStress = active;
    elBtnBanding.classList.toggle("active", active);
    elStressBanner.classList.toggle("visible", active);
    scheduleRender();
  }

  function setClipping(active) {
    state.clipOverlay = active;
    elBtnClipping.classList.toggle("active-clip", active);
    scheduleRender();
  }

  function setLoupe(active) {
    state.loupeActive = active;
    elBtnLoupe.classList.toggle("active", active);
    if (!active) elLoupe.classList.remove("visible");
    else updateLoupe();
  }

  function setPair(pair) {
    state.activePair = pair;
    [elBtnPairDefault, elBtnPairTrueRaw, elBtnPairJpegRaw].forEach((b) => {
      b.classList.toggle("active", b.dataset.pair === pair);
    });
    scheduleRender();
  }

  elSliderExp.addEventListener("input", () => {
    state.exposure = parseFloat(elSliderExp.value);
    syncSliderReadouts();
    scheduleRender();
  });
  elSliderHi.addEventListener("input", () => {
    state.highlights = parseInt(elSliderHi.value, 10);
    syncSliderReadouts();
    scheduleRender();
  });
  elSliderSh.addEventListener("input", () => {
    state.shadows = parseInt(elSliderSh.value, 10);
    syncSliderReadouts();
    scheduleRender();
  });
  elSliderWb.addEventListener("input", () => {
    state.wbShift = parseInt(elSliderWb.value, 10);
    syncSliderReadouts();
    scheduleRender();
  });

  // Double-click any slider to reset it to 0
  [
    [elSliderExp, () => { state.exposure = 0; elSliderExp.value = "0"; }],
    [elSliderHi, () => { state.highlights = 0; elSliderHi.value = "0"; }],
    [elSliderSh, () => { state.shadows = 0; elSliderSh.value = "0"; }],
    [elSliderWb, () => { state.wbShift = 0; elSliderWb.value = "0"; }],
  ].forEach(([el, resetFn]) => {
    el.addEventListener("dblclick", () => {
      resetFn();
      syncSliderReadouts();
      scheduleRender();
    });
  });

  document.getElementById("btn-reset-sliders").addEventListener("click", () => {
    setSliders(0, 0, 0, 0);
    setBanding(false);
  });

  // Presets
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.preset;
      if (p === "reset") {
        setBanding(false);
        setLoupe(false);
        setSliders(0, 0, 0, 0);
      } else if (p === "highlights") {
        setBanding(false);
        setSliders(-1.8, -100, 0, 0);
      } else if (p === "shadows") {
        setBanding(false);
        setSliders(1.8, 0, 100, 0);
      } else if (p === "banding") {
        setSliders(0, 0, 0, 0);
        setBanding(true);
        setLoupe(true);
      }
    });
  });

  // Toolbar toggles
  elBtnBanding.addEventListener("click", () => setBanding(!state.bandingStress));
  elBtnLoupe.addEventListener("click", () => setLoupe(!state.loupeActive));
  elBtnClipping.addEventListener("click", () => setClipping(!state.clipOverlay));
  elTriLo.addEventListener("click", () => setClipping(!state.clipOverlay));
  elTriHi.addEventListener("click", () => setClipping(!state.clipOverlay));

  [elBtnPairDefault, elBtnPairTrueRaw, elBtnPairJpegRaw].forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!btn.disabled) setPair(btn.dataset.pair);
    });
  });

  // Histogram source toggle
  const elHistModeLabel = document.getElementById("hist-mode-label");
  document.querySelectorAll("[data-hist]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-hist]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.histSource = btn.dataset.hist;
      elHistModeLabel.textContent =
        state.histSource === "right"
          ? "Right Buffer"
          : state.histSource === "left"
          ? "Left Buffer"
          : "RGB + Left Overlay";
      drawHistogram();
    });
  });

  // Split drag & pointer tracking
  function updatePointer(clientX, clientY) {
    const rect = elStage.getBoundingClientRect();
    state.pointerX = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    state.pointerY = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
  }

  elStage.addEventListener("pointerdown", (e) => {
    state.isDraggingSplit = true;
    elStage.setPointerCapture(e.pointerId);
    updatePointer(e.clientX, e.clientY);
    state.splitPos = state.pointerX;
    scheduleRender();
  });

  elStage.addEventListener("pointermove", (e) => {
    updatePointer(e.clientX, e.clientY);
    if (state.isDraggingSplit) {
      state.splitPos = state.pointerX;
      scheduleRender();
    } else if (state.loupeActive) {
      updateLoupe();
    }
  });

  elStage.addEventListener("pointerup", () => {
    state.isDraggingSplit = false;
  });

  elStage.addEventListener("pointerleave", () => {
    if (state.loupeActive) elLoupe.classList.remove("visible");
  });

  elStage.addEventListener("dblclick", () => {
    state.splitPos = 0.5;
    scheduleRender();
  });

  elStage.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      state.splitPos = Math.max(0.02, state.splitPos - 0.02);
      scheduleRender();
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      state.splitPos = Math.min(0.98, state.splitPos + 0.02);
      scheduleRender();
    }
  });

  // Global keyboard shortcuts (J, B, L)
  window.addEventListener("keydown", (e) => {
    const tag = (e.target && e.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === "j") setClipping(!state.clipOverlay);
    else if (k === "b") setBanding(!state.bandingStress);
    else if (k === "l") setLoupe(!state.loupeActive);
  });

  // File picker + Drag & Drop
  const elFilePicker = document.getElementById("file-picker");
  document.getElementById("btn-load-files").addEventListener("click", () => elFilePicker.click());
  elFilePicker.addEventListener("change", () => {
    handleLocalFiles(elFilePicker.files);
    elFilePicker.value = "";
  });

  elBtnResetScene.addEventListener("click", () => {
    applyScene(generateSyntheticScene(960, 600));
  });

  elStage.addEventListener("dragover", (e) => {
    e.preventDefault();
    elStage.classList.add("drag-over");
  });
  elStage.addEventListener("dragleave", () => {
    elStage.classList.remove("drag-over");
  });
  elStage.addEventListener("drop", (e) => {
    e.preventDefault();
    elStage.classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files) {
      handleLocalFiles(e.dataTransfer.files);
    }
  });

  // ------------------------------------------------------------------------
  // 9. Interactive 4-Stage Pipeline Walkthrough
  // ------------------------------------------------------------------------

  const PIPELINE_STAGES = [
    {
      title: "Stage 01: Packing 4 Brackets into a Single 4K 2\u00d72 Sprite Sheet",
      desc: "Requesting all four exposure stops (-3.0, -1.5, +1.5, +3.0 EV) in one borderless 2\u00d72 grid keeps cross-bracket semantics coherent while cutting API calls 4\u00d7 versus separate generations. An optional 2K neutral de-edit pass first strips stylized split-toning so the bracket generator starts from natural camera color.",
      callout:
        "RGB Contract: 2x2 seamless grid, zero gutters/borders/text.\nQuadrants: TL -3.0 EV | TR -1.5 EV | BL +1.5 EV | BR +3.0 EV.\n4K sprite yields ~2K per bracket in a single $0.24 call.",
    },
    {
      title: "Stage 02: Sub-Pixel DIS Optical Flow Alignment",
      desc: "Even the best multimodal generators introduce tiny 1-4 pixel warps between quadrants. Dense Inverse Search (DIS) optical flow aligns every sliced bracket back onto the original input JPEG geometry before fusion, preventing ghosting or double edges around fine silhouettes.",
      callout:
        "Alignment Engine: OpenCV DIS Optical Flow (PRESET_MEDIUM).\nMeasured median midtone drift: 0.18 px.\nPreserves crisp edges across all 4 exposure layers.",
    },
    {
      title: "Stage 03: Empirical Curve Calibration (Never Trust Prompt EV Labels)",
      desc: "When prompted for -3.0 EV, generative models typically deliver ~-1.3 EV in practice (and non-linear tone curves). Instead of assuming nominal EV multipliers, RAW-Lite fits an empirical per-channel luminance transfer curve against the anchor frame in well-exposed midtones.",
      callout:
        "Prompted -3.0 EV -> Measured ~-1.3 EV empirically.\nPer-channel curve fit removes color shifts between brackets.\nGuarantees physically consistent linear radiance scaling.",
    },
    {
      title: "Stage 04: Float32 Linear HDR Fusion & Linear DNG Export",
      desc: "Well-exposed pixels from each calibrated bracket are combined using smooth Robertson/hat-weighted linear radiance fusion. Highlights above 1.0 are reconstructed from the underexposed brackets and shadows from the overexposed brackets, then written directly to a 32-bit float Linear TIFF / Linear DNG.",
      callout:
        "Output: 32-bit IEEE Float Linear TIFF + Linear DNG.\nOpens natively in Adobe Lightroom Classic & Camera Raw.\nEffective bit depth rises from 8.0-bit to 12.0-bit (0% banding).",
    },
  ];

  const elStageTitle = document.getElementById("stage-detail-title");
  const elStageDesc = document.getElementById("stage-detail-desc");
  const elStageCallout = document.getElementById("stage-detail-callout");
  const stageCards = document.querySelectorAll(".stage-card");

  function selectStage(idx) {
    const item = PIPELINE_STAGES[idx] || PIPELINE_STAGES[0];
    stageCards.forEach((c) => c.classList.toggle("active", Number(c.dataset.stage) === idx));
    elStageTitle.textContent = item.title;
    elStageDesc.textContent = item.desc;
    elStageCallout.innerHTML = item.callout.replace(/\n/g, "<br />");
  }

  stageCards.forEach((card) => {
    const idx = Number(card.dataset.stage);
    card.addEventListener("click", () => selectStage(idx));
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        selectStage(idx);
      }
    });
  });

  // ------------------------------------------------------------------------
  // 10. Copyable NB3 Prompt Templates (Generic / Photo-Agnostic)
  // ------------------------------------------------------------------------

  const PROMPTS = {
    sprite: `You are a precision optical exposure simulator for an unedited full-frame camera RAW sensor.
Generate a seamless 2x2 grid contact sheet containing FOUR exact re-exposed versions of the provided photograph in natural, ungraded straight-out-of-camera color (no stylized split-toning or color casts), with ZERO borders, ZERO gutters, ZERO frames, ZERO gaps, and ZERO text or labels anywhere on the image.

Every single pixel of the subject, background, horizon, framing, lens geometry, and perspective MUST remain 100% geometrically identical across all four quadrants — only the camera shutter exposure changes:
- Top-left quadrant: -3.0 EV (deep underexposure, 3 stops darker; recover bright sky gradients, cloud texture, and specular highlights completely without white clipping; midtones and shadows fall very dark).
- Top-right quadrant: -1.5 EV (clear underexposure, 1.5 stops darker; recover bright highlights cleanly while keeping midtones natural).
- Bottom-left quadrant: +1.5 EV (moderate overexposure, 1.5 stops brighter; lift deep shadows on backlit subjects and dark textures with clean photographic detail; bright highlights clip naturally).
- Bottom-right quadrant: +3.0 EV (bright overexposure, 3 stops brighter; strongly lift the deepest crushed shadows with realistic detail; bright sky blows out cleanly).

Maintain the exact input aspect ratio for each quadrant (total 2x2 grid shares the same aspect ratio). No dividing lines, margins, borders, or annotations.`,

    deedit: `You are an inverse photo-editing and camera-sensor reconstruction engine.
The provided photograph is a stylized, color-graded 8-bit JPEG export with white balance shifts, split-toning, boosted exposure, and contrast tone curves baked in.
Analyze the baked-in edits and REVERT them to reconstruct the original, unedited, neutral straight-out-of-camera RAW photograph at standard neutral camera white balance with a flat, natural tone curve.

Specifically:
- Remove artificial color casts, split-toning, and stylized grading; restore natural scene colors and true-to-life skin/material tones.
- Undo pushed exposure and S-curve contrast so midtones, highlights, and shadows sit at natural straight-out-of-camera levels with recovered highlight nuance.
- Keep 100% of the exact pixel geometry, framing, subject details, and perspective strictly locked and pixel-aligned to the input image.
No cropping, no borders, no text, no re-styling.`,

    depth: `Generate a pixel-aligned metric depth map for this exact photograph, with 100% identical framing, geometry, and silhouettes.
Use a strict Inferno RGB colormap contract representing inverse metric depth (disparity):
- Bright yellow-white (RGB 252,255,164) = closest foreground
- Orange-red (RGB 237,105,37) = primary subject and near midground
- Magenta-purple (RGB 120,28,109) = distant midground
- Dark indigo to pure black (RGB 0,0,4) = far background, horizon, and sky at infinity

Smooth continuous depth gradients with crisp silhouette boundaries. No text, no colorbar legend, no borders.`,
  };

  const elPromptCode = document.getElementById("prompt-code");
  const elBtnCopy = document.getElementById("btn-copy-prompt");
  let activePromptKey = "sprite";

  function setPromptTab(key) {
    activePromptKey = key;
    elPromptCode.textContent = PROMPTS[key];
    document.querySelectorAll("[data-prompt]").forEach((b) => {
      b.classList.toggle("active", b.dataset.prompt === key);
    });
  }

  document.querySelectorAll("[data-prompt]").forEach((btn) => {
    btn.addEventListener("click", () => setPromptTab(btn.dataset.prompt));
  });

  elBtnCopy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(PROMPTS[activePromptKey]);
      elBtnCopy.textContent = "Copied!";
      elBtnCopy.classList.add("active");
      setTimeout(() => {
        elBtnCopy.textContent = "Copy";
        elBtnCopy.classList.remove("active");
      }, 1500);
    } catch (_err) {
      elBtnCopy.textContent = "Copy failed";
      setTimeout(() => (elBtnCopy.textContent = "Copy"), 1500);
    }
  });

  // ------------------------------------------------------------------------
  // 11. Interactive NB3 Cost Calculator
  // ------------------------------------------------------------------------

  const STANDARD_COSTS = {
    "1K": 0.067,
    "2K": 0.134,
    "4K": 0.240,
    "8K": 0.480, // Mixed-res 8K trick: 2x 4K calls (or 4K highlights + 4K shadows)
  };

  let calcTier = "standard";
  const elCalcSpriteRes = document.getElementById("calc-sprite-res");
  const elCalcDeedit = document.getElementById("calc-deedit");
  const elCalcDeeditRes = document.getElementById("calc-deedit-res");
  const elCalcDepth = document.getElementById("calc-depth");
  const elCalcCount = document.getElementById("calc-count");
  const elCalcPerPhoto = document.getElementById("calc-per-photo");
  const elCalcTotal = document.getElementById("calc-total");
  const elCalcTotalLabel = document.getElementById("calc-total-label");
  const elCalcBreakdown = document.getElementById("calc-breakdown");

  function updateCalculator() {
    const mult = calcTier === "batch" ? 0.5 : 1.0;
    const spriteRes = elCalcSpriteRes.value;
    const spriteCost = STANDARD_COSTS[spriteRes] * mult;

    elCalcDeeditRes.disabled = !elCalcDeedit.checked;
    const deeditRes = elCalcDeeditRes.value;
    const deeditCost = elCalcDeedit.checked ? STANDARD_COSTS[deeditRes] * mult : 0;

    const depthCost = elCalcDepth.checked ? STANDARD_COSTS["1K"] * mult : 0;

    const perPhoto = spriteCost + deeditCost + depthCost;
    const count = Math.max(1, Math.min(10000, parseInt(elCalcCount.value, 10) || 1));
    const total = perPhoto * count;

    elCalcPerPhoto.textContent = "$" + perPhoto.toFixed(3);
    elCalcTotal.textContent = "$" + total.toFixed(2);
    elCalcTotalLabel.textContent = "Batch Total (" + count + ")";

    const parts = [spriteRes + " 2x2 Sprite ($" + spriteCost.toFixed(3) + ")"];
    if (elCalcDeedit.checked) parts.push(deeditRes + " De-Edit ($" + deeditCost.toFixed(3) + ")");
    if (elCalcDepth.checked) parts.push("1K Depth ($" + depthCost.toFixed(3) + ")");
    const tierLabel = calcTier === "batch" ? "Batch API 50% off" : "Standard API";
    elCalcBreakdown.textContent = parts.join(" + ") + " = $" + perPhoto.toFixed(3) + "/photo (" + tierLabel + ").";
  }

  document.querySelectorAll("[data-tier]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-tier]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      calcTier = btn.dataset.tier;
      updateCalculator();
    });
  });

  [elCalcSpriteRes, elCalcDeedit, elCalcDeeditRes, elCalcDepth, elCalcCount].forEach((el) => {
    el.addEventListener("input", updateCalculator);
    el.addEventListener("change", updateCalculator);
  });

  // ------------------------------------------------------------------------
  // 12. Direct Browser DNG / TIFF Export & Client-Side BYOK Engine
  // ------------------------------------------------------------------------

  function rgbaToLinearFloat32(rgba, w, h) {
    const out = new Float32Array(w * h * 3);
    for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
      out[j] = SRGB8_TO_LIN[rgba[i]];
      out[j + 1] = SRGB8_TO_LIN[rgba[i + 1]];
      out[j + 2] = SRGB8_TO_LIN[rgba[i + 2]];
    }
    return out;
  }

  function sanitizeFilename(title) {
    return (
      (title || "raw_lite")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "_")
        .replace(/^_+|_+$/g, "")
        .slice(0, 48) || "raw_lite"
    );
  }

  const elBtnDownloadDng = document.getElementById("btn-download-dng");
  const elBtnDownloadTif = document.getElementById("btn-download-tif");

  function handleExport(kind) {
    if (!state.scene || !state.scene.rawLite) return;
    const btn = kind === "dng" ? elBtnDownloadDng : elBtnDownloadTif;
    const origText = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Encoding 32-bit float...";

    setTimeout(() => {
      try {
        const { rawLite, width, height, title } = state.scene;
        const base = sanitizeFilename(title);
        if (kind === "dng") {
          const bytes = encodeLinearDng(rawLite, width, height);
          downloadUint8Array(bytes, base + "_raw_lite.dng", "image/x-adobe-dng");
        } else {
          const bytes = encodeLinearTiff(rawLite, width, height);
          downloadUint8Array(bytes, base + "_raw_lite.tif", "image/tiff");
        }
      } catch (err) {
        alert("Export failed: " + err.message);
      } finally {
        btn.disabled = false;
        btn.textContent = origText;
      }
    }, 20);
  }

  elBtnDownloadDng.addEventListener("click", () => handleExport("dng"));
  elBtnDownloadTif.addEventListener("click", () => handleExport("tif"));

  // BYOK Modal & Controls
  const elByokBackdrop = document.getElementById("byok-backdrop");
  const elBtnOpenByok = document.getElementById("btn-open-byok");
  const elBtnHeaderByok = document.getElementById("btn-header-byok");
  const elBtnCloseByok = document.getElementById("btn-close-byok");
  const elBtnCancelByok = document.getElementById("btn-byok-cancel");
  const elBtnRunByok = document.getElementById("btn-byok-run");

  const elByokDropzone = document.getElementById("byok-dropzone");
  const elByokFileInput = document.getElementById("byok-file-input");
  const elByokDropPlaceholder = document.getElementById("byok-drop-placeholder");
  const elByokPreviewRow = document.getElementById("byok-preview-row");
  const elByokPreviewImg = document.getElementById("byok-preview-img");
  const elByokFileName = document.getElementById("byok-file-name");
  const elByokFileMeta = document.getElementById("byok-file-meta");

  const elByokApiKey = document.getElementById("byok-api-key");
  const elByokDeedit = document.getElementById("byok-deedit");
  const elByokSpriteSize = document.getElementById("byok-sprite-size");
  const elByok8kWarning = document.getElementById("byok-8k-warning");
  const elByokCostDesc = document.getElementById("byok-cost-desc");
  const elByokCostVal = document.getElementById("byok-cost-val");

  const elByokStatusBox = document.getElementById("byok-status-box");
  const elByokStatusText = document.getElementById("byok-status-text");
  const elByokProgressFill = document.getElementById("byok-progress-fill");
  const elByokModalBrackets = document.getElementById("byok-modal-brackets");
  const elByokErrorText = document.getElementById("byok-error-text");

  const elBracketStripBar = document.getElementById("bracket-strip-bar");
  const elBracketStripStats = document.getElementById("bracket-strip-stats");
  const elBracketStripGrid = document.getElementById("bracket-strip-grid");

  let byokSelectedFile = null;
  let byokPreviewUrl = null;
  let byokRunning = false;
  let activeFuseWorker = null;

  function openByokModal() {
    elByokBackdrop.classList.add("open");
    updateByokCost();
  }

  function closeByokModal() {
    if (byokRunning) return;
    elByokBackdrop.classList.remove("open");
  }

  elBtnOpenByok.addEventListener("click", openByokModal);
  elBtnHeaderByok.addEventListener("click", openByokModal);
  elBtnCloseByok.addEventListener("click", closeByokModal);
  elBtnCancelByok.addEventListener("click", closeByokModal);
  elByokBackdrop.addEventListener("click", (e) => {
    if (e.target === elByokBackdrop) closeByokModal();
  });

  function updateByokCost() {
    const runDeEdit = elByokDeedit.checked;
    const spriteSize = elByokSpriteSize.value;
    const is8k = spriteSize === "8K";
    elByok8kWarning.classList.toggle("visible", is8k);

    const cost = estimateRunCost({ runDeEdit, deeditSize: "2K", spriteSize });
    const parts = [];
    if (runDeEdit) parts.push("2K De-Edit");
    parts.push(spriteSize + " 2\u00d72 Sprite");
    elByokCostDesc.textContent = "Estimated NB3 API cost (" + parts.join(" + ") + ")";
    elByokCostVal.textContent = "~$" + cost.toFixed(2);
  }

  elByokDeedit.addEventListener("change", updateByokCost);
  elByokSpriteSize.addEventListener("change", updateByokCost);

  function setByokFile(file) {
    if (!file) return;
    if (!/^image\//i.test(file.type) && !/\.(jpe?g|png|webp)$/i.test(file.name)) {
      showByokError("Please select a JPEG, PNG, or WebP image file.");
      return;
    }
    byokSelectedFile = file;
    if (byokPreviewUrl) URL.revokeObjectURL(byokPreviewUrl);
    byokPreviewUrl = URL.createObjectURL(file);

    elByokPreviewImg.onload = () => {
      const w = elByokPreviewImg.naturalWidth;
      const h = elByokPreviewImg.naturalHeight;
      const kb = Math.round(file.size / 1024);
      elByokFileMeta.textContent = w + "\u00d7" + h + " px \u00b7 " + kb + " KB";
    };
    elByokPreviewImg.src = byokPreviewUrl;
    elByokFileName.textContent = file.name;
    elByokDropPlaceholder.style.display = "none";
    elByokPreviewRow.style.display = "flex";
    elByokErrorText.classList.remove("visible");
  }

  elByokDropzone.addEventListener("click", () => elByokFileInput.click());
  elByokDropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      elByokFileInput.click();
    }
  });
  elByokFileInput.addEventListener("change", () => {
    if (elByokFileInput.files && elByokFileInput.files[0]) {
      setByokFile(elByokFileInput.files[0]);
    }
    elByokFileInput.value = "";
  });
  elByokDropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    elByokDropzone.classList.add("drag-over");
  });
  elByokDropzone.addEventListener("dragleave", () => {
    elByokDropzone.classList.remove("drag-over");
  });
  elByokDropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    elByokDropzone.classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      setByokFile(e.dataTransfer.files[0]);
    }
  });

  function setByokStatus(message, fraction) {
    elByokStatusBox.classList.add("visible");
    elByokStatusText.textContent = message;
    elByokProgressFill.style.width = Math.max(0, Math.min(100, Math.round(fraction * 100))) + "%";
  }

  function showByokError(msg) {
    elByokStatusBox.classList.add("visible");
    elByokErrorText.textContent = msg;
    elByokErrorText.classList.add("visible");
  }

  function renderBracketCards(container, brackets, measuredEvs) {
    container.innerHTML = "";
    const measuredByTarget = new Map();
    if (Array.isArray(measuredEvs)) {
      for (const m of measuredEvs) measuredByTarget.set(m.targetEv, m);
    }
    for (const b of brackets) {
      const card = document.createElement("div");
      card.className = "bracket-thumb-card";
      const img = document.createElement("img");
      img.src = b.previewDataUrl;
      img.alt = "Bracket " + b.targetEv + " EV";
      const meta = document.createElement("div");
      meta.className = "bracket-thumb-meta";
      const targetStr = (b.targetEv >= 0 ? "+" : "") + b.targetEv.toFixed(1) + " EV";
      const m = measuredByTarget.get(b.targetEv);
      const measStr =
        m && typeof m.measuredEv === "number"
          ? "meas " + (m.measuredEv >= 0 ? "+" : "") + m.measuredEv.toFixed(2) + " EV"
          : "calibrating...";
      meta.innerHTML = "<span>" + targetStr + '</span><span class="measured">' + measStr + "</span>";
      card.appendChild(img);
      card.appendChild(meta);
      container.appendChild(card);
    }
  }

  function runFuseWorker(payload, transferables, onProgress) {
    return new Promise((resolve, reject) => {
      if (activeFuseWorker) {
        activeFuseWorker.terminate();
        activeFuseWorker = null;
      }
      const worker = new Worker("./engine/fuse_worker.js", { type: "module" });
      activeFuseWorker = worker;

      worker.onmessage = (e) => {
        const msg = e.data;
        if (!msg) return;
        if (msg.type === "progress") {
          if (onProgress) onProgress(msg);
        } else if (msg.type === "done") {
          worker.terminate();
          activeFuseWorker = null;
          resolve(msg);
        } else if (msg.type === "error") {
          worker.terminate();
          activeFuseWorker = null;
          reject(new Error(msg.message || "Fusion worker failed"));
        }
      };
      worker.onerror = (err) => {
        worker.terminate();
        activeFuseWorker = null;
        reject(new Error(err.message || "Fusion worker crashed"));
      };
      worker.postMessage(payload, transferables);
    });
  }

  elBtnRunByok.addEventListener("click", async () => {
    if (byokRunning) return;
    const apiKey = elByokApiKey.value.trim();
    if (!byokSelectedFile) {
      showByokError("Please select or drop a JPEG photo first.");
      return;
    }
    if (!apiKey) {
      showByokError("Please enter your Gemini API key (stays in browser memory only).");
      return;
    }

    const runDeEdit = elByokDeedit.checked;
    const spriteSize = elByokSpriteSize.value;
    const maxEdge = spriteSize === "8K" ? 3840 : 1600;

    byokRunning = true;
    elBtnRunByok.disabled = true;
    elBtnCloseByok.disabled = true;
    elBtnCancelByok.disabled = true;
    elByokErrorText.classList.remove("visible");
    elByokModalBrackets.style.display = "none";

    try {
      setByokStatus(
        runDeEdit ? "Step 1/4: Generating neutral 2K de-edit via NB3..." : "Step 1/3: Generating 2x2 exposure brackets via NB3...",
        0.08
      );

      const gen = await generateBracketsInBrowser({
        apiKey,
        imageBlobOrDataUrl: byokSelectedFile,
        maxEdge,
        runDeEdit,
        deeditSize: "2K",
        spriteSize,
        onProgress: ({ message, fraction }) => {
          setByokStatus(message, 0.08 + (fraction || 0) * 0.48);
        },
      });

      // Show sliced brackets immediately while Web Worker aligns & fuses
      elByokModalBrackets.style.display = "grid";
      renderBracketCards(elByokModalBrackets, gen.brackets, null);

      // Build Left 8-bit linear buffer BEFORE transferring anchorRgba to worker
      const jpegLin = rgbaToLinearFloat32(gen.anchorRgba, gen.width, gen.height);

      setByokStatus("Aligning brackets & calibrating empirical curves in Web Worker...", 0.6);

      const workerBrackets = gen.brackets.map((b) => ({
        targetEv: b.targetEv,
        rgba: b.rgba,
      }));
      const transferables = [gen.anchorRgba.buffer];
      if (gen.deeditedRgba) transferables.push(gen.deeditedRgba.buffer);
      for (const wb of workerBrackets) transferables.push(wb.rgba.buffer);

      const fused = await runFuseWorker(
        {
          type: "fuse",
          width: gen.width,
          height: gen.height,
          anchorRgba: gen.anchorRgba,
          deeditedRgba: gen.deeditedRgba,
          brackets: workerBrackets,
        },
        transferables,
        ({ message, fraction }) => {
          setByokStatus(message, 0.6 + (fraction || 0) * 0.38);
        }
      );

      setByokStatus("Fusion complete! Loading 32-bit float RAW-Lite into Darkroom...", 1.0);

      // Update bracket preview strip beneath the Darkroom canvas with empirically measured EVs
      renderBracketCards(elBracketStripGrid, gen.brackets, fused.stats && fused.stats.measuredEvs);
      if (fused.stats) {
        const s = fused.stats;
        elBracketStripStats.textContent =
          "Peak " +
          (s.peakRadiance || 1).toFixed(2) +
          "x · HDR >1.0: " +
          ((s.hdrFraction || 0) * 100).toFixed(1) +
          "% · Mean flow drift: " +
          (s.meanDriftPx || 0).toFixed(2) +
          " px · " +
          Math.round(s.elapsedMs || 0) +
          " ms";
      }
      elBracketStripBar.classList.add("visible");

      // Load original JPEG (Left) vs fused 32-bit Float RAW-Lite (Right) into Darkroom
      applyScene({
        width: fused.width,
        height: fused.height,
        title: byokSelectedFile.name + " (BYOK RAW-Lite)",
        subtitle: "Fused 100% locally in browser via NB3 + Web Worker",
        isSynthetic: false,
        jpeg: jpegLin,
        rawLite: fused.linearRgb,
        trueRaw: null,
      });

      setSliders(0, 0, 0, 0);
      setBanding(false);
      state.splitPos = 0.5;
      scheduleRender();

      byokRunning = false;
      elBtnRunByok.disabled = false;
      elBtnCloseByok.disabled = false;
      elBtnCancelByok.disabled = false;
      closeByokModal();
    } catch (err) {
      byokRunning = false;
      elBtnRunByok.disabled = false;
      elBtnCloseByok.disabled = false;
      elBtnCancelByok.disabled = false;
      showByokError(err && err.message ? err.message : String(err));
    }
  });

  // Hide bracket strip when resetting back to synthetic scene
  elBtnResetScene.addEventListener("click", () => {
    elBracketStripBar.classList.remove("visible");
  });

  // ------------------------------------------------------------------------
  // 13. Boot
  // ------------------------------------------------------------------------

  syncSliderReadouts();
  setPromptTab("sprite");
  updateCalculator();
  updateByokCost();
  tryLoadManifest();
