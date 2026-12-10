/**
 * docs/engine/fuse_worker.js
 * Module Web Worker (and Node-importable engine) for sub-pixel alignment,
 * empirical monotonic per-channel transfer-curve calibration, and 32-bit float
 * scene-linear HDR exposure fusion.
 */

import { alignBracketPyramidal, srgbToLinearScalar, srgbU8ToLinear } from "./optical_flow.js";

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / Math.max(edge1 - edge0, 1e-6)));
  return t * t * (3 - 2 * t);
}

function boxBlur2D(src, dst, tmp, w, h, r) {
  const inv = 1.0 / (2 * r + 1);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let acc = src[row] * (r + 1);
    for (let k = 1; k <= r; k++) acc += src[row + Math.min(w - 1, k)];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = acc * inv;
      acc += src[row + Math.min(w - 1, x + r + 1)] - src[row + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = tmp[x] * (r + 1);
    for (let k = 1; k <= r; k++) acc += tmp[Math.min(h - 1, k) * w + x];
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = acc * inv;
      acc += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
}

function enforceMonotoneSlope(bx, by, minSlope = 0.6, maxSlope = 1.55) {
  const n = bx.length;
  const out = by.slice();
  if (n < 2) return out;
  const mid = n >> 1;
  for (let i = mid + 1; i < n; i++) {
    const dx = bx[i] - bx[i - 1];
    out[i] = Math.max(out[i - 1] + minSlope * dx, Math.min(out[i - 1] + maxSlope * dx, out[i]));
  }
  for (let i = mid - 1; i >= 0; i--) {
    const dx = bx[i + 1] - bx[i];
    out[i] = Math.max(out[i + 1] - maxSlope * dx, Math.min(out[i + 1] - minSlope * dx, out[i]));
  }
  return out;
}

/**
 * Fritsch-Carlson monotone cubic Hermite (PCHIP) evaluator.
 */
function buildPchipEvaluator(xs, ys) {
  const n = xs.length;
  const h = new Float64Array(n - 1);
  const delta = new Float64Array(n - 1);
  for (let i = 0; i < n - 1; i++) {
    h[i] = xs[i + 1] - xs[i];
    delta[i] = (ys[i + 1] - ys[i]) / Math.max(h[i], 1e-9);
  }
  const m = new Float64Array(n);
  m[0] = delta[0];
  m[n - 1] = delta[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (delta[i - 1] * delta[i] <= 0) {
      m[i] = 0;
    } else {
      const w1 = 2 * h[i] + h[i - 1];
      const w2 = h[i] + 2 * h[i - 1];
      m[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i]);
    }
  }
  return function evalPchip(x) {
    let lo = 0;
    let hi = n - 2;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (xs[mid] <= x) lo = mid;
      else hi = mid - 1;
    }
    const dx = h[lo];
    const t = Math.max(0, Math.min(1, (x - xs[lo]) / Math.max(dx, 1e-9)));
    const t2 = t * t;
    const t3 = t2 * t;
    const h00 = 2 * t3 - 3 * t2 + 1;
    const h10 = t3 - 2 * t2 + t;
    const h01 = -2 * t3 + 3 * t2;
    const h11 = t3 - t2;
    return h00 * ys[lo] + h10 * dx * m[lo] + h01 * ys[lo + 1] + h11 * dx * m[lo + 1];
  };
}

function linearRegressionSlope(xs, ys) {
  const n = xs.length;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += xs[i];
    sy += ys[i];
    sxx += xs[i] * xs[i];
    sxy += xs[i] * ys[i];
  }
  const denom = n * sxx - sx * sx;
  return Math.abs(denom) > 1e-9 ? (n * sxy - sx * sy) / denom : 1.0;
}

/**
 * Empirically calibrate per-channel monotonic transfer curves mapping warped bracket
 * values [0..255] -> scene-linear anchor radiance using midtone overlap pixels (40..215).
 */
function calibrateBracketTransfer(anchorRgba, anchorLinear, warpedRgba, residual, width, height, promptEv) {
  const n = width * height;
  const eps = 1e-6;
  const step = Math.max(1, Math.floor(n / 40000));

  // Estimate residual 85th percentile threshold
  const resSamples = [];
  for (let i = 0; i < n; i += step) resSamples.push(residual[i]);
  resSamples.sort((a, b) => a - b);
  const resThresh = Math.max(0.18, resSamples[Math.floor(resSamples.length * 0.85)] || 0.25);

  function collectIndices(aLo, aHi, bLo, bHi, useRes) {
    const out = [];
    for (let i = 0; i < n; i += step) {
      if (useRes && residual[i] > resThresh) continue;
      const j = i * 4;
      const ar = anchorRgba[j], ag = anchorRgba[j + 1], ab = anchorRgba[j + 2];
      if (ar < aLo || ar > aHi || ag < aLo || ag > aHi || ab < aLo || ab > aHi) continue;
      const br = warpedRgba[j], bg = warpedRgba[j + 1], bb = warpedRgba[j + 2];
      if (br < bLo || br > bHi || bg < bLo || bg > bHi || bb < bLo || bb > bHi) continue;
      out.push(i);
    }
    return out;
  }

  let sampleIdx = collectIndices(40, 215, 40, 215, true);
  if (sampleIdx.length < 300) sampleIdx = collectIndices(25, 235, 15, 240, true);
  if (sampleIdx.length < 64) sampleIdx = collectIndices(15, 240, 10, 245, false);

  const LUT_SIZE = 4096;
  const lutX = new Float64Array(LUT_SIZE);
  for (let k = 0; k < LUT_SIZE; k++) {
    const lb = srgbToLinearScalar(k / (LUT_SIZE - 1));
    lutX[k] = Math.log2(Math.max(lb, eps));
  }

  const mappedLinear = new Float32Array(n * 3);
  const evChannels = [promptEv, promptEv, promptEv];
  const luts = [new Float32Array(LUT_SIZE), new Float32Array(LUT_SIZE), new Float32Array(LUT_SIZE)];

  for (let c = 0; c < 3; c++) {
    if (sampleIdx.length < 32) {
      const gain = Math.pow(2, -promptEv);
      for (let k = 0; k < LUT_SIZE; k++) {
        luts[c][k] = srgbToLinearScalar(k / (LUT_SIZE - 1)) * gain;
      }
      continue;
    }

    const pairs = new Array(sampleIdx.length);
    const diffs = new Float64Array(sampleIdx.length);
    for (let s = 0; s < sampleIdx.length; s++) {
      const idx = sampleIdx[s];
      const lb = srgbToLinearScalar(warpedRgba[idx * 4 + c] / 255.0);
      const la = anchorLinear[idx * 3 + c];
      const xv = Math.log2(Math.max(lb, eps));
      const yv = Math.log2(Math.max(la, eps));
      pairs[s] = [xv, yv];
      diffs[s] = xv - yv;
    }
    diffs.sort();
    const evC = diffs[diffs.length >> 1];
    evChannels[c] = evC;

    pairs.sort((a, b) => a[0] - b[0]);
    const nBins = Math.min(28, Math.max(6, Math.floor(pairs.length / 120)));
    const bxList = [];
    const byList = [];
    const startIdx = Math.floor(pairs.length * 0.02);
    const endIdx = Math.ceil(pairs.length * 0.98);
    const span = Math.max(1, endIdx - startIdx);

    for (let b = 0; b < nBins; b++) {
      const i0 = startIdx + Math.floor((b * span) / nBins);
      const i1 = startIdx + Math.floor(((b + 1) * span) / nBins);
      if (i1 - i0 < 10) continue;
      const xsBin = [];
      const ysBin = [];
      for (let k = i0; k < i1; k++) {
        xsBin.push(pairs[k][0]);
        ysBin.push(pairs[k][1]);
      }
      ysBin.sort((a, b2) => a - b2);
      const xm = xsBin[xsBin.length >> 1];
      const ym = ysBin[ysBin.length >> 1];
      if (bxList.length === 0 || xm > bxList[bxList.length - 1] + 1e-4) {
        bxList.push(xm);
        byList.push(ym);
      }
    }

    const lut = luts[c];
    if (bxList.length < 4) {
      for (let k = 0; k < LUT_SIZE; k++) {
        lut[k] = k === 0 ? 0 : Math.pow(2, lutX[k] - evC);
      }
    } else {
      let by = enforceMonotoneSlope(bxList, byList, 0.6, 1.55);
      if (by.length >= 5) {
        const sm = by.slice();
        for (let i = 1; i < by.length - 1; i++) {
          sm[i] = 0.2 * by[i - 1] + 0.6 * by[i] + 0.2 * by[i + 1];
        }
        by = enforceMonotoneSlope(bxList, sm, 0.6, 1.55);
      }
      const pchip = buildPchipEvaluator(bxList, by);
      const globalSlope = linearRegressionSlope(bxList, by);
      const extrapSlope = Math.max(0.85, Math.min(1.15, 0.5 * globalSlope + 0.5));
      const xMin = bxList[0];
      const xMax = bxList[bxList.length - 1];
      const yMin = by[0];
      const yMax = by[by.length - 1];

      for (let k = 0; k < LUT_SIZE; k++) {
        if (k === 0) {
          lut[k] = 0;
          continue;
        }
        const x = lutX[k];
        let y;
        if (x < xMin) y = yMin + extrapSlope * (x - xMin);
        else if (x > xMax) y = yMax + extrapSlope * (x - xMax);
        else y = pchip(x);
        lut[k] = Math.max(0, Math.pow(2, y));
      }
    }
  }

  // Apply continuous 4096-entry LUT to warped float RGB
  const scaleLut = (LUT_SIZE - 1) / 255.0;
  for (let i = 0; i < n; i++) {
    const j4 = i * 4;
    const j3 = i * 3;
    for (let c = 0; c < 3; c++) {
      const fIdx = Math.max(0, Math.min(LUT_SIZE - 1.0001, warpedRgba[j4 + c] * scaleLut));
      const idx0 = fIdx | 0;
      const frac = fIdx - idx0;
      const lut = luts[c];
      mappedLinear[j3 + c] = lut[idx0] * (1 - frac) + lut[idx0 + 1] * frac;
    }
  }

  const evSorted = evChannels.slice().sort((a, b) => a - b);
  return {
    linearRgb: mappedLinear,
    measuredEv: evSorted[1],
    measuredEvRgb: evChannels,
  };
}

/**
 * Full synchronous align + calibrate + 32-bit float HDR fusion pipeline.
 * Can be called directly in Node tests or invoked inside the Web Worker.
 */
export function fuseBracketsSync(payload, onProgress = () => {}) {
  const t0 = performance.now();
  const { width, height, anchorRgba, deeditedRgba, brackets } = payload;
  const n = width * height;

  // Step 1: If neutral de-edited 0 EV anchor exists, align it onto anchorRgba's exact grid
  let fusionAnchorRgba = anchorRgba;
  let deeditMeanFlow = 0;
  if (deeditedRgba && deeditedRgba.length >= n * 4) {
    onProgress({ stage: "align_deedit", message: "Sub-pixel aligning neutral de-edit anchor...", fraction: 0.08 });
    const alignedDe = alignBracketPyramidal(anchorRgba, deeditedRgba, width, height);
    deeditMeanFlow = alignedDe.meanFlowPx;
    const snapped = new Uint8ClampedArray(n * 4);
    for (let i = 0; i < n * 4; i++) {
      snapped[i] = Math.round(alignedDe.warpedRgba[i]);
    }
    fusionAnchorRgba = snapped;
  }

  // Linearize fusion anchor
  const anchorLinear = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const j4 = i * 4;
    const j3 = i * 3;
    anchorLinear[j3] = srgbU8ToLinear(fusionAnchorRgba[j4]);
    anchorLinear[j3 + 1] = srgbU8ToLinear(fusionAnchorRgba[j4 + 1]);
    anchorLinear[j3 + 2] = srgbU8ToLinear(fusionAnchorRgba[j4 + 2]);
  }

  // Step 2: Align & empirically calibrate each exposure bracket
  const calibrated = [];
  for (let bIdx = 0; bIdx < brackets.length; bIdx++) {
    const b = brackets[bIdx];
    const frac = 0.15 + (bIdx / Math.max(brackets.length, 1)) * 0.6;
    onProgress({
      stage: "align_calibrate",
      message: `Aligning & calibrating ${b.targetEv >= 0 ? "+" : ""}${b.targetEv.toFixed(1)} EV bracket (${bIdx + 1}/${brackets.length})...`,
      fraction: frac,
    });

    const aligned = alignBracketPyramidal(fusionAnchorRgba, b.rgba, width, height);
    const cal = calibrateBracketTransfer(
      fusionAnchorRgba,
      anchorLinear,
      aligned.warpedRgba,
      aligned.residual,
      width,
      height,
      b.targetEv,
    );
    calibrated.push({
      targetEv: b.targetEv,
      measuredEv: cal.measuredEv,
      measuredEvRgb: cal.measuredEvRgb,
      meanFlowPx: aligned.meanFlowPx,
      p95FlowPx: aligned.p95FlowPx,
      warpedRgba: aligned.warpedRgba,
      residual: aligned.residual,
      linearRgb: cal.linearRgb,
    });
  }

  calibrated.sort((a, b) => a.measuredEv - b.measuredEv);

  onProgress({ stage: "fuse", message: "Fusing 32-bit float scene-linear HDR...", fraction: 0.82 });

  // Step 3: Compute tone-zone masks & smoothness map on fusionAnchorRgba
  const mHi = new Float32Array(n);
  const mLo = new Float32Array(n);
  const mMid = new Float32Array(n);
  const aMaxArr = new Float32Array(n);
  const aGray = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const j4 = i * 4;
    const r = fusionAnchorRgba[j4];
    const g = fusionAnchorRgba[j4 + 1];
    const b = fusionAnchorRgba[j4 + 2];
    const mx = r > g ? (r > b ? r : b) : g > b ? g : b;
    const mn = r < g ? (r < b ? r : b) : g < b ? g : b;
    aMaxArr[i] = mx;
    const hi = smoothstep(225, 248, mx);
    const lo = 1.0 - smoothstep(8, 28, mn);
    mHi[i] = hi;
    mLo[i] = lo;
    mMid[i] = Math.max(0, Math.min(1, 1.0 - hi - lo));
    aGray[i] = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
  }

  // Smoothness factor (high in flat sky gradients, low on crisp edges)
  const smoothness = new Float32Array(n);
  for (let y = 0; y < height; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < height ? y + 1 : height - 1;
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < width ? x + 1 : width - 1;
      const gx = 0.5 * (aGray[row + xp] - aGray[row + xm]);
      const gy = 0.5 * (aGray[yp * width + x] - aGray[ym * width + x]);
      const gmag = Math.hypot(gx, gy);
      smoothness[row + x] = Math.exp(-((gmag / 0.08) * (gmag / 0.08)));
    }
  }

  const negBrackets = calibrated.filter((b) => b.measuredEv < -0.2);
  const posBrackets = calibrated.filter((b) => b.measuredEv > 0.2);
  const darkestNeg = negBrackets.length ? negBrackets[0] : null;
  const brightestPos = posBrackets.length ? posBrackets[posBrackets.length - 1] : null;

  const wAnchorRaw = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let w = 1.0;
    if (negBrackets.length) w *= 1.0 - mHi[i];
    if (posBrackets.length) w *= 1.0 - 0.98 * mLo[i];
    wAnchorRaw[i] = w;
  }

  const wTmp = new Float32Array(n);
  const wAnchor = new Float32Array(n);
  boxBlur2D(wAnchorRaw, wAnchor, wTmp, width, height, 3);
  if (negBrackets.length) {
    for (let i = 0; i < n; i++) {
      wAnchor[i] *= 1.0 - smoothstep(248, 254, aMaxArr[i]);
    }
  }

  const wSum = new Float32Array(wAnchor);
  const fused = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const w = wAnchor[i];
    const j3 = i * 3;
    fused[j3] = w * anchorLinear[j3];
    fused[j3 + 1] = w * anchorLinear[j3 + 1];
    fused[j3 + 2] = w * anchorLinear[j3 + 2];
  }

  const wBRaw = new Float32Array(n);
  const wB = new Float32Array(n);

  for (const b of calibrated) {
    const isNeg = b.measuredEv < -0.2;
    const isPos = b.measuredEv > 0.2;
    const isMidCand = Math.abs(b.measuredEv) <= 2.3;
    const evProx = Math.exp(-0.5 * Math.pow(Math.abs(b.measuredEv) / 1.8, 2));
    const isDarkest = b === darkestNeg;
    const isBrightest = b === brightestPos;

    for (let i = 0; i < n; i++) {
      const j4 = i * 4;
      const r = b.warpedRgba[j4];
      const g = b.warpedRgba[j4 + 1];
      const bl = b.warpedRgba[j4 + 2];
      const bMax = r > g ? (r > bl ? r : bl) : g > bl ? g : bl;
      const bMin = r < g ? (r < bl ? r : bl) : g < bl ? g : bl;
      const bLum = 0.2126 * r + 0.7152 * g + 0.0722 * bl;

      const wellHi = 1.0 - smoothstep(230, 252, bMax);
      const wellLo = smoothstep(5, 25, bMin);
      const bell = Math.exp(-0.5 * Math.pow((bLum - 128.0) / 80.0, 2));
      const well = wellHi * wellLo * (0.25 + 0.75 * bell);
      const resRatio = b.residual[i] / 0.08;
      const alignConf = Math.exp(-(resRatio * resRatio));

      let w = 0;
      if (isNeg) {
        let hiWell = wellHi * (0.25 + 0.75 * bell);
        if (isDarkest && hiWell < 0.05) hiWell = 0.05;
        w += mHi[i] * hiWell * 1.5;
      }
      if (isPos) {
        let loWell = wellLo * (0.25 + 0.75 * bell);
        if (isBrightest && loWell < 0.05) loWell = 0.05;
        w += mLo[i] * loWell * 1.2 * (0.35 + 0.65 * alignConf);
      }
      if (isMidCand) {
        const ditherW = (0.04 + 0.16 * smoothness[i]) * evProx;
        w += mMid[i] * well * alignConf * ditherW;
      }
      wBRaw[i] = w;
    }

    boxBlur2D(wBRaw, wB, wTmp, width, height, 3);

    const bLin = b.linearRgb;
    for (let i = 0; i < n; i++) {
      const w = wB[i];
      wSum[i] += w;
      const j3 = i * 3;
      fused[j3] += w * bLin[j3];
      fused[j3 + 1] += w * bLin[j3 + 1];
      fused[j3 + 2] += w * bLin[j3 + 2];
    }
  }

  // Normalize and compute HDR telemetry
  let peakRadiance = 0;
  let hdrCount = 0;
  const step = Math.max(1, Math.floor(n / 50000));
  const maxSamples = [];

  for (let i = 0; i < n; i++) {
    const invW = 1.0 / Math.max(wSum[i], 1e-6);
    const j3 = i * 3;
    let r = fused[j3] * invW;
    let g = fused[j3 + 1] * invW;
    let b = fused[j3 + 2] * invW;
    if (!Number.isFinite(r) || r < 0) r = 0;
    if (!Number.isFinite(g) || g < 0) g = 0;
    if (!Number.isFinite(b) || b < 0) b = 0;
    fused[j3] = r;
    fused[j3 + 1] = g;
    fused[j3 + 2] = b;

    const mx = r > g ? (r > b ? r : b) : g > b ? g : b;
    if (mx > peakRadiance) peakRadiance = mx;
    if (mx > 1.0) hdrCount++;
    if (i % step === 0) maxSamples.push(mx);
  }

  maxSamples.sort((a, b) => a - b);
  const p999Radiance = maxSamples.length ? maxSamples[Math.floor(maxSamples.length * 0.999)] : peakRadiance;

  const meanDriftPx =
    deeditMeanFlow > 0
      ? deeditMeanFlow
      : calibrated.reduce((acc, b) => acc + b.meanFlowPx, 0) / Math.max(calibrated.length, 1);

  onProgress({ stage: "done", message: "32-bit float HDR fusion complete.", fraction: 1.0 });

  return {
    linearRgb: fused,
    width,
    height,
    stats: {
      measuredEvs: calibrated.map((b) => ({
        targetEv: b.targetEv,
        measuredEv: Number(b.measuredEv.toFixed(2)),
        measuredEvRgb: b.measuredEvRgb.map((v) => Number(v.toFixed(2))),
        meanFlowPx: Number(b.meanFlowPx.toFixed(2)),
        p95FlowPx: Number(b.p95FlowPx.toFixed(2)),
      })),
      peakRadiance: Number(peakRadiance.toFixed(3)),
      p999Radiance: Number(p999Radiance.toFixed(3)),
      hdrFraction: Number((hdrCount / Math.max(n, 1)).toFixed(4)),
      meanDriftPx: Number(meanDriftPx.toFixed(2)),
      elapsedMs: Math.round(performance.now() - t0),
    },
  };
}

// Register Web Worker message handler only in Worker environments
if (typeof self !== "undefined" && typeof self.postMessage === "function" && typeof window === "undefined") {
  self.onmessage = (event) => {
    const msg = event.data;
    if (!msg || msg.type !== "fuse") return;
    try {
      const result = fuseBracketsSync(msg, (progress) => {
        self.postMessage({ type: "progress", ...progress });
      });
      self.postMessage({ type: "done", ...result }, [result.linearRgb.buffer]);
    } catch (err) {
      self.postMessage({
        type: "error",
        message: err instanceof Error ? err.message : String(err),
      });
    }
  };
}
