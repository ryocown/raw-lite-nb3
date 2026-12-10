/**
 * docs/engine/optical_flow.js
 * Pure-JS coarse-to-fine pyramidal inverse-compositional Lucas-Kanade optical flow
 * with exposure-matched luminance preprocessing and clipped-region flow damping.
 * Zero WASM or external dependencies.
 */

export function srgbToLinearScalar(v) {
  const x = v <= 0 ? 0 : v >= 1 ? 1 : v;
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

export function linearToSrgbScalar(v) {
  const x = v <= 0 ? 0 : v >= 1 ? 1 : v;
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(Math.max(x, 1e-12), 1.0 / 2.4) - 0.055;
}

// Fast 256-entry sRGB -> linear LUT for uint8 inputs
const SRGB_U8_TO_LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  SRGB_U8_TO_LIN[i] = srgbToLinearScalar(i / 255.0);
}

export function srgbU8ToLinear(u8Val) {
  return SRGB_U8_TO_LIN[u8Val & 255];
}

function rgbaToGray(rgba, width, height) {
  const n = width * height;
  const gray = new Float32Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    gray[i] = 0.2126 * rgba[j] + 0.7152 * rgba[j + 1] + 0.0722 * rgba[j + 2];
  }
  return gray;
}

/**
 * Exposure-match bracket grayscale to anchor grayscale using a robust scalar gain
 * estimated strictly on mutually-unclipped pixels (20..235).
 */
function exposureMatchGray(anchorGray, bracketGray, n) {
  const step = Math.max(1, Math.floor(n / 20000));
  const ratios = [];
  for (let i = 0; i < n; i += step) {
    const a = anchorGray[i];
    const b = bracketGray[i];
    if (a >= 20 && a <= 235 && b >= 20 && b <= 235) {
      const al = SRGB_U8_TO_LIN[Math.round(a)];
      const bl = SRGB_U8_TO_LIN[Math.round(b)];
      if (bl > 1e-5) ratios.push(al / bl);
    }
  }
  let gain = 1.0;
  if (ratios.length >= 64) {
    ratios.sort((x, y) => x - y);
    gain = Math.max(1 / 64, Math.min(64, ratios[ratios.length >> 1]));
  }

  const aNorm = new Float32Array(n);
  const bNorm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    aNorm[i] = anchorGray[i] / 255.0;
    const bl = srgbToLinearScalar(bracketGray[i] / 255.0);
    bNorm[i] = linearToSrgbScalar(bl * gain);
  }
  return { aNorm, bNorm };
}

function downsample2x(src, w, h) {
  const nw = Math.max(1, w >> 1);
  const nh = Math.max(1, h >> 1);
  const dst = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const sy0 = Math.min(h - 1, y * 2);
    const sy1 = Math.min(h - 1, sy0 + 1);
    const row0 = sy0 * w;
    const row1 = sy1 * w;
    const drow = y * nw;
    for (let x = 0; x < nw; x++) {
      const sx0 = Math.min(w - 1, x * 2);
      const sx1 = Math.min(w - 1, sx0 + 1);
      dst[drow + x] = 0.25 * (src[row0 + sx0] + src[row0 + sx1] + src[row1 + sx0] + src[row1 + sx1]);
    }
  }
  return { data: dst, w: nw, h: nh };
}

function upsampleFlow(src, sw, sh, dw, dh, scaleFactor) {
  const dst = new Float32Array(dw * dh);
  const rx = sw / dw;
  const ry = sh / dh;
  for (let y = 0; y < dh; y++) {
    const sy = Math.max(0, Math.min(sh - 1.0001, (y + 0.5) * ry - 0.5));
    const y0 = sy | 0;
    const y1 = Math.min(sh - 1, y0 + 1);
    const fy = sy - y0;
    const row0 = y0 * sw;
    const row1 = y1 * sw;
    const drow = y * dw;
    for (let x = 0; x < dw; x++) {
      const sx = Math.max(0, Math.min(sw - 1.0001, (x + 0.5) * rx - 0.5));
      const x0 = sx | 0;
      const x1 = Math.min(sw - 1, x0 + 1);
      const fx = sx - x0;
      const v0 = src[row0 + x0] * (1 - fx) + src[row0 + x1] * fx;
      const v1 = src[row1 + x0] * (1 - fx) + src[row1 + x1] * fx;
      dst[drow + x] = (v0 * (1 - fy) + v1 * fy) * scaleFactor;
    }
  }
  return dst;
}

/**
 * Fast O(N) separable box blur (radius r) in-place-friendly with reusable scratch buffer.
 */
function boxBlur(src, dst, tmp, w, h, r) {
  const inv = 1.0 / (2 * r + 1);
  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let acc = src[row] * (r + 1);
    for (let k = 1; k <= r; k++) acc += src[row + Math.min(w - 1, k)];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = acc * inv;
      const addIdx = Math.min(w - 1, x + r + 1);
      const subIdx = Math.max(0, x - r);
      acc += src[row + addIdx] - src[row + subIdx];
    }
  }
  // Vertical pass
  for (let x = 0; x < w; x++) {
    let acc = tmp[x] * (r + 1);
    for (let k = 1; k <= r; k++) acc += tmp[Math.min(h - 1, k) * w + x];
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = acc * inv;
      const addY = Math.min(h - 1, y + r + 1);
      const subY = Math.max(0, y - r);
      acc += tmp[addY * w + x] - tmp[subY * w + x];
    }
  }
}

function sampleBilinear(img, w, h, x, y) {
  const cx = x <= 0 ? 0 : x >= w - 1 ? w - 1.0001 : x;
  const cy = y <= 0 ? 0 : y >= h - 1 ? h - 1.0001 : y;
  const x0 = cx | 0;
  const y0 = cy | 0;
  const x1 = x0 + 1 < w ? x0 + 1 : x0;
  const y1 = y0 + 1 < h ? y0 + 1 : y0;
  const fx = cx - x0;
  const fy = cy - y0;
  const r0 = y0 * w;
  const r1 = y1 * w;
  const v0 = img[r0 + x0] * (1 - fx) + img[r0 + x1] * fx;
  const v1 = img[r1 + x0] * (1 - fx) + img[r1 + x1] * fx;
  return v0 * (1 - fy) + v1 * fy;
}

/**
 * Inverse-compositional Lucas-Kanade refinement at one pyramid level.
 */
function refineLevelLK(I0, I1, u, v, w, h, iterations = 3, winRadius = 4) {
  const n = w * h;
  const Ix = new Float32Array(n);
  const Iy = new Float32Array(n);
  const Ixx = new Float32Array(n);
  const Iyy = new Float32Array(n);
  const Ixy = new Float32Array(n);

  // Precompute spatial gradients of anchor I0
  for (let y = 0; y < h; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y + 1 < h ? y + 1 : h - 1;
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x + 1 < w ? x + 1 : w - 1;
      const gx = 0.5 * (I0[row + xp] - I0[row + xm]);
      const gy = 0.5 * (I0[yp * w + x] - I0[ym * w + x]);
      const idx = row + x;
      Ix[idx] = gx;
      Iy[idx] = gy;
      Ixx[idx] = gx * gx;
      Iyy[idx] = gy * gy;
      Ixy[idx] = gx * gy;
    }
  }

  const tmp = new Float32Array(n);
  const sIxx = new Float32Array(n);
  const sIyy = new Float32Array(n);
  const sIxy = new Float32Array(n);
  boxBlur(Ixx, sIxx, tmp, w, h, winRadius);
  boxBlur(Iyy, sIyy, tmp, w, h, winRadius);
  boxBlur(Ixy, sIxy, tmp, w, h, winRadius);

  const Ixt = new Float32Array(n);
  const Iyt = new Float32Array(n);
  const sIxt = new Float32Array(n);
  const sIyt = new Float32Array(n);
  const uSmooth = new Float32Array(n);
  const vSmooth = new Float32Array(n);

  const reg = 0.0025;
  for (let iter = 0; iter < iterations; iter++) {
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const idx = row + x;
        const warped = sampleBilinear(I1, w, h, x + u[idx], y + v[idx]);
        const it = warped - I0[idx];
        Ixt[idx] = Ix[idx] * it;
        Iyt[idx] = Iy[idx] * it;
      }
    }
    boxBlur(Ixt, sIxt, tmp, w, h, winRadius);
    boxBlur(Iyt, sIyt, tmp, w, h, winRadius);

    for (let i = 0; i < n; i++) {
      const a = sIxx[i] + reg;
      const b = sIxy[i];
      const d = sIyy[i] + reg;
      const det = a * d - b * b;
      if (det > 1e-8) {
        const du = -(d * sIxt[i] - b * sIyt[i]) / det;
        const dv = -(-b * sIxt[i] + a * sIyt[i]) / det;
        // Clamp per-iteration update for stability
        u[i] += Math.max(-2.5, Math.min(2.5, du));
        v[i] += Math.max(-2.5, Math.min(2.5, dv));
      }
    }

    // Light spatial regularization between iterations
    boxBlur(u, uSmooth, tmp, w, h, 2);
    boxBlur(v, vSmooth, tmp, w, h, 2);
    u.set(uSmooth);
    v.set(vSmooth);
  }
}

/**
 * Align `bracketRgba` (Uint8ClampedArray W*H*4) onto `anchorRgba` (Uint8ClampedArray W*H*4)
 * using coarse-to-fine pyramidal Lucas-Kanade optical flow with clipped-region damping.
 */
export function alignBracketPyramidal(anchorRgba, bracketRgba, width, height, opts = {}) {
  const n = width * height;
  const anchorGray = rgbaToGray(anchorRgba, width, height);
  const bracketGray = rgbaToGray(bracketRgba, width, height);
  const { aNorm, bNorm } = exposureMatchGray(anchorGray, bracketGray, n);

  // Build pyramid down to ~64-128px on the shortest edge
  const pyrA = [{ data: aNorm, w: width, h: height }];
  const pyrB = [{ data: bNorm, w: width, h: height }];
  while (Math.min(pyrA[pyrA.length - 1].w, pyrA[pyrA.length - 1].h) > 96 && pyrA.length < 5) {
    const prevA = pyrA[pyrA.length - 1];
    const prevB = pyrB[pyrB.length - 1];
    pyrA.push(downsample2x(prevA.data, prevA.w, prevA.h));
    pyrB.push(downsample2x(prevB.data, prevB.w, prevB.h));
  }

  // Solve coarse-to-fine down to level 1 (half-res) for speed (~100ms/bracket),
  // or level 0 if the image is already small (<= 512px).
  const finestLevel = Math.max(width, height) > 640 ? 1 : 0;
  const coarsest = pyrA.length - 1;

  let u = new Float32Array(pyrA[coarsest].w * pyrA[coarsest].h);
  let v = new Float32Array(pyrA[coarsest].w * pyrA[coarsest].h);

  for (let lvl = coarsest; lvl >= finestLevel; lvl--) {
    const la = pyrA[lvl];
    const lb = pyrB[lvl];
    if (lvl < coarsest) {
      const prev = pyrA[lvl + 1];
      u = upsampleFlow(u, prev.w, prev.h, la.w, la.h, la.w / prev.w);
      v = upsampleFlow(v, prev.w, prev.h, la.w, la.h, la.h / prev.h);
    }
    const iters = lvl === finestLevel ? 3 : 4;
    const winR = lvl === coarsest ? 3 : 4;
    refineLevelLK(la.data, lb.data, u, v, la.w, la.h, iters, winR);
  }

  // Upsample flow to full resolution if we stopped at level 1
  if (finestLevel > 0) {
    const fl = pyrA[finestLevel];
    u = upsampleFlow(u, fl.w, fl.h, width, height, width / fl.w);
    v = upsampleFlow(v, fl.w, fl.h, width, height, height / fl.h);
  }

  // Compute robust median flow on mutually well-exposed pixels (12..238)
  const step = Math.max(1, Math.floor(n / 20000));
  const dxSamples = [];
  const dySamples = [];
  for (let i = 0; i < n; i += step) {
    if (anchorGray[i] >= 12 && anchorGray[i] <= 238 && bracketGray[i] >= 12 && bracketGray[i] <= 238) {
      dxSamples.push(u[i]);
      dySamples.push(v[i]);
    }
  }
  let medDx = 0;
  let medDy = 0;
  if (dxSamples.length >= 64) {
    dxSamples.sort((a, b) => a - b);
    dySamples.sort((a, b) => a - b);
    medDx = dxSamples[dxSamples.length >> 1];
    medDy = dySamples[dySamples.length >> 1];
  }

  // Soft validity mask for clipped-region damping
  const validMask = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    validMask[i] =
      anchorGray[i] >= 12 && anchorGray[i] <= 238 && bracketGray[i] >= 12 && bracketGray[i] <= 238 ? 1.0 : 0.0;
  }
  const validSoft = new Float32Array(n);
  const tmpMask = new Float32Array(n);
  boxBlur(validMask, validSoft, tmpMask, width, height, 6);

  const maxLocalDisp = opts.maxLocalDisp || Math.min(14.0, 0.02 * Math.max(width, height));
  const flowMag = new Float32Array(n);
  let flowSum = 0;

  for (let i = 0; i < n; i++) {
    const wv = validSoft[i];
    let fx = wv * u[i] + (1 - wv) * medDx;
    let fy = wv * v[i] + (1 - wv) * medDy;
    const rdx = fx - medDx;
    const rdy = fy - medDy;
    const rmag = Math.hypot(rdx, rdy);
    if (rmag > maxLocalDisp) {
      const s = maxLocalDisp / rmag;
      fx = medDx + rdx * s;
      fy = medDy + rdy * s;
    }
    u[i] = fx;
    v[i] = fy;
    const m = Math.hypot(fx, fy);
    flowMag[i] = m;
    flowSum += m;
  }

  // Bilinearly warp bracketRgba -> warpedRgba (Float32Array W*H*4 in [0, 255])
  // and compute normalized structural warp residual
  const warpedRgba = new Float32Array(n * 4);
  const residualRaw = new Float32Array(n);
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      const idx = row + x;
      const sx = Math.max(0, Math.min(width - 1.0001, x + u[idx]));
      const sy = Math.max(0, Math.min(height - 1.0001, y + v[idx]));
      const x0 = sx | 0;
      const y0 = sy | 0;
      const x1 = x0 + 1 < width ? x0 + 1 : x0;
      const y1 = y0 + 1 < height ? y0 + 1 : y0;
      const fx = sx - x0;
      const fy = sy - y0;

      const i00 = (y0 * width + x0) * 4;
      const i10 = (y0 * width + x1) * 4;
      const i01 = (y1 * width + x0) * 4;
      const i11 = (y1 * width + x1) * 4;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const dstIdx = idx * 4;
      warpedRgba[dstIdx] =
        bracketRgba[i00] * w00 + bracketRgba[i10] * w10 + bracketRgba[i01] * w01 + bracketRgba[i11] * w11;
      warpedRgba[dstIdx + 1] =
        bracketRgba[i00 + 1] * w00 + bracketRgba[i10 + 1] * w10 + bracketRgba[i01 + 1] * w01 + bracketRgba[i11 + 1] * w11;
      warpedRgba[dstIdx + 2] =
        bracketRgba[i00 + 2] * w00 + bracketRgba[i10 + 2] * w10 + bracketRgba[i01 + 2] * w01 + bracketRgba[i11 + 2] * w11;
      warpedRgba[dstIdx + 3] = 255;

      const bSample = sampleBilinear(bNorm, width, height, sx, sy);
      residualRaw[idx] = Math.abs(aNorm[idx] - bSample);
    }
  }

  const residual = new Float32Array(n);
  boxBlur(residualRaw, residual, tmpMask, width, height, 2);

  // Sample p95 flow and mean residual
  const flowSub = [];
  let resSum = 0;
  for (let i = 0; i < n; i += step) flowSub.push(flowMag[i]);
  for (let i = 0; i < n; i++) resSum += residual[i];
  flowSub.sort((a, b) => a - b);
  const p95FlowPx = flowSub.length ? flowSub[Math.floor(flowSub.length * 0.95)] : 0;

  return {
    warpedRgba,
    flowMag,
    residual,
    meanFlowPx: flowSum / Math.max(n, 1),
    p95FlowPx,
    meanResidual: resSum / Math.max(n, 1),
  };
}
