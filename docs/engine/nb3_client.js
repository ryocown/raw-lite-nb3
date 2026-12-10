/**
 * docs/engine/nb3_client.js
 * Direct client-side BYOK client for Nano Banana 3 (gemini-nano-banana-3) via
 * generativelanguage.googleapis.com. API key stays strictly in memory (never stored
 * in localStorage/sessionStorage or logged).
 */

export const MODEL_ID = "gemini-nano-banana-3";

export const ESTIMATED_COST_USD = {
  "1K": 0.067,
  "2K": 0.134,
  "4K": 0.240,
  "8K": 0.3402,
};

const SUPPORTED_ASPECT_RATIOS = [
  ["1:1", 1.0],
  ["2:3", 2 / 3],
  ["3:2", 3 / 2],
  ["3:4", 3 / 4],
  ["4:3", 4 / 3],
  ["4:5", 4 / 5],
  ["5:4", 5 / 4],
  ["9:16", 9 / 16],
  ["16:9", 16 / 9],
];

const DEEDIT_PROMPT =
  "You are an inverse photo-editing and camera-sensor reconstruction engine. " +
  "The provided photograph is an edited/color-graded 8-bit JPEG export that may have stylized " +
  "white balance shifts, split-toning, boosted exposure, and contrast curves baked in. " +
  "Analyze the baked-in edits and REVERT them to reconstruct the original, unedited, " +
  "neutral straight-out-of-camera RAW photograph (as captured by a full-frame camera sensor " +
  "at natural neutral white balance with a flat, natural tone curve). Specifically:\n" +
  "- Remove artificial color casts, split-toning, and stylized grading; restore natural " +
  "neutral white balance, true-to-life highlights, sky, foliage, and skin/fabric tones.\n" +
  "- Undo pushed exposure and S-curve contrast so midtones, highlights, and shadows sit at " +
  "natural straight-out-of-camera levels with recovered highlight nuance.\n" +
  "- Keep 100% of the exact pixel geometry, framing, edges, and perspective strictly locked " +
  "and pixel-aligned to the input image.\n" +
  "No cropping, no borders, no text, no re-styling.";

function buildSpritePrompt(aspectRatio) {
  return (
    "You are a precision optical exposure simulator for an unedited full-frame camera RAW sensor. " +
    "Generate a seamless 2x2 grid contact sheet containing FOUR exact re-exposed versions " +
    "of the provided photograph in natural, ungraded straight-out-of-camera color, " +
    "with ZERO borders, ZERO gutters, ZERO frames, ZERO gaps, and ZERO text or labels anywhere on the image. " +
    "Every single pixel of the subject, framing, lens geometry, and perspective MUST remain " +
    "100% geometrically identical across all four quadrants — only the camera shutter exposure changes:\n" +
    "- Top-left quadrant: -3.0 EV (deep underexposure, 3 full stops darker than input — 8x less light; " +
    "recover bright sky, clouds, and specular highlights completely without white clipping; midtones and shadows fall very dark).\n" +
    "- Top-right quadrant: -1.5 EV (clear underexposure, 1.5 full stops darker than input — nearly 3x less light; " +
    "recover bright highlights cleanly while keeping midtones rich).\n" +
    "- Bottom-left quadrant: +1.5 EV (moderate overexposure, 1.5 stops brighter than input; " +
    "lift deep shadows and dark textures cleanly with natural photographic detail; brightest highlights clip brighter).\n" +
    "- Bottom-right quadrant: +3.0 EV (bright overexposure, 3 stops brighter than input; " +
    "strongly lift the deepest shadows with realistic photographic detail; highlights blow out cleanly).\n" +
    `Maintain exact ${aspectRatio} aspect ratio for each quadrant (total grid is also ${aspectRatio}). ` +
    "Do not add any dividing lines, white margins, borders, or annotations."
  );
}

export function estimateRunCost({ runDeEdit = true, deeditSize = "2K", spriteSize = "4K" } = {}) {
  const deeditCost = runDeEdit ? (ESTIMATED_COST_USD[deeditSize] ?? 0.134) : 0;
  const spriteCost = ESTIMATED_COST_USD[spriteSize] ?? 0.240;
  return Number((deeditCost + spriteCost).toFixed(3));
}

function inferAspectRatio(width, height) {
  const target = width / Math.max(height, 1);
  let best = "3:2";
  let bestDiff = Infinity;
  for (const [label, ratio] of SUPPORTED_ASPECT_RATIOS) {
    const diff = Math.abs(ratio - target);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = label;
    }
  }
  return best;
}

async function blobOrUrlToBitmap(imageBlobOrDataUrl) {
  if (imageBlobOrDataUrl instanceof Blob) {
    return await createImageBitmap(imageBlobOrDataUrl);
  }
  if (typeof imageBlobOrDataUrl === "string") {
    const resp = await fetch(imageBlobOrDataUrl);
    const blob = await resp.blob();
    return await createImageBitmap(blob);
  }
  throw new Error("Expected Blob, File, or data URL for input image");
}

function createCanvas(width, height) {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

function bitmapToResizedCanvas(bitmap, maxEdge) {
  const scale = Math.min(1, maxEdge / Math.max(bitmap.width, bitmap.height, 1));
  const width = Math.max(1, Math.round(bitmap.width * scale));
  const height = Math.max(1, Math.round(bitmap.height * scale));
  const canvas = createCanvas(width, height);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, 0, 0, width, height);
  return { canvas, ctx, width, height };
}

function canvasToBase64Jpeg(canvas, quality = 0.92) {
  const dataUrl = canvas.toDataURL("image/jpeg", quality);
  return {
    dataUrl,
    base64: dataUrl.split(",")[1],
    mimeType: "image/jpeg",
  };
}

function base64ToBlob(base64, mimeType) {
  const bin = atob(base64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Blob([bytes], { type: mimeType || "image/png" });
}

async function callNb3Api({ apiKey, prompt, base64Image, mimeType, imageSize, aspectRatio }) {
  const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${MODEL_ID}:generateContent`;
  const body = {
    contents: [
      {
        parts: [
          { text: prompt },
          { inlineData: { mimeType, data: base64Image } },
        ],
      },
    ],
    generationConfig: {
      responseModalities: ["IMAGE"],
      imageConfig: {
        aspectRatio,
        imageSize,
      },
    },
  };

  const resp = await fetch(endpoint, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-goog-api-key": apiKey.trim(),
    },
    body: JSON.stringify(body),
  });

  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errJson = await resp.json();
      detail = errJson?.error?.message || detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(`Gemini API error: ${detail}`);
  }

  const data = await resp.json();
  const candidates = data?.candidates || [];
  for (const cand of candidates) {
    const parts = cand?.content?.parts || [];
    for (const part of parts) {
      const inline = part.inlineData || part.inline_data;
      if (inline && inline.data) {
        const mime = inline.mimeType || inline.mime_type || "image/png";
        const blob = base64ToBlob(inline.data, mime);
        const bitmap = await createImageBitmap(blob);
        return { bitmap, base64: inline.data, mimeType: mime };
      }
    }
  }
  throw new Error("Gemini API response did not contain an image.");
}

function bitmapToRgbaAtSize(bitmap, targetW, targetH, sx = 0, sy = 0, sw = bitmap.width, sh = bitmap.height) {
  const canvas = createCanvas(targetW, targetH);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(bitmap, sx, sy, sw, sh, 0, 0, targetW, targetH);
  const imageData = ctx.getImageData(0, 0, targetW, targetH);

  // Also build compact preview thumbnail (<= 320px max edge)
  const pScale = Math.min(1, 320 / Math.max(targetW, targetH, 1));
  const pw = Math.max(1, Math.round(targetW * pScale));
  const ph = Math.max(1, Math.round(targetH * pScale));
  const pCanvas = createCanvas(pw, ph);
  const pCtx = pCanvas.getContext("2d");
  pCtx.drawImage(canvas, 0, 0, pw, ph);
  const previewDataUrl = pCanvas.toDataURL("image/jpeg", 0.85);

  return { rgba: imageData.data, previewDataUrl };
}

/**
 * Run the full NB3 bracket generation directly from the browser using the user's API key.
 */
export async function generateBracketsInBrowser({
  apiKey,
  imageBlobOrDataUrl,
  maxEdge,
  runDeEdit = true,
  deeditSize = "2K",
  spriteSize = "4K",
  onProgress = () => {},
}) {
  if (!apiKey || !apiKey.trim()) {
    throw new Error("Please enter your Gemini API key.");
  }

  const effectiveMaxEdge = maxEdge ?? (spriteSize === "8K" ? 3840 : 1600);

  onProgress({ stage: "prepare", message: "Preparing input JPEG...", fraction: 0.04 });
  const inputBitmap = await blobOrUrlToBitmap(imageBlobOrDataUrl);
  const { canvas: anchorCanvas, ctx: anchorCtx, width, height } = bitmapToResizedCanvas(
    inputBitmap,
    effectiveMaxEdge,
  );
  inputBitmap.close?.();

  const anchorRgba = anchorCtx.getImageData(0, 0, width, height).data;
  const anchorJpeg = canvasToBase64Jpeg(anchorCanvas, 0.92);
  const aspectRatio = inferAspectRatio(width, height);

  let deeditedRgba = null;
  let deeditedPreviewDataUrl = null;
  let spriteInputBase64 = anchorJpeg.base64;
  let spriteInputMime = anchorJpeg.mimeType;

  if (runDeEdit) {
    onProgress({
      stage: "deedit",
      message: `Generating ${deeditSize} neutral de-edit pass via ${MODEL_ID}...`,
      fraction: 0.12,
    });
    const deRes = await callNb3Api({
      apiKey,
      prompt: DEEDIT_PROMPT,
      base64Image: anchorJpeg.base64,
      mimeType: anchorJpeg.mimeType,
      imageSize: deeditSize,
      aspectRatio,
    });
    const deMapped = bitmapToRgbaAtSize(deRes.bitmap, width, height);
    deeditedRgba = deMapped.rgba;
    deeditedPreviewDataUrl = deMapped.previewDataUrl;

    // Feed neutral de-edited anchor into 2x2 exposure bracket generator
    const deCanvas = createCanvas(width, height);
    deCanvas.getContext("2d").drawImage(deRes.bitmap, 0, 0, width, height);
    const deJpeg = canvasToBase64Jpeg(deCanvas, 0.92);
    spriteInputBase64 = deJpeg.base64;
    spriteInputMime = deJpeg.mimeType;
    deRes.bitmap.close?.();
  }

  onProgress({
    stage: "brackets",
    message: `Generating ${spriteSize} 2×2 exposure brackets (-3, -1.5, +1.5, +3 EV)...`,
    fraction: runDeEdit ? 0.48 : 0.25,
  });

  const spriteRes = await callNb3Api({
    apiKey,
    prompt: buildSpritePrompt(aspectRatio),
    base64Image: spriteInputBase64,
    mimeType: spriteInputMime,
    imageSize: spriteSize,
    aspectRatio,
  });

  onProgress({ stage: "slice", message: "Slicing 2×2 sprite sheet into 4 brackets...", fraction: 0.85 });

  const sw = spriteRes.bitmap.width;
  const sh = spriteRes.bitmap.height;
  const mx = Math.floor(sw / 2);
  const my = Math.floor(sh / 2);

  const quadrantSpecs = [
    { targetEv: -3.0, sx: 0, sy: 0, qw: mx, qh: my },
    { targetEv: -1.5, sx: mx, sy: 0, qw: sw - mx, qh: my },
    { targetEv: 1.5, sx: 0, sy: my, qw: mx, qh: sh - my },
    { targetEv: 3.0, sx: mx, sy: my, qw: sw - mx, qh: sh - my },
  ];

  const brackets = quadrantSpecs.map((q) => {
    const { rgba, previewDataUrl } = bitmapToRgbaAtSize(
      spriteRes.bitmap,
      width,
      height,
      q.sx,
      q.sy,
      q.qw,
      q.qh,
    );
    return {
      targetEv: q.targetEv,
      rgba,
      width,
      height,
      previewDataUrl,
    };
  });

  spriteRes.bitmap.close?.();

  onProgress({ stage: "brackets_done", message: "Brackets ready for Web Worker fusion.", fraction: 1.0 });

  return {
    anchorRgba,
    deeditedRgba,
    brackets,
    width,
    height,
    anchorDataUrl: anchorJpeg.dataUrl,
    deeditedPreviewDataUrl,
    estimatedCostUsd: estimateRunCost({ runDeEdit, deeditSize, spriteSize }),
  };
}
