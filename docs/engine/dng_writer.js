/**
 * docs/engine/dng_writer.js
 * Pure-JS DataView encoder for Lightroom- and LibRaw-compatible:
 *  - 32-bit IEEE float Linear DNG (DNG 1.4, PhotometricInterpretation=34892 LinearRaw)
 *  - 32-bit IEEE float Linear sRGB TIFF
 * Zero external dependencies; runs in both Browser and Node.js.
 */

// Standard CIE XYZ (D65) -> Linear sRGB matrix (row-major 3x3), scaled by 10000 as SRATIONALs
const COLOR_MATRIX_1_SRATIONAL = [
  32405, 10000, -15371, 10000, -4985, 10000,
  -9693, 10000,  18760, 10000,   416, 10000,
    556, 10000,  -2040, 10000, 10572, 10000,
];

const TYPE_BYTE = 1;
const TYPE_ASCII = 2;
const TYPE_SHORT = 3;
const TYPE_LONG = 4;
const TYPE_RATIONAL = 5;
const TYPE_SRATIONAL = 10;

const TYPE_SIZE = {
  [TYPE_BYTE]: 1,
  [TYPE_ASCII]: 1,
  [TYPE_SHORT]: 2,
  [TYPE_LONG]: 4,
  [TYPE_RATIONAL]: 8,
  [TYPE_SRATIONAL]: 8,
};

function asciiBytes(str) {
  const bytes = new Uint8Array(str.length + 1);
  for (let i = 0; i < str.length; i++) {
    bytes[i] = str.charCodeAt(i) & 0x7f;
  }
  bytes[str.length] = 0;
  return bytes;
}

function encodeTagValue(type, values) {
  if (type === TYPE_ASCII) {
    return asciiBytes(values);
  }
  const arr = Array.isArray(values) ? values : [values];
  if (type === TYPE_BYTE) {
    return new Uint8Array(arr);
  }
  if (type === TYPE_SHORT) {
    const buf = new ArrayBuffer(arr.length * 2);
    const dv = new DataView(buf);
    for (let i = 0; i < arr.length; i++) dv.setUint16(i * 2, arr[i], true);
    return new Uint8Array(buf);
  }
  if (type === TYPE_LONG) {
    const buf = new ArrayBuffer(arr.length * 4);
    const dv = new DataView(buf);
    for (let i = 0; i < arr.length; i++) dv.setUint32(i * 4, arr[i] >>> 0, true);
    return new Uint8Array(buf);
  }
  if (type === TYPE_RATIONAL) {
    const buf = new ArrayBuffer(arr.length * 4);
    const dv = new DataView(buf);
    for (let i = 0; i < arr.length; i++) dv.setUint32(i * 4, arr[i] >>> 0, true);
    return new Uint8Array(buf);
  }
  if (type === TYPE_SRATIONAL) {
    const buf = new ArrayBuffer(arr.length * 4);
    const dv = new DataView(buf);
    for (let i = 0; i < arr.length; i++) dv.setInt32(i * 4, arr[i] | 0, true);
    return new Uint8Array(buf);
  }
  throw new Error(`Unsupported TIFF tag type: ${type}`);
}

function tagCount(type, values) {
  if (type === TYPE_ASCII) return values.length + 1;
  const arr = Array.isArray(values) ? values : [values];
  if (type === TYPE_RATIONAL || type === TYPE_SRATIONAL) return arr.length / 2;
  return arr.length;
}

function align4(n) {
  return (n + 3) & ~3;
}

function buildFloat32TiffOrDng(linearRgb, width, height, isDng, options = {}) {
  const expectedLen = width * height * 3;
  if (!linearRgb || linearRgb.length < expectedLen) {
    throw new Error(`Expected Float32Array of length >= ${expectedLen}, got ${linearRgb?.length}`);
  }

  const cameraModel = options.cameraModel || "RAW-Lite NB3";
  const software = options.software || "RAW-Lite NB3 Browser";
  const baselineExposure = typeof options.baselineExposure === "number" ? options.baselineExposure : 0.0;
  const pixelByteCount = expectedLen * 4;

  // Placeholder StripOffsets (273) will be patched once header/IFD/extra-data size is known
  const entries = [
    { tag: 254, type: TYPE_LONG, values: 0 },                                  // NewSubfileType = 0 (full-res)
    { tag: 256, type: TYPE_LONG, values: width },                              // ImageWidth
    { tag: 257, type: TYPE_LONG, values: height },                             // ImageLength
    { tag: 258, type: TYPE_SHORT, values: [32, 32, 32] },                      // BitsPerSample
    { tag: 259, type: TYPE_SHORT, values: 1 },                                 // Compression = 1 (None)
    { tag: 262, type: TYPE_SHORT, values: isDng ? 34892 : 2 },                 // PhotometricInterpretation (LinearRaw vs RGB)
    { tag: 271, type: TYPE_ASCII, values: "RAW-Lite" },                        // Make
    { tag: 272, type: TYPE_ASCII, values: cameraModel },                       // Model
    { tag: 273, type: TYPE_LONG, values: 0 },                                  // StripOffsets (patched below)
    { tag: 274, type: TYPE_SHORT, values: 1 },                                 // Orientation = 1
    { tag: 277, type: TYPE_SHORT, values: 3 },                                 // SamplesPerPixel
    { tag: 278, type: TYPE_LONG, values: height },                             // RowsPerStrip
    { tag: 279, type: TYPE_LONG, values: pixelByteCount },                     // StripByteCounts
    { tag: 284, type: TYPE_SHORT, values: 1 },                                 // PlanarConfiguration = 1 (Chunky)
    { tag: 305, type: TYPE_ASCII, values: software },                          // Software
    { tag: 339, type: TYPE_SHORT, values: [3, 3, 3] },                         // SampleFormat = IEEEFP
  ];

  if (isDng) {
    const beNum = Math.round(baselineExposure * 1000);
    entries.push(
      { tag: 50706, type: TYPE_BYTE, values: [1, 4, 0, 0] },                   // DNGVersion 1.4.0.0
      { tag: 50707, type: TYPE_BYTE, values: [1, 4, 0, 0] },                   // DNGBackwardVersion 1.4.0.0
      { tag: 50708, type: TYPE_ASCII, values: cameraModel },                   // UniqueCameraModel
      { tag: 50714, type: TYPE_SHORT, values: [0, 0, 0] },                     // BlackLevel
      { tag: 50717, type: TYPE_LONG, values: [1, 1, 1] },                      // WhiteLevel (float nominal 1.0)
      { tag: 50718, type: TYPE_RATIONAL, values: [1, 1, 1, 1] },               // DefaultScale
      { tag: 50719, type: TYPE_LONG, values: [0, 0] },                         // DefaultCropOrigin
      { tag: 50720, type: TYPE_LONG, values: [width, height] },                // DefaultCropSize
      { tag: 50721, type: TYPE_SRATIONAL, values: COLOR_MATRIX_1_SRATIONAL },  // ColorMatrix1 (XYZ D65 -> Linear sRGB)
      { tag: 50728, type: TYPE_RATIONAL, values: [1, 1, 1, 1, 1, 1] },         // AsShotNeutral
      { tag: 50730, type: TYPE_SRATIONAL, values: [beNum, 1000] },             // BaselineExposure
      { tag: 50778, type: TYPE_SHORT, values: 21 },                            // CalibrationIlluminant1 = D65
      { tag: 50829, type: TYPE_LONG, values: [0, 0, height, width] },          // ActiveArea
      { tag: 50879, type: TYPE_SHORT, values: 0 },                             // ColorimetricReference = scene-referred
    );
  } else {
    entries.push({
      tag: 270,
      type: TYPE_ASCII,
      values: "Linear sRGB 32-bit float HDR (RAW-Lite NB3)",
    });
  }

  // TIFF spec requires IFD entries sorted in strictly ascending Tag ID order
  entries.sort((a, b) => a.tag - b.tag);

  const ifdOffset = 8;
  const ifdSize = 2 + entries.length * 12 + 4;
  let dataCursor = align4(ifdOffset + ifdSize);

  const encodedEntries = entries.map((entry) => {
    const bytes = encodeTagValue(entry.type, entry.values);
    const count = tagCount(entry.type, entry.values);
    let offset = 0;
    if (bytes.length > 4) {
      offset = dataCursor;
      dataCursor = align4(dataCursor + bytes.length);
    }
    return { ...entry, bytes, count, offset };
  });

  const pixelDataOffset = align4(dataCursor);
  const totalBytes = pixelDataOffset + pixelByteCount;

  // Patch StripOffsets (tag 273) now that pixelDataOffset is known
  for (const e of encodedEntries) {
    if (e.tag === 273) {
      e.bytes = encodeTagValue(TYPE_LONG, pixelDataOffset);
      break;
    }
  }

  const outBuf = new ArrayBuffer(totalBytes);
  const outU8 = new Uint8Array(outBuf);
  const dv = new DataView(outBuf);

  // TIFF Little-Endian Header ("II", 42, IFD0 offset)
  outU8[0] = 0x49;
  outU8[1] = 0x49;
  dv.setUint16(2, 42, true);
  dv.setUint32(4, ifdOffset, true);

  // Write IFD0
  let pos = ifdOffset;
  dv.setUint16(pos, encodedEntries.length, true);
  pos += 2;

  for (const e of encodedEntries) {
    dv.setUint16(pos, e.tag, true);
    dv.setUint16(pos + 2, e.type, true);
    dv.setUint32(pos + 4, e.count, true);
    if (e.bytes.length <= 4) {
      outU8.set(e.bytes, pos + 8);
    } else {
      dv.setUint32(pos + 8, e.offset, true);
      outU8.set(e.bytes, e.offset);
    }
    pos += 12;
  }

  // Next IFD offset = 0
  dv.setUint32(pos, 0, true);

  // Write sanitized IEEE float32 RGB pixels (little-endian)
  const f32View = new DataView(outBuf, pixelDataOffset, pixelByteCount);
  for (let i = 0; i < expectedLen; i++) {
    let v = linearRgb[i];
    if (!Number.isFinite(v) || v < 0) v = 0;
    else if (v > 16.0) v = 16.0;
    f32View.setFloat32(i * 4, v, true);
  }

  return outU8;
}

/**
 * Encode scene-linear Float32Array (W*H*3) as an uncompressed 32-bit float Linear DNG 1.4.
 */
export function encodeLinearDng(linearRgb, width, height, options = {}) {
  return buildFloat32TiffOrDng(linearRgb, width, height, true, options);
}

/**
 * Encode scene-linear Float32Array (W*H*3) as an uncompressed 32-bit float Linear sRGB TIFF.
 */
export function encodeLinearTiff(linearRgb, width, height, options = {}) {
  return buildFloat32TiffOrDng(linearRgb, width, height, false, options);
}

/**
 * Trigger a client-side file download from a Uint8Array in the browser.
 */
export function downloadUint8Array(bytes, filename, mimeType = "application/octet-stream") {
  const blob = new Blob([bytes], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
