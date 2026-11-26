import zlib from 'node:zlib';

export interface DecodedPng {
  width: number;
  height: number;
  rgba: Uint8Array;
}

export interface CanvasRegionStats {
  pixelCount: number;
  meanR: number;
  meanG: number;
  meanB: number;
  lumMean: number;
  lumStdDev: number;
  distinctRgbBuckets: number;
  cyanLikePixels: number;
  darkMaskPixels: number;
  deepOceanOrMaskPixels: number;
  nonBlank: boolean;
}

export interface FrameDiffStats {
  comparedPixels: number;
  changedPixels: number;
  changedRatio: number;
  maxChannelDelta: number;
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

export function decodePng(buf: Buffer): DecodedPng {
  const pngSig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  if (buf.length < 24 || !buf.subarray(0, 8).equals(pngSig)) {
    throw new Error('Invalid PNG signature');
  }

  let width = 0;
  let height = 0;
  let bitDepth = 8;
  let colorType = 6;
  const idatChunks: Buffer[] = [];

  let offset = 8;
  while (offset + 8 <= buf.length) {
    const length = buf.readUInt32BE(offset);
    const type = buf.subarray(offset + 4, offset + 8).toString('ascii');
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (dataEnd + 4 > buf.length) break;

    if (type === 'IHDR') {
      width = buf.readUInt32BE(dataStart);
      height = buf.readUInt32BE(dataStart + 4);
      bitDepth = buf.readUInt8(dataStart + 8);
      colorType = buf.readUInt8(dataStart + 9);
    } else if (type === 'IDAT') {
      idatChunks.push(buf.subarray(dataStart, dataEnd));
    } else if (type === 'IEND') {
      break;
    }
    offset = dataEnd + 4;
  }

  if (width <= 0 || height <= 0 || bitDepth !== 8) {
    throw new Error(`Unsupported PNG format (${width}x${height}, bitDepth=${bitDepth})`);
  }

  const channels = colorType === 6 ? 4 : colorType === 2 ? 3 : 0;
  if (channels === 0) {
    throw new Error(`Unsupported PNG colorType=${colorType}`);
  }

  const compressed = Buffer.concat(idatChunks);
  const raw = zlib.inflateSync(compressed);
  const stride = width * channels;
  const unfiltered = new Uint8Array(height * stride);
  const rgba = new Uint8Array(width * height * 4);

  for (let y = 0; y < height; y++) {
    const rowInStart = y * (stride + 1);
    const filterType = raw[rowInStart];
    const rowOutStart = y * stride;

    for (let x = 0; x < stride; x++) {
      const val = raw[rowInStart + 1 + x];
      const left = x >= channels ? unfiltered[rowOutStart + x - channels] : 0;
      const up = y > 0 ? unfiltered[rowOutStart - stride + x] : 0;
      const upLeft =
        y > 0 && x >= channels ? unfiltered[rowOutStart - stride + x - channels] : 0;

      let recon = val;
      if (filterType === 1) recon = (val + left) & 0xff;
      else if (filterType === 2) recon = (val + up) & 0xff;
      else if (filterType === 3) recon = (val + ((left + up) >> 1)) & 0xff;
      else if (filterType === 4) recon = (val + paethPredictor(left, up, upLeft)) & 0xff;

      unfiltered[rowOutStart + x] = recon;
    }

    for (let px = 0; px < width; px++) {
      const srcIdx = rowOutStart + px * channels;
      const dstIdx = (y * width + px) * 4;
      rgba[dstIdx] = unfiltered[srcIdx];
      rgba[dstIdx + 1] = unfiltered[srcIdx + 1];
      rgba[dstIdx + 2] = unfiltered[srcIdx + 2];
      rgba[dstIdx + 3] = channels === 4 ? unfiltered[srcIdx + 3] : 255;
    }
  }

  return { width, height, rgba };
}

export function analyzeRegionStats(
  pngBuf: Buffer,
  region = { x0Frac: 0.15, y0Frac: 0.12, x1Frac: 0.85, y1Frac: 0.85 },
): CanvasRegionStats {
  const { width, height, rgba } = decodePng(pngBuf);
  const x0 = Math.max(0, Math.floor(width * region.x0Frac));
  const x1 = Math.min(width, Math.ceil(width * region.x1Frac));
  const y0 = Math.max(0, Math.floor(height * region.y0Frac));
  const y1 = Math.min(height, Math.ceil(height * region.y1Frac));

  let pixelCount = 0;
  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumLum = 0;
  let sumLumSq = 0;
  let cyanLikePixels = 0;
  let darkMaskPixels = 0;
  let deepOceanOrMaskPixels = 0;
  const buckets = new Set<number>();

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = (y * width + x) * 4;
      const r = rgba[idx];
      const g = rgba[idx + 1];
      const b = rgba[idx + 2];
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;

      pixelCount++;
      sumR += r;
      sumG += g;
      sumB += b;
      sumLum += lum;
      sumLumSq += lum * lum;

      const bucket = ((r >> 4) << 8) | ((g >> 4) << 4) | (b >> 4);
      buckets.add(bucket);

      if (g >= 140 && b >= 160 && r <= 140) cyanLikePixels++;
      // Strict #050811 mask pixel check (excludes #000000 and #071124 deep ocean)
      if (r <= 14 && g <= 18 && b <= 28 && b > r + 4) darkMaskPixels++;
      if (r <= 20 && g <= 25 && b <= 45) deepOceanOrMaskPixels++;
    }
  }

  const lumMean = pixelCount > 0 ? sumLum / pixelCount : 0;
  const variance =
    pixelCount > 0 ? Math.max(0, sumLumSq / pixelCount - lumMean * lumMean) : 0;
  const lumStdDev = Math.sqrt(variance);

  return {
    pixelCount,
    meanR: pixelCount > 0 ? sumR / pixelCount : 0,
    meanG: pixelCount > 0 ? sumG / pixelCount : 0,
    meanB: pixelCount > 0 ? sumB / pixelCount : 0,
    lumMean,
    lumStdDev,
    distinctRgbBuckets: buckets.size,
    cyanLikePixels,
    darkMaskPixels,
    deepOceanOrMaskPixels,
    nonBlank:
      (lumStdDev > 5 && buckets.size > 10) ||
      (lumStdDev > 15 && cyanLikePixels >= 50),
  };
}

export function computeFrameBufferDiff(
  pngA: Buffer,
  pngB: Buffer,
  region = { x0Frac: 0.15, y0Frac: 0.15, x1Frac: 0.85, y1Frac: 0.85 },
): FrameDiffStats {
  const a = decodePng(pngA);
  const b = decodePng(pngB);
  if (a.width !== b.width || a.height !== b.height) {
    throw new Error(`PNG dimensions mismatch: ${a.width}x${a.height} vs ${b.width}x${b.height}`);
  }

  const x0 = Math.max(0, Math.floor(a.width * region.x0Frac));
  const x1 = Math.min(a.width, Math.ceil(a.width * region.x1Frac));
  const y0 = Math.max(0, Math.floor(a.height * region.y0Frac));
  const y1 = Math.min(a.height, Math.ceil(a.height * region.y1Frac));

  let comparedPixels = 0;
  let changedPixels = 0;
  let maxChannelDelta = 0;

  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = (y * a.width + x) * 4;
      const dr = Math.abs(a.rgba[idx] - b.rgba[idx]);
      const dg = Math.abs(a.rgba[idx + 1] - b.rgba[idx + 1]);
      const db = Math.abs(a.rgba[idx + 2] - b.rgba[idx + 2]);
      const d = Math.max(dr, dg, db);
      if (d > maxChannelDelta) maxChannelDelta = d;
      if (d >= 6) changedPixels++;
      comparedPixels++;
    }
  }

  return {
    comparedPixels,
    changedPixels,
    changedRatio: comparedPixels > 0 ? changedPixels / comparedPixels : 0,
    maxChannelDelta,
  };
}
