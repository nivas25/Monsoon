/**
 * gridColorEngine.ts
 *
 * Bilinear upsampler + scientific colormap engine for the 32×36 ERA5 grid.
 * - Input: [32, 36] float array (Lat index 0 = 6.5°N, index 31 = 37.5°N)
 * - Output: 360×320 RGBA ImageData on an offscreen canvas
 * - Y-axis flip: canvas row 0 = north (37.5°N), data row 0 = south (6.5°N)
 * - alpha=0 on low/neutral values so 3D terrain shines through.
 * - All custom logic — no library copies.
 */

import { CHANNEL_METADATA, INDIA_GRID } from '@/lib/constants';
import { deltaStops } from '@/lib/forecast';
import type { ColorStop, ValueRange, WeatherChannelId } from '@/types/climate';

export const CANVAS_W = 360;
export const CANVAS_H = 320;

// ─── Bilinear Interpolation ───────────────────────────────────────────────────

/**
 * Bilinearly interpolates a [32×36] flat Float32Array onto a [CANVAS_H×CANVAS_W] pixel grid.
 * Canvas row 0 = north (37.5°N = data row 31); data row 0 = south (6.5°N).
 * Returns a new Float32Array of size CANVAS_H × CANVAS_W.
 */
export function bilinearUpsample(
  data: Float32Array | number[],
  srcRows = INDIA_GRID.latCount,
  srcCols = INDIA_GRID.lonCount,
  dstH = CANVAS_H,
  dstW = CANVAS_W
): Float32Array {
  const out = new Float32Array(dstH * dstW);
  const rowMax = srcRows - 1;
  const colMax = srcCols - 1;

  for (let py = 0; py < dstH; py++) {
    // flip Y: canvas top = north = high lat index
    const srcY = rowMax - (py / (dstH - 1)) * rowMax;
    const y0 = Math.min(rowMax - 1, Math.floor(srcY));
    const y1 = y0 + 1;
    const fy = srcY - y0;

    for (let px = 0; px < dstW; px++) {
      const srcX = (px / (dstW - 1)) * colMax;
      const x0 = Math.min(colMax - 1, Math.floor(srcX));
      const x1 = x0 + 1;
      const fx = srcX - x0;

      const v00 = data[y0 * srcCols + x0];
      const v10 = data[y0 * srcCols + x1];
      const v01 = data[y1 * srcCols + x0];
      const v11 = data[y1 * srcCols + x1];

      out[py * dstW + px] =
        v00 * (1 - fx) * (1 - fy) +
        v10 * fx * (1 - fy) +
        v01 * (1 - fx) * fy +
        v11 * fx * fy;
    }
  }
  return out;
}

// ─── Colormap ─────────────────────────────────────────────────────────────────

function lerpColor(
  stops: readonly ColorStop[],
  t: number
): [number, number, number, number] {
  if (stops.length === 0) return [0, 0, 0, 0];
  if (t <= stops[0].t) return [...stops[0].rgba] as [number, number, number, number];
  if (t >= stops[stops.length - 1].t) return [...stops[stops.length - 1].rgba] as [number, number, number, number];

  for (let i = 0; i < stops.length - 1; i++) {
    const s0 = stops[i];
    const s1 = stops[i + 1];
    if (t >= s0.t && t <= s1.t) {
      const f = (t - s0.t) / (s1.t - s0.t);
      return [
        Math.round(s0.rgba[0] + (s1.rgba[0] - s0.rgba[0]) * f),
        Math.round(s0.rgba[1] + (s1.rgba[1] - s0.rgba[1]) * f),
        Math.round(s0.rgba[2] + (s1.rgba[2] - s0.rgba[2]) * f),
        Math.round(s0.rgba[3] + (s1.rgba[3] - s0.rgba[3]) * f),
      ];
    }
  }
  return [0, 0, 0, 0];
}

// ─── Main Render API ──────────────────────────────────────────────────────────

const RIPPLE_BAND_PX = 36;

export interface GridColorEngine {
  // MapLibre's canvas source accepts an HTMLCanvasElement only. OffscreenCanvas
  // fails that check and aborts the rest of the layer setup.
  canvas: HTMLCanvasElement;
  /** `hideWhenMissing` drops the whole field until an India mask exists. */
  setClip(alpha: Uint8Array | null, hideWhenMissing: boolean): void;
  setDeltaSource(channel: WeatherChannelId): void;
  updateWeatherGrid(
    data32x36: Float32Array | number[][] | null,
    channel: WeatherChannelId,
    opacity: number,
    range?: ValueRange,
  ): number;
  snapshot(): ImageData;
  paint(image: ImageData): void;
  /** `t` is 0..1 and already eased. t = 1 writes `after` unchanged. */
  paintRipple(before: ImageData, after: ImageData, t: number): void;
}

function flattenIfNested(data: Float32Array | number[][]): Float32Array {
  if (data instanceof Float32Array) return data;
  const flat = new Float32Array(INDIA_GRID.latCount * INDIA_GRID.lonCount);
  let k = 0;
  for (const row of data) {
    for (const v of row) {
      flat[k++] = v;
    }
  }
  return flat;
}

function alphaToCanvas(alpha: Uint8Array): HTMLCanvasElement {
  const mask = document.createElement('canvas');
  mask.width = CANVAS_W;
  mask.height = CANVAS_H;
  const maskCtx = mask.getContext('2d');
  if (!maskCtx) return mask;
  const image = maskCtx.createImageData(CANVAS_W, CANVAS_H);
  const buf = image.data;
  for (let i = 0; i < alpha.length; i++) {
    const off = i * 4;
    buf[off] = 255;
    buf[off + 1] = 255;
    buf[off + 2] = 255;
    buf[off + 3] = alpha[i];
  }
  maskCtx.putImageData(image, 0, 0);
  return mask;
}

export function createGridColorEngine(): GridColorEngine {
  // MapLibre samples `display`. A canvas that was only drawImage'd is invisible
  // to the first texSubImage2D, so the context stays CPU-backed and we read one
  // pixel back before handing it to WebGL.
  const canvas = document.createElement('canvas');
  canvas.width = CANVAS_W;
  canvas.height = CANVAS_H;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) {
    throw new Error('2D canvas is unavailable');
  }
  const ctx: CanvasRenderingContext2D = context;

  const display = document.createElement('canvas');
  display.width = CANVAS_W;
  display.height = CANVAS_H;
  const displayContext = display.getContext('2d', { willReadFrequently: true });
  if (!displayContext) {
    throw new Error('2D canvas is unavailable');
  }
  const displayCtx: CanvasRenderingContext2D = displayContext;

  // One pixel per ERA5 cell. The browser bilinear-scales this to 360×320.
  const cell = document.createElement('canvas');
  cell.width = INDIA_GRID.lonCount;
  cell.height = INDIA_GRID.latCount;
  const cellContext = cell.getContext('2d', { willReadFrequently: true });
  if (!cellContext) {
    throw new Error('2D canvas is unavailable');
  }
  const cellCtx: CanvasRenderingContext2D = cellContext;
  const cellImage = cellCtx.createImageData(INDIA_GRID.lonCount, INDIA_GRID.latCount);

  function flush(): void {
    displayCtx.getImageData(0, 0, 1, 1);
  }

  function publish(): void {
    displayCtx.clearRect(0, 0, CANVAS_W, CANVAS_H);
    displayCtx.drawImage(canvas, 0, 0);
    flush();
  }

  const scratch = ctx.createImageData(CANVAS_W, CANVAS_H);
  let clipAlpha: Uint8Array | null = null;
  let clipCanvas: HTMLCanvasElement | null = null;
  let hideUnclipped = true;
  let deltaSource: WeatherChannelId = 't2m';
  let lutStops: readonly ColorStop[] | null = null;
  let lutMin = 0;
  let lutMax = 1;
  let lutAlpha = 1;
  let lut = new Uint8ClampedArray(256 * 4);
  const centerX = (CANVAS_W - 1) / 2;
  const centerY = (CANVAS_H - 1) / 2;
  const maxRadius = Math.hypot(centerX, centerY);

  function clearField(): void {
    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
    displayCtx.clearRect(0, 0, CANVAS_W, CANVAS_H);
    flush();
  }

  function colorLut(stops: readonly ColorStop[], opacity: number): Uint8ClampedArray {
    if (lutStops === stops && lutAlpha === opacity) return lut;
    lutStops = stops;
    lutAlpha = opacity;
    const next = new Uint8ClampedArray(256 * 4);
    for (let i = 0; i < 256; i++) {
      const [r, g, b, a] = lerpColor(stops, i / 255);
      const off = i * 4;
      next[off] = r;
      next[off + 1] = g;
      next[off + 2] = b;
      next[off + 3] = Math.round(a * opacity);
    }
    lut = next;
    return next;
  }

  function updateWeatherGrid(
    data32x36: Float32Array | number[][] | null,
    channel: WeatherChannelId,
    opacity: number,
    range?: ValueRange,
  ): number {
    const t0 = performance.now();

    if (channel === 'terrain' || !data32x36) {
      clearField();
      return performance.now() - t0;
    }

    const meta = CHANNEL_METADATA.find((m) => m.id === channel);
    const stops = channel === 'delta_shock' ? deltaStops(deltaSource) : meta?.stops;
    if (!meta || !stops || stops.length === 0) {
      clearField();
      return performance.now() - t0;
    }
    if (hideUnclipped && !clipAlpha) {
      clearField();
      return performance.now() - t0;
    }

    const flat = flattenIfNested(data32x36);
    const valueMin = range?.min ?? meta.min;
    const valueMax = range?.max ?? meta.max;
    const span = valueMax - valueMin || 1;
    const globalAlpha = Math.max(0, Math.min(1, opacity));
    if (lutMin !== valueMin || lutMax !== valueMax) {
      lutStops = null;
      lutMin = valueMin;
      lutMax = valueMax;
    }
    const colors = colorLut(stops, globalAlpha);
    const { latCount, lonCount } = INDIA_GRID;
    const buf = cellImage.data;
    const scale = 255 / span;

    for (let row = 0; row < latCount; row++) {
      const srcRow = (latCount - 1 - row) * lonCount;
      const dstRow = row * lonCount;
      for (let col = 0; col < lonCount; col++) {
        const tNorm = (flat[srcRow + col] - valueMin) * scale;
        const bucket = tNorm <= 0 ? 0 : tNorm >= 255 ? 255 : (tNorm + 0.5) | 0;
        const src = bucket * 4;
        const dst = (dstRow + col) * 4;
        buf[dst] = colors[src];
        buf[dst + 1] = colors[src + 1];
        buf[dst + 2] = colors[src + 2];
        buf[dst + 3] = colors[src + 3];
      }
    }

    cellCtx.putImageData(cellImage, 0, 0);
    displayCtx.clearRect(0, 0, CANVAS_W, CANVAS_H);
    displayCtx.imageSmoothingEnabled = true;
    displayCtx.imageSmoothingQuality = 'high';
    displayCtx.drawImage(cell, 0, 0, CANVAS_W, CANVAS_H);
    if (clipCanvas) {
      displayCtx.globalCompositeOperation = 'destination-in';
      displayCtx.drawImage(clipCanvas, 0, 0);
      displayCtx.globalCompositeOperation = 'source-over';
    }
    flush();
    return performance.now() - t0;
  }

  function snapshot(): ImageData {
    return ctx.getImageData(0, 0, CANVAS_W, CANVAS_H);
  }

  function paint(image: ImageData): void {
    ctx.putImageData(image, 0, 0);
    publish();
  }

  function paintRipple(before: ImageData, after: ImageData, t: number): void {
    if (t >= 1) {
      ctx.putImageData(after, 0, 0);
      publish();
      return;
    }
    const radius = Math.max(0, Math.min(1, t)) * (maxRadius + RIPPLE_BAND_PX);
    const srcA = before.data;
    const srcB = after.data;
    const dst = scratch.data;
    for (let y = 0; y < CANVAS_H; y++) {
      const dy = y - centerY;
      for (let x = 0; x < CANVAS_W; x++) {
        const dist = Math.hypot(x - centerX, dy);
        let mix = 0;
        if (dist < radius - RIPPLE_BAND_PX) mix = 1;
        else if (dist < radius) mix = (radius - dist) / RIPPLE_BAND_PX;
        const i = (y * CANVAS_W + x) * 4;
        dst[i] = srcA[i] + (srcB[i] - srcA[i]) * mix;
        dst[i + 1] = srcA[i + 1] + (srcB[i + 1] - srcA[i + 1]) * mix;
        dst[i + 2] = srcA[i + 2] + (srcB[i + 2] - srcA[i + 2]) * mix;
        dst[i + 3] = srcA[i + 3] + (srcB[i + 3] - srcA[i + 3]) * mix;
      }
    }
    ctx.putImageData(scratch, 0, 0);
    publish();
  }

  function setClip(alpha: Uint8Array | null, hideWhenMissing: boolean): void {
    hideUnclipped = hideWhenMissing;
    if (alpha === clipAlpha) return;
    clipAlpha = alpha;
    clipCanvas = alpha ? alphaToCanvas(alpha) : null;
  }

  function setDeltaSource(channel: WeatherChannelId): void {
    deltaSource = channel;
  }

  return { canvas: display, setClip, setDeltaSource, updateWeatherGrid, snapshot, paint, paintRipple };
}
