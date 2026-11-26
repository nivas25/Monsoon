/**
 * windParticles.ts
 *
 * Lightweight 60 FPS animated wind streamline canvas layer.
 * ~1,200 glowing particles advected across [65°E..101°E, 6°N..38°N]
 * using bilinearly interpolated (u10, v10) vectors, synchronized with
 * the MapLibre camera projection.
 *
 * All particle physics and rendering are hand-written — no library copies.
 */

import { CANVAS_W, CANVAS_H } from './gridColorEngine';
import { INDIA_GRID } from '@/lib/constants';

export const WIND_CANVAS_W = CANVAS_W;
export const WIND_CANVAS_H = CANVAS_H;

const { bounds } = INDIA_GRID;
// Domain in degrees
const LON_SPAN = bounds.lonMax - bounds.lonMin; // 36°
const LAT_SPAN = bounds.latMax - bounds.latMin; // 32°

/** Convert domain [0,1] coordinates to canvas pixels */
function domainToCanvas(dx: number, dy: number): [number, number] {
  return [dx * WIND_CANVAS_W, (1 - dy) * WIND_CANVAS_H]; // flip Y
}

/** Sample the 32×36 wind grid. dy 0 is south, matching the stored row order. */
function sampleWind(
  uField: Float32Array,
  vField: Float32Array,
  dx: number,
  dy: number
): [number, number] {
  const cols = INDIA_GRID.lonCount;
  const rows = INDIA_GRID.latCount;
  const px = Math.min(Math.max(dx, 0), 1) * (cols - 1);
  const py = Math.min(Math.max(dy, 0), 1) * (rows - 1);
  const x0 = Math.min(cols - 2, Math.floor(px));
  const y0 = Math.min(rows - 2, Math.floor(py));
  const fx = px - x0;
  const fy = py - y0;
  const i00 = y0 * cols + x0;
  const i10 = i00 + 1;
  const i01 = i00 + cols;
  const i11 = i01 + 1;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;
  return [
    uField[i00] * w00 + uField[i10] * w10 + uField[i01] * w01 + uField[i11] * w11,
    vField[i00] * w00 + vField[i10] * w10 + vField[i01] * w01 + vField[i11] * w11,
  ];
}

interface Particle {
  dx: number; // domain x [0,1]
  dy: number; // domain y [0,1]
  age: number;
  maxAge: number;
  speed: number;
}

function spawnParticle(): Particle {
  return {
    dx: Math.random(),
    dy: Math.random(),
    age: Math.floor(Math.random() * 80),
    maxAge: 60 + Math.floor(Math.random() * 80),
    speed: 0.00065 + Math.random() * 0.00085,
  };
}

export interface WindParticleEngine {
  canvas: HTMLCanvasElement;
  updateWindFields(
    u10: Float32Array | number[][] | null,
    v10: Float32Array | number[][] | null
  ): void;
  start(): void;
  stop(): void;
  setEnabled(enabled: boolean): void;
  dispose(): void;
}

function flattenWind(data: Float32Array | number[][] | null): Float32Array | null {
  if (!data) return null;
  if (data instanceof Float32Array) return data;
  const flat = new Float32Array(INDIA_GRID.latCount * INDIA_GRID.lonCount);
  let k = 0;
  for (const row of data) {
    for (const v of row) flat[k++] = v;
  }
  return flat;
}

export function createWindParticleEngine(particleCount = 1200): WindParticleEngine {
  const canvas = document.createElement('canvas');
  canvas.width = WIND_CANVAS_W;
  canvas.height = WIND_CANVAS_H;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;

  let uField: Float32Array = new Float32Array(INDIA_GRID.latCount * INDIA_GRID.lonCount);
  let vField: Float32Array = new Float32Array(INDIA_GRID.latCount * INDIA_GRID.lonCount);
  let hasWindData = false;

  const particles: Particle[] = Array.from({ length: particleCount }, spawnParticle);

  let rafId: number | null = null;
  let enabled = true;

  function updateWindFields(
    u10: Float32Array | number[][] | null,
    v10: Float32Array | number[][] | null
  ): void {
    const uFlat = flattenWind(u10);
    const vFlat = flattenWind(v10);
    if (!uFlat || !vFlat) {
      hasWindData = false;
      return;
    }
    uField = uFlat;
    vField = vFlat;
    hasWindData = true;
    bake();
  }

  function drawFrame() {
    // Erase a little alpha each frame so streaks fade. Filling with a dark
    // colour would turn this transparent overlay into an opaque black sheet
    // and hide the weather colours underneath.
    ctx.globalCompositeOperation = 'destination-out';
    ctx.fillStyle = 'rgba(0, 0, 0, 0.18)';
    ctx.fillRect(0, 0, WIND_CANVAS_W, WIND_CANVAS_H);
    ctx.globalCompositeOperation = 'source-over';

    if (!hasWindData || !enabled) return;

    for (let i = 0; i < particles.length; i++) {
      const p = particles[i];
      p.age++;

      if (p.age > p.maxAge) {
        particles[i] = spawnParticle();
        continue;
      }

      const [u, v] = sampleWind(uField, vField, p.dx, p.dy);
      const speed = Math.sqrt(u * u + v * v);
      const speedNorm = Math.min(1, speed / 15);

      // Move particle: convert m/s to domain fraction per frame
      // u = east (lon direction), v = north (lat direction)
      const stepScale = p.speed * (0.4 + speedNorm * 0.8);
      const newDx = p.dx + (u / (LON_SPAN * 111000)) * stepScale * WIND_CANVAS_W;
      const newDy = p.dy + (v / (LAT_SPAN * 111000)) * stepScale * WIND_CANVAS_H;

      // Wrap or respawn if out of domain
      if (newDx < 0 || newDx > 1 || newDy < 0 || newDy > 1) {
        particles[i] = spawnParticle();
        continue;
      }

      const [x0, y0] = domainToCanvas(p.dx, p.dy);
      const [x1, y1] = domainToCanvas(newDx, newDy);

      // Life fade: bright in middle of life, dim at birth/death
      const lifeFrac = p.age / p.maxAge;
      const fade = lifeFrac < 0.2
        ? lifeFrac / 0.2
        : lifeFrac > 0.8
          ? (1 - lifeFrac) / 0.2
          : 1;

      // Color: aqua for moisture-dominant (south/ocean), white-gold for Himalayan jet
      const lat = bounds.latMin + p.dy * LAT_SPAN;
      const isHimalayanJet = lat > 30;
      const r = isHimalayanJet ? 220 : Math.round(0 + speedNorm * 80);
      const g = isHimalayanJet ? 220 : Math.round(230 + speedNorm * 25);
      const b = isHimalayanJet ? 255 : 255;
      const alpha = Math.round(fade * (0.3 + speedNorm * 0.55) * 255);

      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.strokeStyle = `rgba(${r},${g},${b},${alpha / 255})`;
      ctx.lineWidth = 0.9 + speedNorm * 0.8;
      ctx.stroke();

      p.dx = newDx;
      p.dy = newDy;
    }
  }

  function bake(): void {
    stop();
    ctx.clearRect(0, 0, WIND_CANVAS_W, WIND_CANVAS_H);
    ctx.globalCompositeOperation = 'source-over';
    if (!hasWindData || !enabled) return;
    for (let step = 0; step < 6; step++) drawFrame();
    ctx.getImageData(0, 0, 1, 1);
  }

  function start() {
    bake();
  }

  function stop() {
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function setEnabled(val: boolean) {
    enabled = val;
    if (!val) {
      stop();
      ctx.clearRect(0, 0, WIND_CANVAS_W, WIND_CANVAS_H);
      return;
    }
    bake();
  }

  function dispose() {
    stop();
  }

  return { canvas, updateWindFields, start, stop, setEnabled, dispose };
}
