/**
 * shockOverlay.ts
 *
 * Crisp tactical vector overlay for Shock Epicenter brackets, custom reticle,
 * and a single clean expanding wavefront ring synchronized with dayFloat.
 * Strict single-overlay rule: either a preset box OR a custom reticle, never both.
 */

import { INDIA_GRID } from '@/lib/constants';
import type { ShockOverlayState } from '@/types/climate';

export const OVERLAY_W = 720;
export const OVERLAY_H = 640;

const { lonMin, lonMax, latMin, latMax } = INDIA_GRID.bounds;
const LON_SPAN = lonMax - lonMin; // 36°
const LAT_SPAN = latMax - latMin; // 32°

function toPx(lon: number, lat: number): [number, number] {
  return [
    ((lon - lonMin) / LON_SPAN) * OVERLAY_W,
    ((latMax - lat) / LAT_SPAN) * OVERLAY_H,
  ];
}

export interface ShockOverlayEngine {
  canvas: HTMLCanvasElement;
  render(state: ShockOverlayState | null, nowMs?: number): void;
  clear(): void;
}

export function createShockOverlayEngine(): ShockOverlayEngine {
  const canvas = document.createElement('canvas');
  canvas.width = OVERLAY_W;
  canvas.height = OVERLAY_H;
  const context = canvas.getContext('2d', { willReadFrequently: true });
  if (!context) throw new Error('2D canvas unavailable for shock overlay');
  const ctx: CanvasRenderingContext2D = context;

  function flush(): void {
    ctx.getImageData(0, 0, 1, 1);
  }

  function clear(): void {
    ctx.clearRect(0, 0, OVERLAY_W, OVERLAY_H);
    flush();
  }

  function drawCornerBrackets(
    x: number,
    y: number,
    w: number,
    h: number,
    len: number,
    color: string,
  ): void {
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y + len); ctx.lineTo(x, y); ctx.lineTo(x + len, y);
    ctx.moveTo(x + w - len, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + len);
    ctx.moveTo(x + w, y + h - len); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - len, y + h);
    ctx.moveTo(x + len, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - len);
    ctx.stroke();
  }

  function render(state: ShockOverlayState | null, nowMs = performance.now()): void {
    ctx.clearRect(0, 0, OVERLAY_W, OVERLAY_H);
    if (!state || !state.active) {
      flush();
      return;
    }

    let cx = OVERLAY_W / 2;
    let cy = OVERLAY_H / 2;
    let baseRadius = 60;
    let labelTopY = cy - 70;

    // 1. Strict Single-Overlay Source Boundary (Box OR Custom Reticle)
    if (state.kind !== 'custom' && state.box) {
      const [x0, y0] = toPx(state.box.lon0, state.box.lat1);
      const [x1, y1] = toPx(state.box.lon1, state.box.lat0);
      const w = x1 - x0;
      const h = y1 - y0;
      cx = x0 + w / 2;
      cy = y0 + h / 2;
      baseRadius = Math.max(w, h) * 0.5;
      labelTopY = y0 - 10;

      ctx.save();
      ctx.fillStyle = 'rgba(0, 240, 255, 0.06)';
      ctx.strokeStyle = 'rgba(0, 240, 255, 0.75)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.roundRect(x0, y0, w, h, 6);
      ctx.fill();
      ctx.stroke();
      ctx.setLineDash([]);
      drawCornerBrackets(x0 - 2, y0 - 2, w + 4, h + 4, 12, 'rgba(0, 240, 255, 0.95)');
      ctx.restore();
    } else if (state.kind === 'custom' && state.center) {
      const [px, py] = toPx(state.center.lon, state.center.lat);
      const rPx = (state.center.radiusDeg / LON_SPAN) * OVERLAY_W;
      cx = px;
      cy = py;
      baseRadius = rPx;
      labelTopY = py - rPx - 12;

      ctx.save();
      // Faint radial fill inside radius
      const grad = ctx.createRadialGradient(cx, cy, 2, cx, cy, rPx);
      grad.addColorStop(0, 'rgba(56, 189, 248, 0.14)');
      grad.addColorStop(1, 'rgba(56, 189, 248, 0.02)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, rPx, 0, Math.PI * 2);
      ctx.fill();

      // Single clean 1.2px dashed outer boundary circle at exact Radius°
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)';
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.setLineDash([]);

      // Crisp 5px center target ring + thin crosshair (no blurry blob)
      ctx.strokeStyle = 'rgba(224, 242, 254, 0.95)';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.stroke();

      ctx.strokeStyle = 'rgba(56, 189, 248, 0.85)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(cx - 11, cy); ctx.lineTo(cx - 6, cy);
      ctx.moveTo(cx + 6, cy); ctx.lineTo(cx + 11, cy);
      ctx.moveTo(cx, cy - 11); ctx.lineTo(cx, cy - 6);
      ctx.moveTo(cx, cy + 6); ctx.lineTo(cx, cy + 11);
      ctx.stroke();
      ctx.restore();
    }

    // 2. Single clean subtle expanding wavefront ring synchronized with dayFloat
    const progress = Math.max(0, (state.dayFloat - 1) / 9);
    const phase = state.simulating
      ? (nowMs / 1000) % 1
      : (progress * 1.8) % 1;
    const ringRadius = baseRadius * (0.55 + phase * 1.9);
    const ringAlpha = (1 - phase) * (state.simulating ? 0.55 : 0.35);

    ctx.save();
    ctx.strokeStyle = `rgba(56, 189, 248, ${ringAlpha.toFixed(3)})`;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, ringRadius, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // 3. Sleek Glassmorphic Micro-Badge at top edge
    const badgeText = state.simulating
      ? 'SIMULATING MULTIVERSE WAVE...'
      : `${state.label} · ${state.summary}`;
    ctx.save();
    ctx.font = '600 11px "Rethink Sans", system-ui, sans-serif';
    const textW = ctx.measureText(badgeText).width;
    const padX = 9;
    const boxW = textW + padX * 2;
    const boxH = 20;
    const bx = Math.max(8, Math.min(OVERLAY_W - boxW - 8, cx - boxW / 2));
    const by = Math.max(8, labelTopY - boxH);

    ctx.fillStyle = 'rgba(2, 6, 23, 0.85)';
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, by, boxW, boxH, 6);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#e0f2fe';
    ctx.textBaseline = 'middle';
    ctx.fillText(badgeText, bx + padX, by + boxH / 2 + 0.5);
    ctx.restore();

    flush();
  }

  return { canvas, render, clear };
}
