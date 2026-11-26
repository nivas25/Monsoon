/**
 * Forecast wiring, sub-day smoothstep blending, custom radial shock builder,
 * and channel-specific diverging shockwave colormaps.
 */

import { INDIA_GRID } from '@/lib/constants';
import type { ColorStop, CustomShockParams, ShockPresetId, WeatherChannelId } from '@/types/climate';

export type ScalarChannel = 'tp' | 't2m' | 'tcwv' | 'msl' | 'wind';

export function isScalarChannel(id: WeatherChannelId): id is ScalarChannel {
  return id === 'tp' || id === 't2m' || id === 'tcwv' || id === 'msl' || id === 'wind';
}

export const FORECAST_STEPS = 10;
export const FORECAST_DOY = 186;

export const SHOCK_BOX = {
  warm_bay_of_bengal: { lat0: 8, lat1: 20, lon0: 82, lon1: 94 },
  weak_arabian_wind: { lat0: 8, lat1: 20, lon0: 65, lon1: 75 },
  central_heat_moisture: { lat0: 18, lat1: 26, lon0: 76, lon1: 86 },
} as const;

/** Minimum floor for dynamic Δ Anomaly scaling so noise stays muted. */
export const DELTA_FLOOR: Record<ScalarChannel, number> = {
  t2m: 0.4,
  tp: 1.5,
  tcwv: 1.5,
  msl: 0.8,
  wind: 0.4,
};

/**
 * Computes a dynamic symmetric [-scaleMax, +scaleMax] range across the 10-day
 * rollout using the 99th-percentile absolute delta (with channel floor).
 */
export function computeDynamicDeltaRange(
  baseDays: DisplayGrids[],
  shockDays: DisplayGrids[],
  channel: ScalarChannel,
): { min: number; max: number } {
  const nDays = Math.min(baseDays.length, shockDays.length);
  const absVals: number[] = [];

  for (let d = 0; d < nDays; d++) {
    const b = scalarGrid(baseDays[d], channel);
    const s = scalarGrid(shockDays[d], channel);
    for (let i = 0; i < b.length; i++) {
      absVals.push(Math.abs(s[i] - b[i]));
    }
  }

  if (absVals.length === 0) return DELTA_RANGE[channel];
  absVals.sort((a, b) => a - b);
  const p99 = absVals[Math.min(absVals.length - 1, Math.floor(absVals.length * 0.99))];
  const scaleMax = Math.max(DELTA_FLOOR[channel], p99 * 0.85);
  return { min: -scaleMax, max: scaleMax };
}

/** Difference colour stretch, in the same units the map displays. */
export const DELTA_RANGE: Record<ScalarChannel, { min: number; max: number }> = {
  t2m: { min: -3.5, max: 3.5 },
  tp: { min: -15, max: 15 },
  tcwv: { min: -10, max: 10 },
  msl: { min: -6, max: 6 },
  wind: { min: -6, max: 6 },
};

export function doySincos(doy: number): [number, number] {
  const theta = (2 * Math.PI * doy) / 365;
  return [Math.sin(theta), Math.cos(theta)];
}

export function emptyTensor(): number[][][] {
  const { latCount, lonCount } = INDIA_GRID;
  return Array.from({ length: 6 }, () =>
    Array.from({ length: latCount }, () => Array(lonCount).fill(0)),
  );
}

function inBox(lat: number, lon: number, box: { lat0: number; lat1: number; lon0: number; lon1: number }): boolean {
  return lat >= box.lat0 && lat <= box.lat1 && lon >= box.lon0 && lon <= box.lon1;
}

export function buildPerturbationTensor(
  preset: ShockPresetId,
  lastState: number[][][],
  intensity = 1,
): number[][][] | null {
  if (preset === 'none' || intensity === 0) return null;
  const tensor = emptyTensor();
  if (preset === 'null_shock') return tensor;

  const { latCount, lonCount, latMin, lonMin } = INDIA_GRID;
  const scale = intensity;
  for (let i = 0; i < latCount; i++) {
    const lat = latMin + i;
    for (let j = 0; j < lonCount; j++) {
      const lon = lonMin + j;
      if (preset === 'warm_bay_of_bengal' && inBox(lat, lon, SHOCK_BOX.warm_bay_of_bengal)) {
        tensor[0][i][j] = 3 * scale;
        tensor[5][i][j] = 0.15 * scale * Math.max(lastState[5][i][j], 0);
      } else if (preset === 'weak_arabian_wind' && inBox(lat, lon, SHOCK_BOX.weak_arabian_wind)) {
        tensor[2][i][j] = -0.4 * scale * lastState[2][i][j];
        tensor[3][i][j] = -0.4 * scale * lastState[3][i][j];
      } else if (preset === 'central_heat_moisture' && inBox(lat, lon, SHOCK_BOX.central_heat_moisture)) {
        tensor[0][i][j] = 4 * scale;
        tensor[5][i][j] = -0.1 * scale * Math.max(lastState[5][i][j], 0);
      }
    }
  }
  return tensor;
}

/**
 * Builds a [6, 32, 36] physical perturbation tensor around a clicked (lat, lon)
 * using a smooth radial cosine taper over radiusDeg.
 */
export function buildCustomPerturbationTensor(
  params: CustomShockParams,
  lastState: number[][][],
): number[][][] {
  const tensor = emptyTensor();
  const { latCount, lonCount, latMin, lonMin } = INDIA_GRID;
  const r = Math.max(1, params.radiusDeg);

  for (let i = 0; i < latCount; i++) {
    const lat = latMin + i;
    for (let j = 0; j < lonCount; j++) {
      const lon = lonMin + j;
      const dist = Math.hypot(lat - params.lat, lon - params.lon);
      if (dist > r) continue;
      const w = 0.5 * (1 + Math.cos((Math.PI * dist) / r));

      tensor[0][i][j] = params.dTempC * w;
      tensor[2][i][j] = (params.dWindPct / 100) * lastState[2][i][j] * w;
      tensor[3][i][j] = (params.dWindPct / 100) * lastState[3][i][j] * w;
      tensor[4][i][j] = params.dPressHpa * 100 * w;
      tensor[5][i][j] = (params.dMoistPct / 100) * Math.max(lastState[5][i][j], 0) * w;
    }
  }
  return tensor;
}

export interface DisplayGrids {
  tp: Float32Array;
  t2mC: Float32Array;
  tcwv: Float32Array;
  mslHpa: Float32Array;
  u10: Float32Array;
  v10: Float32Array;
  wind: Float32Array;
}

function zeros(): Float32Array {
  return new Float32Array(INDIA_GRID.latCount * INDIA_GRID.lonCount);
}

/** Row 0 stays south. Temperature leaves Kelvin. Pressure leaves Pascals. */
export function displayGrids(rollout: number[][][][], dayIndex: number): DisplayGrids {
  const step = rollout[dayIndex];
  const tp = zeros();
  const t2mC = zeros();
  const tcwv = zeros();
  const mslHpa = zeros();
  const u10 = zeros();
  const v10 = zeros();
  const wind = zeros();
  if (!step) return { tp, t2mC, tcwv, mslHpa, u10, v10, wind };

  const { latCount, lonCount } = INDIA_GRID;
  for (let i = 0; i < latCount; i++) {
    for (let j = 0; j < lonCount; j++) {
      const k = i * lonCount + j;
      t2mC[k] = step[0][i][j] - 273.15;
      tp[k] = step[1][i][j];
      u10[k] = step[2][i][j];
      v10[k] = step[3][i][j];
      wind[k] = Math.hypot(step[2][i][j], step[3][i][j]);
      mslHpa[k] = step[4][i][j] / 100;
      tcwv[k] = step[5][i][j];
    }
  }
  return { tp, t2mC, tcwv, mslHpa, u10, v10, wind };
}

export function scalarGrid(grids: DisplayGrids, channel: ScalarChannel): Float32Array {
  if (channel === 'tp') return grids.tp;
  if (channel === 't2m') return grids.t2mC;
  if (channel === 'tcwv') return grids.tcwv;
  if (channel === 'wind') return grids.wind;
  return grids.mslHpa;
}

export function subtractGrids(shocked: Float32Array, baseline: Float32Array, out?: Float32Array): Float32Array {
  const target = out ?? new Float32Array(shocked.length);
  for (let i = 0; i < shocked.length; i++) target[i] = shocked[i] - baseline[i];
  return target;
}

export function smoothstep(x: number): number {
  const c = Math.max(0, Math.min(1, x));
  return c * c * (3 - 2 * c);
}

/**
 * Blends two 32×36 grids using smoothstep(frac) in < 0.2 ms.
 */
export function blendGrids(
  a: Float32Array,
  b: Float32Array,
  alpha: number,
  out?: Float32Array,
): Float32Array {
  const target = out ?? new Float32Array(a.length);
  const w0 = 1 - alpha;
  for (let i = 0; i < a.length; i++) {
    target[i] = w0 * a[i] + alpha * b[i];
  }
  return target;
}

export function gridMean(values: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return values.length ? sum / values.length : 0;
}

/**
 * Channel-specific diverging shockwave palettes with alpha = 0 around Δ ≈ 0
 * so the underlying 3D satellite terrain shines through untouched outside the wave.
 */
export function deltaStops(channel: WeatherChannelId): readonly ColorStop[] {
  if (channel === 't2m') {
    // -3.5°C to +3.5°C; |Δ| < 0.12°C (t in [0.483, 0.517]) => alpha = 0
    return [
      { t: 0.0, rgba: [30, 64, 175, 230] },     // Deep Cobalt (-3.5)
      { t: 0.25, rgba: [34, 211, 238, 195] },   // Electric Cyan (-1.75)
      { t: 0.43, rgba: [186, 230, 253, 110] },  // Soft Ice Blue (-0.5)
      { t: 0.483, rgba: [0, 0, 0, 0] },
      { t: 0.517, rgba: [0, 0, 0, 0] },
      { t: 0.56, rgba: [250, 204, 21, 130] },   // Translucent Gold (+0.4)
      { t: 0.72, rgba: [249, 115, 22, 195] },   // Fiery Orange (+1.5)
      { t: 0.88, rgba: [220, 38, 38, 225] },    // Glowing Crimson (+2.6)
      { t: 1.0, rgba: [254, 240, 138, 245] },   // White-Hot Core (+3.5)
    ];
  }

  if (channel === 'tp') {
    // -15 to +15 mm/day; |Δ| < 0.35 (t in [0.488, 0.512]) => alpha = 0
    return [
      { t: 0.0, rgba: [185, 28, 28, 230] },     // Deep Crimson (-15)
      { t: 0.25, rgba: [234, 88, 12, 185] },    // Dry Terracotta (-7.5)
      { t: 0.44, rgba: [245, 158, 11, 110] },   // Warm Amber (-1.8)
      { t: 0.488, rgba: [0, 0, 0, 0] },
      { t: 0.512, rgba: [0, 0, 0, 0] },
      { t: 0.55, rgba: [45, 212, 191, 130] },   // Neon Mint/Aqua (+1.5)
      { t: 0.68, rgba: [0, 240, 255, 195] },    // Electric Cyan (+5.4)
      { t: 0.85, rgba: [37, 99, 235, 220] },    // Deep Azure (+10.5)
      { t: 1.0, rgba: [217, 70, 239, 245] },    // Neon Magenta Core (+15)
    ];
  }

  if (channel === 'tcwv') {
    // -10 to +10 kg/m²; |Δ| < 0.30 (t in [0.485, 0.515]) => alpha = 0
    return [
      { t: 0.0, rgba: [180, 83, 9, 230] },      // Rust Red (-10)
      { t: 0.25, rgba: [234, 88, 12, 185] },    // Burnt Orange (-5)
      { t: 0.44, rgba: [217, 119, 6, 110] },    // Golden Ochre (-1.2)
      { t: 0.485, rgba: [0, 0, 0, 0] },
      { t: 0.515, rgba: [0, 0, 0, 0] },
      { t: 0.57, rgba: [94, 234, 212, 120] },   // Seafoam (+1.4)
      { t: 0.75, rgba: [20, 184, 166, 190] },   // Bright Turquoise (+5)
      { t: 1.0, rgba: [0, 240, 255, 235] },     // Deep Neon Cyan (+10)
    ];
  }

  if (channel === 'msl') {
    // -6 to +6 hPa; |Δ| < 0.20 (t in [0.483, 0.517]) => alpha = 0
    return [
      { t: 0.0, rgba: [217, 70, 239, 235] },    // Deep Magenta (-6 hPa)
      { t: 0.25, rgba: [147, 51, 234, 190] },   // Electric Purple (-3)
      { t: 0.44, rgba: [192, 132, 252, 110] },  // Neon Lavender (-0.7)
      { t: 0.483, rgba: [0, 0, 0, 0] },
      { t: 0.517, rgba: [0, 0, 0, 0] },
      { t: 0.57, rgba: [253, 230, 138, 115] },  // Soft Champagne (+0.8)
      { t: 0.78, rgba: [245, 158, 11, 185] },   // Bright Amber (+3.4)
      { t: 1.0, rgba: [234, 179, 8, 230] },     // Gold (+6 hPa)
    ];
  }

  // wind: -6 to +6 m/s; |Δ| < 0.30 (t in [0.475, 0.525]) => alpha = 0
  return [
    { t: 0.0, rgba: [220, 38, 38, 230] },       // Crimson collapse (-6)
    { t: 0.28, rgba: [249, 115, 22, 180] },     // Orange (-2.6)
    { t: 0.44, rgba: [251, 191, 36, 100] },     // Amber (-0.7)
    { t: 0.475, rgba: [0, 0, 0, 0] },
    { t: 0.525, rgba: [0, 0, 0, 0] },
    { t: 0.58, rgba: [52, 211, 153, 125] },     // Neon Emerald (+1.0)
    { t: 0.78, rgba: [0, 240, 255, 195] },      // Cyan (+3.4)
    { t: 1.0, rgba: [139, 92, 246, 235] },      // Violet (+6)
  ];
}

export function deltaLegendColors(channel: WeatherChannelId): readonly string[] {
  if (channel === 't2m') return ['#1e40af', '#22d3ee', '#0b1220', '#facc15', '#dc2626'];
  if (channel === 'tp') return ['#b91c1c', '#f59e0b', '#0b1220', '#00f0ff', '#d946ef'];
  if (channel === 'tcwv') return ['#b45309', '#d97706', '#0b1220', '#5eead4', '#00f0ff'];
  if (channel === 'msl') return ['#d946ef', '#9333ea', '#0b1220', '#fde68a', '#eab308'];
  return ['#dc2626', '#f97316', '#0b1220', '#34d399', '#8b5cf6'];
}

/** Temperature plus a moisture lift from column water vapour. Not a screened heat index. */
export function feelsLikeC(tempC: number, tcwv: number): number {
  const moisture = Math.min(1, Math.max(0, (tcwv - 18) / 47));
  return tempC + Math.max(0, tempC - 27) * 0.65 * moisture;
}

export function gridPeak(values: Float32Array): number {
  let peak = 0;
  for (let i = 0; i < values.length; i++) {
    const a = Math.abs(values[i]);
    if (a > Math.abs(peak)) peak = values[i];
  }
  return peak;
}
