/**
 * gridCascadePhysics.ts
 *
 * Coupled physical-economic "Monsoon Scissors" engine computed 100% live
 * from the [10, 6, 32, 36] model rollout + static orography_m.
 */

import { INDIA_GRID } from '@/lib/constants';
import { INDIA_OROGRAPHY_M } from '@/engine/indiaOrography';
import type { CascadeDayMetrics } from '@/types/climate';

export interface CellCascadeSample {
  sHydro: number;
  sWind: number;
  supply: number;
  dAgri: number;
  dCooling: number;
  demand: number;
  netBalance: number;
  waterVolumeBL: number;
  economicImpactCr: number;
  rho: number;
  tFeelsC: number;
  waterDeficitMm: number;
  elevM: number;
}

export function computeCellCascade(
  t2mK: number,
  tpRaw: number,
  u10: number,
  v10: number,
  mslPa: number,
  tcwvRaw: number,
  latIdx: number,
  elevM: number,
): CellCascadeSample {
  const tp = Math.max(0, tpRaw);
  const tcwv = Math.max(0, tcwvRaw);
  const T_c = t2mK - 273.15;
  const W10 = Math.hypot(u10, v10);

  // A1. Mountain Hydroelectric Gravity Potential (E = m*g*h)
  const cosLat = Math.cos(((6.5 + latIdx) * Math.PI) / 180);
  const effectiveHeadM = Math.max(60, Math.min(3200, elevM));
  const sHydro = 0.00052 * tp * cosLat * effectiveHeadM;

  // A2. Air-Density-Corrected Cubic Wind Power (P = 0.5 * rho * A * W^3)
  const rho = mslPa / (287.05 * Math.max(235, t2mK));
  const W80 = 1.35 * W10;
  const cfWind =
    W80 > 25.0 || W80 < 3.5
      ? 0.0
      : Math.min(1.0, Math.max(0.0, (Math.pow(W80, 3) - 42.875) / (1728.0 - 42.875)));
  const sWind = 13.5 * (rho / 1.18) * cfWind;

  // Inhabited/cultivated land damping factor
  const habFactor = Math.exp(-Math.max(0, elevM - 1600) / 1100);

  // B3. Agricultural Borewell Irrigation Pump Load (ET0 - tp)
  const et0 = Math.max(
    0,
    0.20 * (T_c - 14.0) * (1 + 0.14 * W10) * (1 - 0.65 * Math.min(1.0, tcwv / 65.0)),
  );
  const waterDeficitMm = Math.max(0, et0 - 0.85 * tp);
  const dAgri = 1.20 * waterDeficitMm * habFactor;

  // B4. Urban Wet-Bulb AC & Dehumidification Load
  const eHpa = 0.48 * tcwv;
  const tFeelsC = T_c + 0.33 * eHpa - 0.70 * W10 - 4.0;
  const dCooling = 0.70 * Math.pow(Math.max(0, tFeelsC - 26.5), 1.35) * habFactor;

  // C. Net Sovereign Cascade Balance & Water-Economic Equivalents
  const supply = sHydro + sWind;
  const demand = dAgri + dCooling;
  const netBalance = supply - demand;
  const waterVolumeBL = tp * 11.5 * cosLat;
  const economicImpactCr = netBalance * 4.2;

  return {
    sHydro,
    sWind,
    supply,
    dAgri,
    dCooling,
    demand,
    netBalance,
    waterVolumeBL,
    economicImpactCr,
    rho,
    tFeelsC,
    waterDeficitMm,
    elevM,
  };
}

function pointInRing(lon: number, lat: number, ring: number[][]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    const intersect = yi > lat !== yj > lat && lon < ((xj - xi) * (lat - yi)) / (yj - yi) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function pointInPolygon(lon: number, lat: number, rings: number[][][]): boolean {
  if (rings.length === 0 || !pointInRing(lon, lat, rings[0])) return false;
  for (let h = 1; h < rings.length; h++) {
    if (pointInRing(lon, lat, rings[h])) return false;
  }
  return true;
}

function isInsideIndiaGeoJson(lon: number, lat: number, geojson: GeoJSON.FeatureCollection): boolean {
  const national = geojson.features.filter((f) => f?.properties?.kind === 'national');
  const features = national.length > 0 ? national : geojson.features;
  for (const feat of features) {
    const geom = feat.geometry;
    if (!geom) continue;
    if (geom.type === 'Polygon' && pointInPolygon(lon, lat, geom.coordinates)) return true;
    if (geom.type === 'MultiPolygon') {
      for (const poly of geom.coordinates) {
        if (pointInPolygon(lon, lat, poly)) return true;
      }
    }
  }
  return false;
}

export interface CascadeTowerCell {
  cellIndex: number;
  latIdx: number;
  lonIdx: number;
  lat: number;
  lon: number;
  elevM: number;
}

export interface CascadeTowerCollection {
  cells: CascadeTowerCell[];
  cellIndices: number[];
  geojson: GeoJSON.FeatureCollection<GeoJSON.Polygon>;
}

/**
 * Pre-builds the ~415 India land cell 0.68° × 0.68° prism footprints once.
 */
export function buildCascadeTowerFootprints(
  indiaGeoJson: GeoJSON.FeatureCollection,
): CascadeTowerCollection {
  const { latCount, lonCount, latMin, lonMin } = INDIA_GRID;
  const half = 0.34; // 0.68° × 0.68° prism
  const cells: CascadeTowerCell[] = [];
  const cellIndices: number[] = [];
  const features: GeoJSON.Feature<GeoJSON.Polygon>[] = [];

  for (let i = 0; i < latCount; i++) {
    const lat = latMin + i;
    for (let j = 0; j < lonCount; j++) {
      const lon = lonMin + j;
      if (!isInsideIndiaGeoJson(lon, lat, indiaGeoJson)) continue;

      const cellIndex = i * lonCount + j;
      const elevM = INDIA_OROGRAPHY_M[cellIndex] ?? 0;
      cells.push({ cellIndex, latIdx: i, lonIdx: j, lat, lon, elevM });
      cellIndices.push(cellIndex);

      features.push({
        type: 'Feature',
        properties: {
          cellIndex,
          latIdx: i,
          lonIdx: j,
          lat,
          lon,
          elevM,
          height: 4000,
          color: '#1E293B',
        },
        geometry: {
          type: 'Polygon',
          coordinates: [[
            [lon - half, lat - half],
            [lon + half, lat - half],
            [lon + half, lat + half],
            [lon - half, lat + half],
            [lon - half, lat - half],
          ]],
        },
      });
    }
  }

  return {
    cells,
    cellIndices,
    geojson: { type: 'FeatureCollection', features },
  };
}

function lerpHex(hexA: string, hexB: string, t: number): string {
  const c = Math.max(0, Math.min(1, t));
  const a = parseInt(hexA.slice(1), 16);
  const b = parseInt(hexB.slice(1), 16);
  const r = Math.round(((a >> 16) & 255) * (1 - c) + ((b >> 16) & 255) * c);
  const g = Math.round(((a >> 8) & 255) * (1 - c) + ((b >> 8) & 255) * c);
  const bl = Math.round((a & 255) * (1 - c) + (b & 255) * c);
  return `#${((1 << 24) + (r << 16) + (g << 8) + bl).toString(16).slice(1)}`;
}

function forecastTowerColor(val: number): string {
  if (val >= 0.5) {
    const t = Math.min(1, (val - 0.5) / 14);
    return t < 0.5 ? lerpHex('#10B981', '#06B6D4', t * 2) : lerpHex('#06B6D4', '#00F5D4', (t - 0.5) * 2);
  }
  if (val <= -0.5) {
    const t = Math.min(1, (-val - 0.5) / 14);
    return t < 0.5 ? lerpHex('#F59E0B', '#F97316', t * 2) : lerpHex('#F97316', '#E11D48', (t - 0.5) * 2);
  }
  return '#1E293B';
}

function deltaTowerColor(val: number, scaleMax: number): string {
  const t = Math.min(1, Math.abs(val) / Math.max(0.1, scaleMax));
  if (val >= 0) {
    return t < 0.5 ? lerpHex('#0284C7', '#06B6D4', t * 2) : lerpHex('#06B6D4', '#00F0FF', (t - 0.5) * 2);
  }
  return t < 0.5 ? lerpHex('#F59E0B', '#F97316', t * 2) : lerpHex('#F97316', '#E11D48', (t - 0.5) * 2);
}

function sampleRolloutChannel(
  rollA: number[][][],
  rollB: number[][][],
  alpha: number,
  ch: number,
  i: number,
  j: number,
): number {
  const a = rollA[ch][i][j];
  const b = rollB[ch][i][j];
  return (1 - alpha) * a + alpha * b;
}

/**
 * Computes the peak absolute Δ NetBalance across all 10 days & India land cells
 * so Δ Anomaly 3D towers scale dynamically.
 */
export function computeCascadeDeltaScaleMax(
  baseRollout: number[][][][],
  shockRollout: number[][][][],
  cells: CascadeTowerCell[],
): number {
  const nDays = Math.min(baseRollout.length, shockRollout.length);
  const absVals: number[] = [];

  for (let d = 0; d < nDays; d++) {
    const bStep = baseRollout[d];
    const sStep = shockRollout[d];
    for (const cell of cells) {
      const { latIdx: i, lonIdx: j, elevM } = cell;
      const bNet = computeCellCascade(
        bStep[0][i][j], bStep[1][i][j], bStep[2][i][j], bStep[3][i][j], bStep[4][i][j], bStep[5][i][j],
        i, elevM,
      ).netBalance;
      const sNet = computeCellCascade(
        sStep[0][i][j], sStep[1][i][j], sStep[2][i][j], sStep[3][i][j], sStep[4][i][j], sStep[5][i][j],
        i, elevM,
      ).netBalance;
      absVals.push(Math.abs(sNet - bNet));
    }
  }

  if (absVals.length === 0) return 1.2;
  absVals.sort((a, b) => a - b);
  const p99 = absVals[Math.min(absVals.length - 1, Math.floor(absVals.length * 0.99))];
  return Math.max(1.2, p99 * 0.85);
}

export interface CascadeTowerState {
  cellIndex: number;
  height: number;
  color: string;
}

/**
 * Computes lightweight { cellIndex, height, color } states for GPU feature-state
 * updates (zero GeoJSON re-tiling overhead).
 */
export function computeCascadeTowerStates(
  collection: CascadeTowerCollection,
  baseRollout: number[][][][],
  shockRollout: number[][][][] | null,
  idxA: number,
  idxB: number,
  alpha: number,
  diffMode: boolean,
  deltaScaleMax: number,
): CascadeTowerState[] {
  const bA = baseRollout[idxA];
  const bB = baseRollout[idxB];
  const sA = shockRollout?.[idxA] ?? null;
  const sB = shockRollout?.[idxB] ?? null;
  const isDiff = Boolean(sA && sB && diffMode);

  const states: CascadeTowerState[] = new Array(collection.cells.length);
  for (let idx = 0; idx < collection.cells.length; idx++) {
    const cell = collection.cells[idx];
    const { latIdx: i, lonIdx: j, elevM, cellIndex } = cell;

    if (isDiff && sA && sB) {
      const bNet = computeCellCascade(
        sampleRolloutChannel(bA, bB, alpha, 0, i, j),
        sampleRolloutChannel(bA, bB, alpha, 1, i, j),
        sampleRolloutChannel(bA, bB, alpha, 2, i, j),
        sampleRolloutChannel(bA, bB, alpha, 3, i, j),
        sampleRolloutChannel(bA, bB, alpha, 4, i, j),
        sampleRolloutChannel(bA, bB, alpha, 5, i, j),
        i, elevM,
      ).netBalance;
      const sNet = computeCellCascade(
        sampleRolloutChannel(sA, sB, alpha, 0, i, j),
        sampleRolloutChannel(sA, sB, alpha, 1, i, j),
        sampleRolloutChannel(sA, sB, alpha, 2, i, j),
        sampleRolloutChannel(sA, sB, alpha, 3, i, j),
        sampleRolloutChannel(sA, sB, alpha, 4, i, j),
        sampleRolloutChannel(sA, sB, alpha, 5, i, j),
        i, elevM,
      ).netBalance;
      const delta = sNet - bNet;

      if (Math.abs(delta) < 0.08 * deltaScaleMax) {
        states[idx] = { cellIndex, height: 0, color: '#1E293B' };
      } else {
        states[idx] = {
          cellIndex,
          height: Math.min(320000, Math.pow(Math.abs(delta) / deltaScaleMax, 0.85) * 300000),
          color: deltaTowerColor(delta, deltaScaleMax),
        };
      }
    } else {
      const rA = sA ?? bA;
      const rB = sB ?? bB;
      const sample = computeCellCascade(
        sampleRolloutChannel(rA, rB, alpha, 0, i, j),
        sampleRolloutChannel(rA, rB, alpha, 1, i, j),
        sampleRolloutChannel(rA, rB, alpha, 2, i, j),
        sampleRolloutChannel(rA, rB, alpha, 3, i, j),
        sampleRolloutChannel(rA, rB, alpha, 4, i, j),
        sampleRolloutChannel(rA, rB, alpha, 5, i, j),
        i, elevM,
      );
      const val = sample.netBalance;
      states[idx] = {
        cellIndex,
        height:
          Math.abs(val) < 0.5
            ? 4000
            : Math.min(340000, Math.pow(Math.abs(val), 0.85) * 26000),
        color: forecastTowerColor(val),
      };
    }
  }

  return states;
}

/**
 * Updates 3D tower heights & colors in-place for the current sub-day state.
 */
export function updateCascadeTowersGeoJson(
  collection: CascadeTowerCollection,
  baseRollout: number[][][][],
  shockRollout: number[][][][] | null,
  idxA: number,
  idxB: number,
  alpha: number,
  diffMode: boolean,
  deltaScaleMax: number,
): GeoJSON.FeatureCollection<GeoJSON.Polygon> {
  const bA = baseRollout[idxA];
  const bB = baseRollout[idxB];
  const sA = shockRollout?.[idxA] ?? null;
  const sB = shockRollout?.[idxB] ?? null;
  const isDiff = Boolean(sA && sB && diffMode);

  const features = collection.geojson.features;
  for (let idx = 0; idx < collection.cells.length; idx++) {
    const cell = collection.cells[idx];
    const { latIdx: i, lonIdx: j, elevM } = cell;
    const props = features[idx].properties!;

    if (isDiff && sA && sB) {
      const bNet = computeCellCascade(
        sampleRolloutChannel(bA, bB, alpha, 0, i, j),
        sampleRolloutChannel(bA, bB, alpha, 1, i, j),
        sampleRolloutChannel(bA, bB, alpha, 2, i, j),
        sampleRolloutChannel(bA, bB, alpha, 3, i, j),
        sampleRolloutChannel(bA, bB, alpha, 4, i, j),
        sampleRolloutChannel(bA, bB, alpha, 5, i, j),
        i, elevM,
      ).netBalance;
      const sNet = computeCellCascade(
        sampleRolloutChannel(sA, sB, alpha, 0, i, j),
        sampleRolloutChannel(sA, sB, alpha, 1, i, j),
        sampleRolloutChannel(sA, sB, alpha, 2, i, j),
        sampleRolloutChannel(sA, sB, alpha, 3, i, j),
        sampleRolloutChannel(sA, sB, alpha, 4, i, j),
        sampleRolloutChannel(sA, sB, alpha, 5, i, j),
        i, elevM,
      ).netBalance;
      const delta = sNet - bNet;

      if (Math.abs(delta) < 0.08 * deltaScaleMax) {
        props.height = 0;
        props.color = '#1E293B';
      } else {
        props.height = Math.min(320000, Math.pow(Math.abs(delta) / deltaScaleMax, 0.85) * 300000);
        props.color = deltaTowerColor(delta, deltaScaleMax);
      }
    } else {
      const rA = sA ?? bA;
      const rB = sB ?? bB;
      const sample = computeCellCascade(
        sampleRolloutChannel(rA, rB, alpha, 0, i, j),
        sampleRolloutChannel(rA, rB, alpha, 1, i, j),
        sampleRolloutChannel(rA, rB, alpha, 2, i, j),
        sampleRolloutChannel(rA, rB, alpha, 3, i, j),
        sampleRolloutChannel(rA, rB, alpha, 4, i, j),
        sampleRolloutChannel(rA, rB, alpha, 5, i, j),
        i, elevM,
      );
      const val = sample.netBalance;
      props.height =
        Math.abs(val) < 0.5
          ? 4000
          : Math.min(340000, Math.pow(Math.abs(val), 0.85) * 26000);
      props.color = forecastTowerColor(val);
    }
  }

  return collection.geojson;
}

/**
 * Computes the 10-day CascadeDayMetrics series for All-India or a single cell.
 */
export function computeRolloutCascadeSeries(
  rollout: number[][][][],
  cells: CascadeTowerCell[],
  selectedCellIndex: number | null,
): CascadeDayMetrics[] {
  const targetCells =
    selectedCellIndex !== null
      ? cells.filter((c) => c.cellIndex === selectedCellIndex)
      : cells;

  return rollout.map((step) => {
    let sHydro = 0;
    let sWind = 0;
    let dAgri = 0;
    let dCooling = 0;
    let waterVolumeBL = 0;
    let rhoSum = 0;
    let feelsSum = 0;
    let deficitSum = 0;
    let elevSum = 0;

    for (const cell of targetCells) {
      const { latIdx: i, lonIdx: j, elevM } = cell;
      const c = computeCellCascade(
        step[0][i][j], step[1][i][j], step[2][i][j], step[3][i][j], step[4][i][j], step[5][i][j],
        i, elevM,
      );
      sHydro += c.sHydro;
      sWind += c.sWind;
      dAgri += c.dAgri;
      dCooling += c.dCooling;
      waterVolumeBL += c.waterVolumeBL;
      rhoSum += c.rho;
      feelsSum += c.tFeelsC;
      deficitSum += c.waterDeficitMm;
      elevSum += c.elevM;
    }

    const n = Math.max(1, targetCells.length);
    const supply = sHydro + sWind;
    const demand = dAgri + dCooling;
    const netBalance = supply - demand;

    return {
      sHydro,
      sWind,
      supply,
      dAgri,
      dCooling,
      demand,
      netBalance,
      waterVolumeBL,
      economicImpactCr: netBalance * 4.2,
      avgRho: rhoSum / n,
      avgFeelsC: feelsSum / n,
      avgWaterDeficitMm: deficitSum / n,
      avgElevM: elevSum / n,
    };
  });
}

export function interpolateCascadeDay(
  series: CascadeDayMetrics[],
  dayFloat: number,
): CascadeDayMetrics {
  const clamped = Math.max(1, Math.min(series.length, dayFloat));
  const idxA = Math.min(series.length - 1, Math.max(0, Math.floor(clamped) - 1));
  const idxB = Math.min(series.length - 1, idxA + 1);
  const f = clamped - Math.floor(clamped);
  const alpha = idxA === idxB ? 0 : f * f * (3 - 2 * f);

  const a = series[idxA];
  const b = series[idxB];
  const mix = (x: number, y: number) => (1 - alpha) * x + alpha * y;

  return {
    sHydro: mix(a.sHydro, b.sHydro),
    sWind: mix(a.sWind, b.sWind),
    supply: mix(a.supply, b.supply),
    dAgri: mix(a.dAgri, b.dAgri),
    dCooling: mix(a.dCooling, b.dCooling),
    demand: mix(a.demand, b.demand),
    netBalance: mix(a.netBalance, b.netBalance),
    waterVolumeBL: mix(a.waterVolumeBL, b.waterVolumeBL),
    economicImpactCr: mix(a.economicImpactCr, b.economicImpactCr),
    avgRho: mix(a.avgRho, b.avgRho),
    avgFeelsC: mix(a.avgFeelsC, b.avgFeelsC),
    avgWaterDeficitMm: mix(a.avgWaterDeficitMm, b.avgWaterDeficitMm),
    avgElevM: mix(a.avgElevM, b.avgElevM),
  };
}
