import { INDIA_GRID } from '../lib/constants';
import type { MaskMode } from '../types/climate';

export const MIN_RING_AREA_DEG2 = 1e-4;

export const WORLD_RING_CCW: readonly [number, number][] = [
  [-180, -85],
  [180, -85],
  [180, 85],
  [-180, 85],
  [-180, -85],
];

/**
 * Computes the signed shoelace area of a 2D coordinate ring in degrees².
 * Positive (> 0) indicates counter-clockwise (CCW) winding;
 * Negative (< 0) indicates clockwise (CW) winding.
 */
export function validateRingWinding(ring: number[][]): number {
  if (!Array.isArray(ring) || ring.length < 3) {
    return 0;
  }

  const pts: [number, number][] = [];
  for (let i = 0; i < ring.length; i++) {
    const pt = ring[i];
    if (
      !Array.isArray(pt) ||
      pt.length < 2 ||
      !Number.isFinite(pt[0]) ||
      !Number.isFinite(pt[1])
    ) {
      return 0;
    }
    pts.push([pt[0], pt[1]]);
  }

  const n = pts.length;
  const first = pts[0];
  const last = pts[n - 1];
  const isClosed = first[0] === last[0] && first[1] === last[1];
  const count = isClosed ? n - 1 : n;

  if (count < 3) {
    return 0;
  }

  let doubleArea = 0;
  for (let i = 0; i < count; i++) {
    const j = (i + 1) % count;
    doubleArea += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
  }

  return 0.5 * doubleArea;
}

/**
 * Sanitizes, closes, and enforces the requested winding direction on a ring.
 * Returns an empty array if the ring has invalid coordinates or fewer than 3 distinct vertices.
 */
export function normalizeRing(ring: number[][], wantCCW: boolean): number[][] {
  if (!Array.isArray(ring) || ring.length < 3) {
    return [];
  }

  const cleaned: number[][] = [];
  for (let i = 0; i < ring.length; i++) {
    const pt = ring[i];
    if (
      !Array.isArray(pt) ||
      pt.length < 2 ||
      !Number.isFinite(pt[0]) ||
      !Number.isFinite(pt[1])
    ) {
      return [];
    }
    cleaned.push([pt[0], pt[1]]);
  }

  const first = cleaned[0];
  const last = cleaned[cleaned.length - 1];
  if (first[0] !== last[0] || first[1] !== last[1]) {
    cleaned.push([first[0], first[1]]);
  }

  if (cleaned.length < 4) {
    return [];
  }

  const signedArea = validateRingWinding(cleaned);
  if (!Number.isFinite(signedArea) || Math.abs(signedArea) === 0) {
    return [];
  }

  if ((wantCCW && signedArea < 0) || (!wantCCW && signedArea > 0)) {
    cleaned.reverse();
  }

  return cleaned;
}

function normalizePolygonRings(
  rings: number[][][],
  minArea = MIN_RING_AREA_DEG2
): number[][][] | null {
  if (!Array.isArray(rings) || rings.length === 0) {
    return null;
  }

  const exterior = normalizeRing(rings[0], true);
  if (exterior.length < 4 || Math.abs(validateRingWinding(exterior)) < minArea) {
    return null;
  }

  const normalized: number[][][] = [exterior];
  for (let i = 1; i < rings.length; i++) {
    const hole = normalizeRing(rings[i], false);
    if (hole.length >= 4 && Math.abs(validateRingWinding(hole)) >= minArea) {
      normalized.push(hole);
    }
  }

  return normalized;
}

function extractPolygonCoordSets(
  geometry: GeoJSON.Geometry | null | undefined
): number[][][][] {
  if (!geometry) {
    return [];
  }
  if (geometry.type === 'Polygon') {
    return [geometry.coordinates];
  }
  if (geometry.type === 'MultiPolygon') {
    return geometry.coordinates;
  }
  if (geometry.type === 'GeometryCollection') {
    const collected: number[][][][] = [];
    for (const child of geometry.geometries) {
      collected.push(...extractPolygonCoordSets(child));
    }
    return collected;
  }
  return [];
}

function cloneWorldRing(): number[][] {
  return WORLD_RING_CCW.map(([lon, lat]) => [lon, lat]);
}

function buildBasinRing(wantCCW: boolean): number[][] {
  const { lonMin, lonMax, latMin, latMax } = INDIA_GRID.bounds;
  return normalizeRing(
    [
      [lonMin, latMin],
      [lonMax, latMin],
      [lonMax, latMax],
      [lonMin, latMax],
      [lonMin, latMin],
    ],
    wantCCW
  );
}

function extractIndiaExteriorRingsCW(
  indiaGeoJson: GeoJSON.FeatureCollection
): number[][][] {
  const features = indiaGeoJson?.features ?? [];
  const nationalFeatures = features.filter(
    (f) => f?.properties?.kind === 'national'
  );
  const sourceFeatures =
    nationalFeatures.length > 0 ? nationalFeatures : features;

  const holesCW: number[][][] = [];
  for (const feat of sourceFeatures) {
    const polySets = extractPolygonCoordSets(feat?.geometry);
    for (const rings of polySets) {
      if (!rings || rings.length === 0) {
        continue;
      }
      const normalized = normalizeRing(rings[0], false);
      if (
        normalized.length >= 4 &&
        Math.abs(validateRingWinding(normalized)) >= MIN_RING_AREA_DEG2
      ) {
        holesCW.push(normalized);
      }
    }
  }

  return holesCW;
}

function normalizeFeaturesByKind(
  collection: GeoJSON.FeatureCollection | undefined,
  kind: string
): number[][][][] {
  const features = collection?.features ?? [];
  const matching = features.filter((f) => f?.properties?.kind === kind);
  const polygons: number[][][][] = [];

  for (const feat of matching) {
    const polySets = extractPolygonCoordSets(feat?.geometry);
    for (const rings of polySets) {
      const normalized = normalizePolygonRings(rings, MIN_RING_AREA_DEG2);
      if (normalized) {
        polygons.push(normalized);
      }
    }
  }

  return polygons;
}

/**
 * Builds the Inverted Dark Space Mask GeoJSON for MapLibre fill rendering.
 *
 * - `'satellite'`: empty FeatureCollection (no masking).
 * - `'basin'`: world outer frame with a single CW hole for [65..101, 6..38].
 * - `'india'`: world-minus-basin outer frame + normalized foreign_land polygons
 *   (or world-minus-India-rings fallback when seaGeoJson is omitted).
 */
export function buildInvertedMaskFeature(
  mode: MaskMode,
  indiaGeoJson: GeoJSON.FeatureCollection,
  seaGeoJson?: GeoJSON.FeatureCollection
): GeoJSON.FeatureCollection {
  if (mode === 'satellite') {
    return {
      type: 'FeatureCollection',
      features: [],
    };
  }

  const worldOuterCCW = cloneWorldRing();
  const basinHoleCW = buildBasinRing(false);

  if (mode === 'basin') {
    return {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { kind: 'basin-mask' },
          geometry: {
            type: 'Polygon',
            coordinates: [worldOuterCCW, basinHoleCW],
          },
        },
      ],
    };
  }

  // mode === 'india'
  const foreignPolygons = normalizeFeaturesByKind(seaGeoJson, 'foreign_land');

  if (foreignPolygons.length > 0) {
    const foreignGeometry: GeoJSON.Polygon | GeoJSON.MultiPolygon =
      foreignPolygons.length === 1
        ? { type: 'Polygon', coordinates: foreignPolygons[0] }
        : { type: 'MultiPolygon', coordinates: foreignPolygons };

    return {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { kind: 'outer-frame' },
          geometry: {
            type: 'Polygon',
            coordinates: [worldOuterCCW, basinHoleCW],
          },
        },
        {
          type: 'Feature',
          properties: { kind: 'foreign-land' },
          geometry: foreignGeometry,
        },
      ],
    };
  }

  // Fallback when seaGeoJson is omitted or lacks foreign_land polygons:
  // punch India's disjoint national exterior rings (CW) directly out of the world frame.
  const indiaHolesCW = extractIndiaExteriorRingsCW(indiaGeoJson);

  return {
    type: 'FeatureCollection',
    features: [
      {
        type: 'Feature',
        properties: { kind: 'india-fallback-mask' },
        geometry: {
          type: 'Polygon',
          coordinates: [worldOuterCCW, ...indiaHolesCW],
        },
      },
    ],
  };
}

/**
 * Builds the soft ocean veil GeoJSON for India Focus Mode so the Arabian Sea
 * and Bay of Bengal remain softly visible while keeping India unobstructed.
 */
export function buildOceanVeilFeature(
  mode: MaskMode,
  seaGeoJson?: GeoJSON.FeatureCollection,
  indiaGeoJson?: GeoJSON.FeatureCollection
): GeoJSON.FeatureCollection {
  if (mode !== 'india') {
    return {
      type: 'FeatureCollection',
      features: [],
    };
  }

  const oceanPolygons = normalizeFeaturesByKind(seaGeoJson, 'ocean');

  if (oceanPolygons.length > 0) {
    const oceanGeometry: GeoJSON.Polygon | GeoJSON.MultiPolygon =
      oceanPolygons.length === 1
        ? { type: 'Polygon', coordinates: oceanPolygons[0] }
        : { type: 'MultiPolygon', coordinates: oceanPolygons };

    return {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { kind: 'ocean' },
          geometry: oceanGeometry,
        },
      ],
    };
  }

  if (indiaGeoJson) {
    const basinOuterCCW = buildBasinRing(true);
    const indiaHolesCW = extractIndiaExteriorRingsCW(indiaGeoJson);
    return {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { kind: 'ocean-fallback' },
          geometry: {
            type: 'Polygon',
            coordinates: [basinOuterCCW, ...indiaHolesCW],
          },
        },
      ],
    };
  }

  return {
    type: 'FeatureCollection',
    features: [],
  };
}

/**
 * Builds the outer boundary LineString for the 32x36 Monsoon Basin [65..101, 6..38].
 */
export function buildBasinBoundaryGeoJson(): GeoJSON.FeatureCollection {
  const { lonMin, lonMax, latMin, latMax } = INDIA_GRID.bounds;
  return {
    type: 'FeatureCollection',
    features: [
      {
        type: 'Feature',
        properties: { kind: 'basin-boundary' },
        geometry: {
          type: 'LineString',
          coordinates: [
            [lonMin, latMin],
            [lonMax, latMin],
            [lonMax, latMax],
            [lonMin, latMax],
            [lonMin, latMin],
          ],
        },
      },
    ],
  };
}

/**
 * Builds the 32x36 1°x1° ERA5 wireframe grid over [65.0..101.0°E, 6.0..38.0°N]
 * (33 latitude lines + 37 longitude lines = 70 LineString features) with 1.0°
 * intermediate vertices so lines drape smoothly over 3D Terrarium elevation.
 */
export function buildEra5WireframeGeoJson(): GeoJSON.FeatureCollection {
  const { lonMin, lonMax, latMin, latMax, resolutionDeg } = {
    ...INDIA_GRID.bounds,
    resolutionDeg: INDIA_GRID.resolutionDeg,
  };

  const latStepCount = Math.round((latMax - latMin) / resolutionDeg);
  const lonStepCount = Math.round((lonMax - lonMin) / resolutionDeg);
  const features: GeoJSON.Feature<GeoJSON.LineString>[] = [];

  for (let i = 0; i <= latStepCount; i++) {
    const lat = latMin + i * resolutionDeg;
    const coords: [number, number][] = [];
    for (let j = 0; j <= lonStepCount; j++) {
      const lon = lonMin + j * resolutionDeg;
      coords.push([lon, lat]);
    }
    features.push({
      type: 'Feature',
      properties: { kind: 'wireframe-lat', lat },
      geometry: {
        type: 'LineString',
        coordinates: coords,
      },
    });
  }

  for (let j = 0; j <= lonStepCount; j++) {
    const lon = lonMin + j * resolutionDeg;
    const coords: [number, number][] = [];
    for (let i = 0; i <= latStepCount; i++) {
      const lat = latMin + i * resolutionDeg;
      coords.push([lon, lat]);
    }
    features.push({
      type: 'Feature',
      properties: { kind: 'wireframe-lon', lon },
      geometry: {
        type: 'LineString',
        coordinates: coords,
      },
    });
  }

  return {
    type: 'FeatureCollection',
    features,
  };
}
