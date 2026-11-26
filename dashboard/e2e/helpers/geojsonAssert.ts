import type { GeoJsonFeature, GeoJsonFeatureCollection } from '../contracts';

export interface RingExtraction {
  outerRings: number[][][];
  allRings: number[][][];
}

export interface GeoJsonValidationStats {
  featureCount: number;
  minLon: number;
  maxLon: number;
  minLat: number;
  maxLat: number;
  vertexCount: number;
  invalidCoords: number;
  unclosedRings: number;
  shortRings: number;
  zeroAreaOuterRings: number;
  disputedHits: string[];
}

export function extractRingsFromFeature(feature: GeoJsonFeature): RingExtraction {
  const outerRings: number[][][] = [];
  const allRings: number[][][] = [];
  const geom = feature.geometry;
  if (!geom) return { outerRings, allRings };

  if (geom.type === 'Polygon') {
    const poly = geom.coordinates as number[][][];
    if (Array.isArray(poly)) {
      poly.forEach((ring, idx) => {
        if (Array.isArray(ring)) {
          allRings.push(ring);
          if (idx === 0) outerRings.push(ring);
        }
      });
    }
  } else if (geom.type === 'MultiPolygon') {
    const mpoly = geom.coordinates as number[][][][];
    if (Array.isArray(mpoly)) {
      for (const poly of mpoly) {
        if (Array.isArray(poly)) {
          poly.forEach((ring, idx) => {
            if (Array.isArray(ring)) {
              allRings.push(ring);
              if (idx === 0) outerRings.push(ring);
            }
          });
        }
      }
    }
  }

  return { outerRings, allRings };
}

export function shoelaceSignedArea(ring: number[][]): number {
  if (!Array.isArray(ring) || ring.length < 3) return 0;
  let sum = 0;
  for (let i = 0; i < ring.length; i++) {
    const curr = ring[i];
    const next = ring[(i + 1) % ring.length];
    if (!curr || !next) continue;
    const x1 = Number(curr[0]);
    const y1 = Number(curr[1]);
    const x2 = Number(next[0]);
    const y2 = Number(next[1]);
    if (!Number.isFinite(x1) || !Number.isFinite(y1) || !Number.isFinite(x2) || !Number.isFinite(y2)) {
      return Number.NaN;
    }
    sum += x1 * y2 - x2 * y1;
  }
  return 0.5 * sum;
}

export function pointInRing(lon: number, lat: number, ring: number[][]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0];
    const yi = ring[i][1];
    const xj = ring[j][0];
    const yj = ring[j][1];
    const intersect =
      yi > lat !== yj > lat &&
      lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-18) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

export function pointInPolygonRings(lon: number, lat: number, polyRings: number[][][]): boolean {
  if (polyRings.length === 0) return false;
  if (!pointInRing(lon, lat, polyRings[0])) return false;
  for (let h = 1; h < polyRings.length; h++) {
    if (pointInRing(lon, lat, polyRings[h])) return false;
  }
  return true;
}

export function pointInFeature(lon: number, lat: number, feature: GeoJsonFeature): boolean {
  const geom = feature.geometry;
  if (!geom) return false;
  if (geom.type === 'Polygon') {
    return pointInPolygonRings(lon, lat, geom.coordinates as number[][][]);
  }
  if (geom.type === 'MultiPolygon') {
    const mpoly = geom.coordinates as number[][][][];
    return mpoly.some((poly) => pointInPolygonRings(lon, lat, poly));
  }
  return false;
}

export function pointInFeatureCollection(
  lon: number,
  lat: number,
  fc: GeoJsonFeatureCollection,
): boolean {
  return fc.features.some((f) => pointInFeature(lon, lat, f));
}

export function scanDisputedProperties(fc: GeoJsonFeatureCollection): string[] {
  const hits: string[] = [];
  const suspiciousPattern =
    /disput|dashed|stroke[-_]?dasharray|dasharray|border[-_]?style[^,}]*dash|line[-_]?dasharray|line[-_]?style[^,}]*dash|claim|loc_?line/i;
  const benignNegations =
    /"(?:disputed|dashed|is_disputed|claimed|has_disputed_border)"\s*:\s*(?:false|null|"none"|"solid")/gi;

  fc.features.forEach((feature, idx) => {
    const raw = JSON.stringify(feature.properties ?? {});
    const scrubbed = raw.replace(benignNegations, '');
    if (suspiciousPattern.test(scrubbed)) {
      hits.push(`feature[${idx}]: ${raw}`);
    }
  });
  return hits;
}

export function computeGeoJsonStats(fc: GeoJsonFeatureCollection): GeoJsonValidationStats {
  let minLon = Infinity;
  let maxLon = -Infinity;
  let minLat = Infinity;
  let maxLat = -Infinity;
  let vertexCount = 0;
  let invalidCoords = 0;
  let unclosedRings = 0;
  let shortRings = 0;
  let zeroAreaOuterRings = 0;

  for (const feature of fc.features) {
    const { outerRings, allRings } = extractRingsFromFeature(feature);

    for (const ring of allRings) {
      if (ring.length < 4) shortRings++;
      const first = ring[0];
      const last = ring[ring.length - 1];
      if (
        !first ||
        !last ||
        Math.abs(first[0] - last[0]) > 1e-9 ||
        Math.abs(first[1] - last[1]) > 1e-9
      ) {
        unclosedRings++;
      }
      for (const pt of ring) {
        vertexCount++;
        if (
          !Array.isArray(pt) ||
          pt.length < 2 ||
          typeof pt[0] !== 'number' ||
          typeof pt[1] !== 'number' ||
          !Number.isFinite(pt[0]) ||
          !Number.isFinite(pt[1])
        ) {
          invalidCoords++;
          continue;
        }
        const [lon, lat] = pt;
        if (lon < minLon) minLon = lon;
        if (lon > maxLon) maxLon = lon;
        if (lat < minLat) minLat = lat;
        if (lat > maxLat) maxLat = lat;
      }
    }

    for (const outer of outerRings) {
      const area = Math.abs(shoelaceSignedArea(outer));
      if (!Number.isFinite(area) || area <= 1e-10) {
        zeroAreaOuterRings++;
      }
    }
  }

  return {
    featureCount: fc.features.length,
    minLon,
    maxLon,
    minLat,
    maxLat,
    vertexCount,
    invalidCoords,
    unclosedRings,
    shortRings,
    zeroAreaOuterRings,
    disputedHits: scanDisputedProperties(fc),
  };
}
