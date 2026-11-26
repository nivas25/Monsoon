import fs from 'node:fs';
import path from 'node:path';
import type { GeoJsonFeatureCollection } from '../contracts';
import { expect, test } from '../pw';
import { DASHBOARD_DIR } from '../helpers/dynamicImport';
import {
  computeGeoJsonStats,
  extractRingsFromFeature,
  shoelaceSignedArea,
} from '../helpers/geojsonAssert';

function loadGeoJson(): GeoJsonFeatureCollection {
  const geoPath = path.join(DASHBOARD_DIR, 'public', 'india_official.geojson');
  return JSON.parse(fs.readFileSync(geoPath, 'utf8')) as GeoJsonFeatureCollection;
}

test.describe('Tier 2 — F2 GeoJSON Geometry & Boundary Corner Cases', () => {
  test('T2-F2-01: Extreme cardinal points span West<=68.5, East>=97.0, South<=7.0, North>=36.8', async () => {
    const stats = computeGeoJsonStats(loadGeoJson());
    expect(stats.minLon).toBeLessThanOrEqual(68.5);
    expect(stats.maxLon).toBeGreaterThanOrEqual(97.0);
    expect(stats.minLat).toBeLessThanOrEqual(7.0);
    expect(stats.maxLat).toBeGreaterThanOrEqual(36.8);
  });

  test('T2-F2-02: Every ring across all features is closed (first === last) with >= 4 vertices', async () => {
    const stats = computeGeoJsonStats(loadGeoJson());
    expect(stats.shortRings).toBe(0);
    expect(stats.unclosedRings).toBe(0);
  });

  test('T2-F2-03: Zero NaN, Infinity, or null coordinates anywhere in india_official.geojson', async () => {
    const stats = computeGeoJsonStats(loadGeoJson());
    expect(stats.vertexCount).toBeGreaterThan(500);
    expect(stats.invalidCoords).toBe(0);
  });

  test('T2-F2-04: Non-zero positive shoelace area on every outer polygon ring', async () => {
    const fc = loadGeoJson();
    let outerCount = 0;
    for (const feature of fc.features) {
      const { outerRings } = extractRingsFromFeature(feature);
      for (const ring of outerRings) {
        outerCount++;
        const absArea = Math.abs(shoelaceSignedArea(ring));
        expect(Number.isFinite(absArea)).toBe(true);
        expect(absArea).toBeGreaterThan(1e-6);
      }
    }
    expect(outerCount).toBeGreaterThanOrEqual(28);
  });

  test('T2-F2-05: Every feature carries valid Polygon/MultiPolygon geometry and non-empty properties', async () => {
    const fc = loadGeoJson();
    for (const feature of fc.features) {
      expect(feature.type).toBe('Feature');
      expect(['Polygon', 'MultiPolygon']).toContain(feature.geometry.type);
      expect(feature.properties).not.toBeNull();
      expect(Object.keys(feature.properties ?? {}).length).toBeGreaterThan(0);
    }
  });
});
