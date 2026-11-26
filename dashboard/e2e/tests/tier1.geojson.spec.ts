import fs from 'node:fs';
import path from 'node:path';
import type { GeoJsonFeatureCollection } from '../contracts';
import { expect, test } from '../pw';
import { DASHBOARD_DIR } from '../helpers/dynamicImport';
import {
  computeGeoJsonStats,
  extractRingsFromFeature,
  pointInFeatureCollection,
  scanDisputedProperties,
} from '../helpers/geojsonAssert';

function loadIndiaGeoJson(): GeoJsonFeatureCollection {
  const geoPath = path.join(DASHBOARD_DIR, 'public', 'india_official.geojson');
  if (!fs.existsSync(geoPath)) {
    throw new Error(`Missing ${geoPath} (expected after M1).`);
  }
  return JSON.parse(fs.readFileSync(geoPath, 'utf8')) as GeoJsonFeatureCollection;
}

test.describe('Tier 1 — F2 Official India Boundary GeoJSON', () => {
  test('T1-F2-01: india_official.geojson is valid FeatureCollection with >= 28 state/UT features', async () => {
    const fc = loadIndiaGeoJson();
    expect(fc.type).toBe('FeatureCollection');
    expect(Array.isArray(fc.features)).toBe(true);
    expect(fc.features.length).toBeGreaterThanOrEqual(28);
  });

  test('T1-F2-02: All vertices are WGS84 [lon, lat] within India neighborhood [67..98.5, 6..38]', async () => {
    const fc = loadIndiaGeoJson();
    const stats = computeGeoJsonStats(fc);
    expect(stats.invalidCoords).toBe(0);
    expect(stats.minLon).toBeGreaterThanOrEqual(67.0);
    expect(stats.maxLon).toBeLessThanOrEqual(98.5);
    expect(stats.minLat).toBeGreaterThanOrEqual(6.0);
    expect(stats.maxLat).toBeLessThanOrEqual(38.0);
  });

  test('T1-F2-03: Overall bounding box covers 68E-97.5E and 6.7N-37.1N', async () => {
    const fc = loadIndiaGeoJson();
    const stats = computeGeoJsonStats(fc);
    expect(stats.minLon).toBeLessThanOrEqual(68.5);
    expect(stats.maxLon).toBeGreaterThanOrEqual(97.0);
    expect(stats.minLat).toBeLessThanOrEqual(7.0);
    expect(stats.maxLat).toBeGreaterThanOrEqual(36.8);
  });

  test('T1-F2-04: Full Jammu & Kashmir + Ladakh coverage including Srinagar, Leh, PoK & Aksai Chin', async () => {
    const fc = loadIndiaGeoJson();
    expect(pointInFeatureCollection(74.8, 34.08, fc)).toBe(true); // Srinagar
    expect(pointInFeatureCollection(77.58, 34.15, fc)).toBe(true); // Leh
    expect(pointInFeatureCollection(74.0, 35.5, fc)).toBe(true); // PoK / Gilgit-Baltistan
    expect(pointInFeatureCollection(79.2, 35.0, fc)).toBe(true); // Aksai Chin

    let maxNorthernLat = -Infinity;
    for (const feature of fc.features) {
      const { allRings } = extractRingsFromFeature(feature);
      for (const ring of allRings) {
        for (const [lon, lat] of ring) {
          if (lon >= 73.0 && lon <= 79.5 && lat > maxNorthernLat) {
            maxNorthernLat = lat;
          }
        }
      }
    }
    expect(maxNorthernLat).toBeGreaterThanOrEqual(36.8);
  });

  test('T1-F2-05: Full Arunachal Pradesh coverage including Itanagar & eastern extent >= 97E', async () => {
    const fc = loadIndiaGeoJson();
    expect(pointInFeatureCollection(93.62, 27.1, fc)).toBe(true); // Itanagar
    expect(pointInFeatureCollection(96.5, 28.1, fc)).toBe(true); // Eastern Arunachal

    let maxEasternLon = -Infinity;
    for (const feature of fc.features) {
      const { allRings } = extractRingsFromFeature(feature);
      for (const ring of allRings) {
        for (const [lon, lat] of ring) {
          if (lat >= 26.8 && lat <= 29.4 && lon > maxEasternLon) {
            maxEasternLon = lon;
          }
        }
      }
    }
    expect(maxEasternLon).toBeGreaterThanOrEqual(97.0);
  });

  test('T1-F2-06: Zero disputed or dashed border properties across all GeoJSON features', async () => {
    const fc = loadIndiaGeoJson();
    const hits = scanDisputedProperties(fc);
    expect(hits).toEqual([]);
  });
});
