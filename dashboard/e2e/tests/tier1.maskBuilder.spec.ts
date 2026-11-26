import fs from 'node:fs';
import path from 'node:path';
import type { GeoJsonFeatureCollection, MaskBuilderModule } from '../contracts';
import { expect, test } from '../pw';
import { DASHBOARD_DIR, importDashboardModule } from '../helpers/dynamicImport';
import {
  extractRingsFromFeature,
  pointInFeatureCollection,
  shoelaceSignedArea,
} from '../helpers/geojsonAssert';

function loadPublicGeoJson(name: string): GeoJsonFeatureCollection | undefined {
  const p = path.join(DASHBOARD_DIR, 'public', name);
  if (!fs.existsSync(p)) return undefined;
  return JSON.parse(fs.readFileSync(p, 'utf8')) as GeoJsonFeatureCollection;
}

function assertNormalizedPolygonWinding(rings: number[][][]): void {
  expect(rings.length).toBeGreaterThanOrEqual(1);
  expect(shoelaceSignedArea(rings[0])).toBeGreaterThan(0);
  for (let i = 1; i < rings.length; i++) {
    expect(shoelaceSignedArea(rings[i])).toBeLessThan(0);
  }
}

test.describe('Tier 1 — F3 Inverted Dark Space Mask, Basin & Wireframe Builder', () => {
  test('T1-F3-01: buildInvertedMaskFeature("india") validates all mask features winding and masks Beijing/Islamabad but not Delhi', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');
    const india = loadPublicGeoJson('india_official.geojson');
    expect(india).toBeDefined();
    const sea = loadPublicGeoJson('monsoon_seas_mask.geojson');

    const mask = mod.buildInvertedMaskFeature('india', india!, sea);
    expect(mask.type).toBe('FeatureCollection');
    expect(mask.features.length).toBeGreaterThanOrEqual(1);

    const outerGeom = mask.features[0].geometry;
    expect(outerGeom.type).toBe('Polygon');
    const outerRings = outerGeom.coordinates as number[][][];
    expect(outerRings.length).toBeGreaterThanOrEqual(2);

    // Validate winding of ALL returned features (outer-frame AND foreign-land if present)
    for (const feat of mask.features) {
      if (feat.geometry.type === 'Polygon') {
        assertNormalizedPolygonWinding(feat.geometry.coordinates as number[][][]);
      } else if (feat.geometry.type === 'MultiPolygon') {
        const mpoly = feat.geometry.coordinates as number[][][][];
        expect(mpoly.length).toBeGreaterThanOrEqual(1);
        for (const poly of mpoly) {
          assertNormalizedPolygonWinding(poly);
        }
      } else {
        throw new Error(`Unexpected mask geometry type: ${feat.geometry.type}`);
      }
    }

    // Point-in-mask sanity checks: Delhi is NOT masked, foreign capitals ARE masked
    expect(pointInFeatureCollection(77.2, 28.6, mask)).toBe(false); // New Delhi
    expect(pointInFeatureCollection(116.4, 39.9, mask)).toBe(true); // Beijing
    expect(pointInFeatureCollection(73.0, 33.7, mask)).toBe(true); // Islamabad
  });

  test('T1-F3-02: buildInvertedMaskFeature("basin") masks outside [65..101, 6..38]', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');
    const india = loadPublicGeoJson('india_official.geojson')!;
    const mask = mod.buildInvertedMaskFeature('basin', india);

    expect(mask.type).toBe('FeatureCollection');
    expect(mask.features.length).toBeGreaterThanOrEqual(1);
    const { allRings } = extractRingsFromFeature(mask.features[0]);
    expect(allRings.length).toBeGreaterThanOrEqual(2);

    const holeRing = allRings[1];
    const lons = holeRing.map((p) => p[0]);
    const lats = holeRing.map((p) => p[1]);
    expect(Math.min(...lons)).toBeCloseTo(65.0, 2);
    expect(Math.max(...lons)).toBeCloseTo(101.0, 2);
    expect(Math.min(...lats)).toBeCloseTo(6.0, 2);
    expect(Math.max(...lats)).toBeCloseTo(38.0, 2);
    expect(shoelaceSignedArea(holeRing)).toBeLessThan(0);
  });

  test('T1-F3-03: buildInvertedMaskFeature("satellite") produces zero blocking mask features', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');
    const india = loadPublicGeoJson('india_official.geojson')!;
    const mask = mod.buildInvertedMaskFeature('satellite', india);

    expect(mask.type).toBe('FeatureCollection');
    expect(mask.features).toHaveLength(0);
  });

  test('T1-F3-04: buildOceanVeilFeature is non-empty for "india" and empty for "basin" / "satellite"', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');
    const sea = loadPublicGeoJson('monsoon_seas_mask.geojson');

    const indiaVeil = mod.buildOceanVeilFeature('india', sea);
    const basinVeil = mod.buildOceanVeilFeature('basin', sea);
    const satVeil = mod.buildOceanVeilFeature('satellite', sea);

    expect(indiaVeil.features.length).toBeGreaterThanOrEqual(1);
    expect(basinVeil.features).toHaveLength(0);
    expect(satVeil.features).toHaveLength(0);
  });

  test('T1-F3-05: buildBasinBoundaryGeoJson & buildEra5WireframeGeoJson (33 lat + 37 lon = 70 lines)', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');

    const basin = mod.buildBasinBoundaryGeoJson();
    expect(basin.type).toBe('FeatureCollection');
    expect(basin.features.length).toBeGreaterThanOrEqual(1);

    const wireframe = mod.buildEra5WireframeGeoJson();
    expect(wireframe.type).toBe('FeatureCollection');
    expect(wireframe.features.length).toBe(70);
    for (const feat of wireframe.features) {
      expect(feat.geometry.type).toBe('LineString');
    }
  });
});
