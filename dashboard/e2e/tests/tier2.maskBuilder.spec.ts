import fs from 'node:fs';
import path from 'node:path';
import type { GeoJsonFeatureCollection, MaskBuilderModule } from '../contracts';
import { expect, test } from '../pw';
import { DASHBOARD_DIR, importDashboardModule } from '../helpers/dynamicImport';

test.describe('Tier 2 — F3 Mask Builder Degenerate & Edge Cases', () => {
  test('T2-F3-01: validateRingWinding handles <3 vertices, collinear zero-area, CW, and CCW rings', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');

    expect(mod.validateRingWinding([])).toBe(0);
    expect(mod.validateRingWinding([[0, 0], [1, 1]])).toBe(0);
    expect(
      mod.validateRingWinding([
        [0, 0],
        [1, 0],
        [2, 0],
        [0, 0],
      ]),
    ).toBe(0);

    const ccw = [
      [0, 0],
      [10, 0],
      [10, 10],
      [0, 10],
      [0, 0],
    ];
    const cw = [...ccw].reverse();
    expect(mod.validateRingWinding(ccw)).toBeGreaterThan(0);
    expect(mod.validateRingWinding(cw)).toBeLessThan(0);
  });

  test('T2-F3-02: buildInvertedMaskFeature handles empty FeatureCollection without throwing', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');
    const emptyFc: GeoJsonFeatureCollection = { type: 'FeatureCollection', features: [] };

    const indiaRes = mod.buildInvertedMaskFeature('india', emptyFc);
    const basinRes = mod.buildInvertedMaskFeature('basin', emptyFc);
    const satRes = mod.buildInvertedMaskFeature('satellite', emptyFc);

    expect(indiaRes.type).toBe('FeatureCollection');
    expect(basinRes.type).toBe('FeatureCollection');
    expect(satRes.features).toHaveLength(0);
  });

  test('T2-F3-03: buildInvertedMaskFeature & buildOceanVeilFeature handle undefined seaGeoJson safely', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');
    const indiaPath = path.join(DASHBOARD_DIR, 'public', 'india_official.geojson');
    const india = JSON.parse(fs.readFileSync(indiaPath, 'utf8')) as GeoJsonFeatureCollection;

    const mask = mod.buildInvertedMaskFeature('india', india, undefined);
    const veil = mod.buildOceanVeilFeature('india', undefined);
    expect(mask.type).toBe('FeatureCollection');
    expect(mask.features.length).toBeGreaterThanOrEqual(1);
    expect(veil.type).toBe('FeatureCollection');
  });

  test('T2-F3-04: buildEra5WireframeGeoJson endpoints span exact [65..101] lon and [6..38] lat grid', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');
    const wf = mod.buildEra5WireframeGeoJson();
    expect(wf.features).toHaveLength(70);

    let minLon = Infinity;
    let maxLon = -Infinity;
    let minLat = Infinity;
    let maxLat = -Infinity;
    for (const f of wf.features) {
      const coords = f.geometry.coordinates as number[][];
      expect(coords.length).toBeGreaterThanOrEqual(2);
      for (const [lon, lat] of coords) {
        if (lon < minLon) minLon = lon;
        if (lon > maxLon) maxLon = lon;
        if (lat < minLat) minLat = lat;
        if (lat > maxLat) maxLat = lat;
      }
    }
    expect(minLon).toBe(65);
    expect(maxLon).toBe(101);
    expect(minLat).toBe(6);
    expect(maxLat).toBe(38);
  });

  test('T2-F3-05: Repeated rapid cycling of india/basin/satellite masks does not mutate input GeoJSON', async () => {
    const mod = await importDashboardModule<MaskBuilderModule>('src/engine/maskBuilder.ts');
    const indiaPath = path.join(DASHBOARD_DIR, 'public', 'india_official.geojson');
    const raw = fs.readFileSync(indiaPath, 'utf8');
    const india = JSON.parse(raw) as GeoJsonFeatureCollection;
    const beforeSnapshot = JSON.stringify(india.features[0]);

    for (let i = 0; i < 5; i++) {
      mod.buildInvertedMaskFeature('india', india);
      mod.buildInvertedMaskFeature('basin', india);
      mod.buildInvertedMaskFeature('satellite', india);
    }

    expect(JSON.stringify(india.features[0])).toBe(beforeSnapshot);
  });
});
