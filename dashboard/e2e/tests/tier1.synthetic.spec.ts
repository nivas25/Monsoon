import type { SyntheticMonsoonModule } from '../contracts';
import { expect, test } from '../pw';
import { importDashboardModule } from '../helpers/dynamicImport';

function assertShape32x36(grid: number[][]): number[] {
  expect(grid).toHaveLength(32);
  const flat: number[] = [];
  for (const row of grid) {
    expect(row).toHaveLength(36);
    for (const val of row) {
      expect(Number.isFinite(val)).toBe(true);
      flat.push(val);
    }
  }
  return flat;
}

test.describe('Tier 1 — F4 Synthetic [32,36] Monsoon Test Tensors', () => {
  test('T1-F4-01: getSyntheticChannelGrid("tp") returns [32][36] finite >= 0 with monsoon peaks', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const tp = mod.getSyntheticChannelGrid('tp');
    const flat = assertShape32x36(tp);

    const minVal = Math.min(...flat);
    const maxVal = Math.max(...flat);
    expect(minVal).toBeGreaterThanOrEqual(0);
    expect(maxVal).toBeGreaterThan(10);
  });

  test('T1-F4-02: getSyntheticChannelGrid("t2m") returns [32][36] finite with thermal contrast', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const t2m = mod.getSyntheticChannelGrid('t2m');
    const flat = assertShape32x36(t2m);

    const minVal = Math.min(...flat);
    const maxVal = Math.max(...flat);
    // Supports either °C (-15..50) or K (255..320)
    const isCelsiusRange = minVal >= -25 && maxVal <= 55;
    const isKelvinRange = minVal >= 245 && maxVal <= 330;
    expect(isCelsiusRange || isKelvinRange).toBe(true);
    expect(maxVal - minVal).toBeGreaterThan(8);
  });

  test('T1-F4-03: getSyntheticChannelGrid("tcwv") returns [32][36] finite >= 0.15 kg/m^2', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const tcwv = mod.getSyntheticChannelGrid('tcwv');
    const flat = assertShape32x36(tcwv);

    expect(Math.min(...flat)).toBeGreaterThanOrEqual(0.15);
    expect(Math.max(...flat)).toBeGreaterThan(30);
  });

  test('T1-F4-04: getSyntheticChannelGrid("msl") & ("delta_shock") return [32][36] finite physical values', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const msl = assertShape32x36(mod.getSyntheticChannelGrid('msl'));
    const mslMin = Math.min(...msl);
    const mslMax = Math.max(...msl);
    const isHpa = mslMin >= 960 && mslMax <= 1045;
    const isPa = mslMin >= 96000 && mslMax <= 104500;
    expect(isHpa || isPa).toBe(true);

    const shock = assertShape32x36(mod.getSyntheticChannelGrid('delta_shock'));
    const shockMin = Math.min(...shock);
    const shockMax = Math.max(...shock);
    expect(shockMin).toBeLessThan(0);
    expect(shockMax).toBeGreaterThan(0);
  });

  test('T1-F4-05: getSyntheticWindFields() returns { u10, v10 } [32][36] with positive SW monsoon jet', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const { u10, v10 } = mod.getSyntheticWindFields();
    const uFlat = assertShape32x36(u10);
    const vFlat = assertShape32x36(v10);

    // Arabian Sea / SW monsoon zone has positive eastward & northward jet components
    const maxSpeed = Math.max(
      ...uFlat.map((u, idx) => Math.hypot(u, vFlat[idx])),
    );
    expect(maxSpeed).toBeGreaterThan(3);
  });
});
