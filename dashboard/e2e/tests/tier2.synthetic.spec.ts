import type { SyntheticMonsoonModule, WeatherChannelId } from '../contracts';
import { expect, test } from '../pw';
import { importDashboardModule } from '../helpers/dynamicImport';

test.describe('Tier 2 — F4 Synthetic Tensor Consistency & Physical Bounds', () => {
  test('T2-F4-01: Repeated getSyntheticChannelGrid calls return consistent finite data without cross-channel corruption', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const channels: Array<Exclude<WeatherChannelId, 'terrain'>> = [
      'tp',
      't2m',
      'tcwv',
      'msl',
      'delta_shock',
    ];

    for (const ch of channels) {
      const a = mod.getSyntheticChannelGrid(ch);
      a[0][0] += 999; // mutate returned matrix
      const b = mod.getSyntheticChannelGrid(ch);
      expect(b[0][0]).not.toBe(a[0][0]);
      expect(Number.isFinite(b[0][0])).toBe(true);
    }
  });

  test('T2-F4-02: tp contains zero negative values across all 1,152 cells', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const tp = mod.getSyntheticChannelGrid('tp');
    let count = 0;
    for (const row of tp) {
      for (const v of row) {
        expect(Number.isFinite(v)).toBe(true);
        expect(v).toBeGreaterThanOrEqual(0);
        count++;
      }
    }
    expect(count).toBe(1152);
  });

  test('T2-F4-03: tcwv >= 0.15 everywhere and t2m stays within physical atmospheric bounds', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const tcwv = mod.getSyntheticChannelGrid('tcwv');
    for (const row of tcwv) {
      for (const v of row) {
        expect(v).toBeGreaterThanOrEqual(0.15);
        expect(v).toBeLessThanOrEqual(100);
      }
    }

    const t2m = mod.getSyntheticChannelGrid('t2m');
    const flatT2m = t2m.flat();
    const minT = Math.min(...flatT2m);
    const maxT = Math.max(...flatT2m);
    const validC = minT >= -30 && maxT <= 55;
    const validK = minT >= 240 && maxT <= 330;
    expect(validC || validK).toBe(true);
  });

  test('T2-F4-04: msl stays within physical sea-level pressure bounds (95000..105000 Pa or 950..1050 hPa)', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const flat = mod.getSyntheticChannelGrid('msl').flat();
    const minP = Math.min(...flat);
    const maxP = Math.max(...flat);
    const validHpa = minP >= 950 && maxP <= 1050;
    const validPa = minP >= 95000 && maxP <= 105000;
    expect(validHpa || validPa).toBe(true);
  });

  test('T2-F4-05: Wind magnitude hypot(u10, v10) stays within [0..50 m/s] with zero NaN', async () => {
    const mod = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const { u10, v10 } = mod.getSyntheticWindFields();
    expect(u10).toHaveLength(32);
    expect(v10).toHaveLength(32);

    for (let i = 0; i < 32; i++) {
      for (let j = 0; j < 36; j++) {
        const mag = Math.hypot(u10[i][j], v10[i][j]);
        expect(Number.isFinite(mag)).toBe(true);
        expect(mag).toBeGreaterThanOrEqual(0);
        expect(mag).toBeLessThanOrEqual(50);
      }
    }
  });
});
