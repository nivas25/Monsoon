import type { GridColorEngineModule, SyntheticMonsoonModule } from '../contracts';
import { expect, test } from '../pw';
import { importDashboardModule } from '../helpers/dynamicImport';

function colBandAlpha(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  xStart: number,
  xEnd: number,
): { meanAlpha: number; maxAlpha: number } {
  let sum = 0;
  let max = 0;
  let n = 0;
  for (let y = 0; y < height; y++) {
    for (let x = xStart; x <= xEnd; x++) {
      const a = rgba[(y * width + x) * 4 + 3];
      sum += a;
      if (a > max) max = a;
      n++;
    }
  }
  return { meanAlpha: sum / n, maxAlpha: max };
}

test.describe('Tier 2 — F5 Grid Color Engine Boundary & Robustness', () => {
  test('T2-F5-01: renderGridToBuffer accepts Float32Array(1152) identically to number[32][36]', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const synthetic = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const grid2d = synthetic.getSyntheticChannelGrid('tp');
    const flat = new Float32Array(32 * 36);
    for (let i = 0; i < 32; i++) {
      for (let j = 0; j < 36; j++) {
        flat[i * 36 + j] = grid2d[i][j];
      }
    }

    const outA = new Uint8ClampedArray(360 * 320 * 4);
    const outB = new Uint8ClampedArray(360 * 320 * 4);
    engine.renderGridToBuffer(grid2d, 'tp', outA);
    engine.renderGridToBuffer(flat, 'tp', outB);

    expect(Buffer.from(outA).equals(Buffer.from(outB))).toBe(true);
  });

  test('T2-F5-02: Extreme out-of-range values clamp cleanly without wrap-around', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const out = new Uint8ClampedArray(360 * 320 * 4);

    const negTp = Array.from({ length: 32 }, () => Array.from({ length: 36 }, () => -10));
    engine.renderGridToBuffer(negTp, 'tp', out);
    for (let i = 3; i < out.length; i += 4) expect(out[i]).toBe(0);

    const hugeTp = Array.from({ length: 32 }, () => Array.from({ length: 36 }, () => 500));
    engine.renderGridToBuffer(hugeTp, 'tp', out);
    expect(out[3]).toBeGreaterThan(200);
    expect(out[3]).toBeLessThanOrEqual(255);

    const hugeShock = Array.from({ length: 32 }, () => Array.from({ length: 36 }, () => 100));
    engine.renderGridToBuffer(hugeShock, 'delta_shock', out);
    expect(out[3]).toBeGreaterThan(200);
  });

  test('T2-F5-03: NaN and Infinity cells do not throw or corrupt output buffer', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const out = new Uint8ClampedArray(360 * 320 * 4);
    const dirty = Array.from({ length: 32 }, () => Array.from({ length: 36 }, () => 15));
    dirty[10][10] = Number.NaN;
    dirty[15][20] = Number.POSITIVE_INFINITY;
    dirty[20][5] = Number.NEGATIVE_INFINITY;

    expect(() => engine.renderGridToBuffer(dirty, 'tp', out)).not.toThrow();
    for (let i = 0; i < out.length; i++) {
      expect(Number.isFinite(out[i])).toBe(true);
    }
  });

  test('T2-F5-04: sampleWeatherGridAt exact boundary corners (6.0,65.0), (38.0,101.0), (6.5,65.5), (37.5,100.5)', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const synthetic = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const tp = synthetic.getSyntheticChannelGrid('tp');

    const c1 = engine.sampleWeatherGridAt(tp, 6.0, 65.0);
    const c2 = engine.sampleWeatherGridAt(tp, 38.0, 101.0);
    const c3 = engine.sampleWeatherGridAt(tp, 6.5, 65.5);
    const c4 = engine.sampleWeatherGridAt(tp, 37.5, 100.5);

    expect(c1).not.toBeNull();
    expect(c1!.latIdx).toBe(0);
    expect(c1!.lonIdx).toBe(0);

    expect(c2).not.toBeNull();
    expect(c2!.latIdx).toBe(31);
    expect(c2!.lonIdx).toBe(35);

    expect(c3!.latIdx).toBe(0);
    expect(c3!.lonIdx).toBe(0);
    expect(c4!.latIdx).toBe(31);
    expect(c4!.lonIdx).toBe(35);
  });

  test('T2-F5-05: sampleWeatherGridAt just-outside domain returns null', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const synthetic = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const tp = synthetic.getSyntheticChannelGrid('tp');

    expect(engine.sampleWeatherGridAt(tp, 5.99, 80.0)).toBeNull();
    expect(engine.sampleWeatherGridAt(tp, 38.01, 80.0)).toBeNull();
    expect(engine.sampleWeatherGridAt(tp, 20.0, 64.99)).toBeNull();
    expect(engine.sampleWeatherGridAt(tp, 20.0, 101.01)).toBeNull();
  });

  test('T2-F5-06: X-axis orientation proof: col 0 (65.5E) -> left x=0..9; col 35 (100.5E) -> right x=350..359', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const out = new Uint8ClampedArray(360 * 320 * 4);

    const westHot = Array.from({ length: 32 }, (_, _i) =>
      Array.from({ length: 36 }, (_, j) => (j === 0 ? 50 : 0)),
    );
    engine.renderGridToBuffer(westHot, 'tp', out);
    const westLeft = colBandAlpha(out, 360, 320, 0, 9);
    const westRight = colBandAlpha(out, 360, 320, 350, 359);
    expect(westLeft.meanAlpha).toBeGreaterThan(100);
    expect(westRight.maxAlpha).toBe(0);

    const eastHot = Array.from({ length: 32 }, (_, _i) =>
      Array.from({ length: 36 }, (_, j) => (j === 35 ? 50 : 0)),
    );
    engine.renderGridToBuffer(eastHot, 'tp', out);
    const eastRight = colBandAlpha(out, 360, 320, 350, 359);
    const eastLeft = colBandAlpha(out, 360, 320, 0, 9);
    expect(eastRight.meanAlpha).toBeGreaterThan(100);
    expect(eastLeft.maxAlpha).toBe(0);
  });
});
