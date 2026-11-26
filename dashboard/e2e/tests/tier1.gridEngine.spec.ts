import type {
  GridColorEngineModule,
  SyntheticMonsoonModule,
  WeatherChannelId,
} from '../contracts';
import { expect, test } from '../pw';
import { importDashboardModule } from '../helpers/dynamicImport';

function constantGrid(val: number): number[][] {
  return Array.from({ length: 32 }, () => Array.from({ length: 36 }, () => val));
}

function rowBandAlpha(
  rgba: Uint8ClampedArray,
  width: number,
  yStart: number,
  yEnd: number,
): { meanAlpha: number; maxAlpha: number } {
  let sum = 0;
  let max = 0;
  let n = 0;
  for (let y = yStart; y <= yEnd; y++) {
    for (let x = 0; x < width; x++) {
      const a = rgba[(y * width + x) * 4 + 3];
      sum += a;
      if (a > max) max = a;
      n++;
    }
  }
  return { meanAlpha: sum / n, maxAlpha: max };
}

function maxAlpha(rgba: Uint8ClampedArray): number {
  let m = 0;
  for (let i = 3; i < rgba.length; i += 4) {
    if (rgba[i] > m) m = rgba[i];
  }
  return m;
}

test.describe('Tier 1 — F5 32x36 Grid Color Engine & WeatherCanvasLayer', () => {
  test('T1-F5-01: CANVAS_WIDTH===360, CANVAS_HEIGHT===320, WEATHER_COORDINATES matches [65,38]..[65,6]', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    expect(engine.CANVAS_WIDTH).toBe(360);
    expect(engine.CANVAS_HEIGHT).toBe(320);
    expect(engine.WEATHER_COORDINATES).toEqual([
      [65.0, 38.0],
      [101.0, 38.0],
      [101.0, 6.0],
      [65.0, 6.0],
    ]);
  });

  test('T1-F5-02: Timing check: 100 iters renderGridToBuffer median < 1.5 ms and p95 < 1.5 ms', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const synthetic = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const outRgba = new Uint8ClampedArray(engine.CANVAS_WIDTH * engine.CANVAS_HEIGHT * 4);
    const channels: Array<Exclude<WeatherChannelId, 'terrain'>> = [
      'tp',
      't2m',
      'tcwv',
      'delta_shock',
    ];

    for (const ch of channels) {
      const grid = synthetic.getSyntheticChannelGrid(ch);
      for (let i = 0; i < 25; i++) engine.renderGridToBuffer(grid, ch, outRgba);

      const times: number[] = [];
      for (let i = 0; i < 100; i++) {
        const t0 = performance.now();
        engine.renderGridToBuffer(grid, ch, outRgba);
        times.push(performance.now() - t0);
      }
      times.sort((a, b) => a - b);
      const medianMs = times[Math.floor(times.length * 0.5)];
      const p95Ms = times[Math.floor(times.length * 0.95)];
      expect(medianMs).toBeLessThan(1.5);
      expect(p95Ms).toBeLessThan(1.5);
    }
  });

  test('T1-F5-03: Y-axis flip proof: row 0 (6.5N) -> canvas bottom y=310..319; row 31 (37.5N) -> top y=0..9', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const outRgba = new Uint8ClampedArray(360 * 320 * 4);

    const southHot = constantGrid(0);
    southHot[0].fill(50);
    engine.renderGridToBuffer(southHot, 'tp', outRgba);
    const sBottom = rowBandAlpha(outRgba, 360, 310, 319);
    const sTop = rowBandAlpha(outRgba, 360, 0, 9);
    expect(sBottom.meanAlpha).toBeGreaterThan(100);
    expect(sTop.maxAlpha).toBe(0);

    const northHot = constantGrid(0);
    northHot[31].fill(50);
    engine.renderGridToBuffer(northHot, 'tp', outRgba);
    const nTop = rowBandAlpha(outRgba, 360, 0, 9);
    const nBottom = rowBandAlpha(outRgba, 360, 310, 319);
    expect(nTop.meanAlpha).toBeGreaterThan(100);
    expect(nBottom.maxAlpha).toBe(0);
  });

  test('T1-F5-04: alpha === 0 on zero/neutral inputs across channels', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const synthetic = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const outRgba = new Uint8ClampedArray(360 * 320 * 4);

    engine.renderGridToBuffer(constantGrid(50), 'terrain', outRgba);
    expect(maxAlpha(outRgba)).toBe(0);

    engine.renderGridToBuffer(constantGrid(0), 'tp', outRgba);
    expect(maxAlpha(outRgba)).toBe(0);

    engine.renderGridToBuffer(constantGrid(0), 'tcwv', outRgba);
    expect(maxAlpha(outRgba)).toBe(0);
    engine.renderGridToBuffer(constantGrid(5), 'tcwv', outRgba);
    expect(maxAlpha(outRgba)).toBe(0);

    const mslGrid = synthetic.getSyntheticChannelGrid('msl');
    let mslSum = 0;
    let mslCount = 0;
    for (const row of mslGrid) {
      for (const val of row) {
        mslSum += val;
        mslCount++;
      }
    }
    const mslMean = mslCount > 0 ? mslSum / mslCount : 0;
    const neutralMsl =
      mslMean > 50_000 ? 101325 : mslMean >= 500 && mslMean <= 2000 ? 1013.25 : 0;
    engine.renderGridToBuffer(constantGrid(neutralMsl), 'msl', outRgba);
    expect(maxAlpha(outRgba)).toBe(0);

    engine.renderGridToBuffer(constantGrid(0), 'delta_shock', outRgba);
    expect(maxAlpha(outRgba)).toBe(0);
  });

  test('T1-F5-05: Bilinear upsampling produces smooth multi-step alpha ramps in both X and Y', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const outRgba = new Uint8ClampedArray(360 * 320 * 4);

    // Horizontal (longitude) step: j >= 18 -> 50, else 0
    const hStepGrid = Array.from({ length: 32 }, () =>
      Array.from({ length: 36 }, (_, j) => (j >= 18 ? 50 : 0)),
    );
    engine.renderGridToBuffer(hStepGrid, 'tp', outRgba);

    const hAlphas: number[] = [];
    for (let x = 170; x <= 190; x++) {
      hAlphas.push(outRgba[(160 * 360 + x) * 4 + 3]);
    }
    expect(new Set(hAlphas).size).toBeGreaterThan(2);
    expect(hAlphas[0]).toBeLessThan(hAlphas[hAlphas.length - 1]);

    // Vertical (latitude) step: i >= 16 (north) -> 50, i < 16 (south) -> 0
    const vStepGrid = Array.from({ length: 32 }, (_, i) =>
      Array.from({ length: 36 }, () => (i >= 16 ? 50 : 0)),
    );
    engine.renderGridToBuffer(vStepGrid, 'tp', outRgba);

    const vAlphas: number[] = [];
    for (let y = 135; y <= 185; y++) {
      vAlphas.push(outRgba[(y * 360 + 180) * 4 + 3]);
    }
    expect(new Set(vAlphas).size).toBeGreaterThan(2);
    expect(vAlphas[0]).toBeGreaterThan(vAlphas[vAlphas.length - 1]);
  });

  test('T1-F5-06: sampleWeatherGridAt returns exact {latIdx, lonIdx, value} inside [65..101, 6..38] and null outside', async () => {
    const engine = await importDashboardModule<GridColorEngineModule>(
      'src/engine/gridColorEngine.ts',
    );
    const synthetic = await importDashboardModule<SyntheticMonsoonModule>(
      'src/engine/syntheticMonsoon.ts',
    );
    const tp = synthetic.getSyntheticChannelGrid('tp');

    const sw = engine.sampleWeatherGridAt(tp, 6.5, 65.5);
    expect(sw).not.toBeNull();
    expect(sw!.latIdx).toBe(0);
    expect(sw!.lonIdx).toBe(0);
    expect(sw!.value).toBeCloseTo(tp[0][0], 5);

    const ne = engine.sampleWeatherGridAt(tp, 37.5, 100.5);
    expect(ne).not.toBeNull();
    expect(ne!.latIdx).toBe(31);
    expect(ne!.lonIdx).toBe(35);
    expect(ne!.value).toBeCloseTo(tp[31][35], 5);

    const mid = engine.sampleWeatherGridAt(tp, 19.0, 73.0);
    expect(mid).not.toBeNull();
    expect(mid!.latIdx).toBeGreaterThanOrEqual(11);
    expect(mid!.latIdx).toBeLessThanOrEqual(14);
    expect(mid!.lonIdx).toBeGreaterThanOrEqual(6);
    expect(mid!.lonIdx).toBeLessThanOrEqual(9);

    expect(engine.sampleWeatherGridAt(tp, 5.9, 80.0)).toBeNull();
    expect(engine.sampleWeatherGridAt(tp, 38.1, 80.0)).toBeNull();
    expect(engine.sampleWeatherGridAt(tp, 20.0, 64.9)).toBeNull();
    expect(engine.sampleWeatherGridAt(tp, 20.0, 101.1)).toBeNull();
    expect(engine.sampleWeatherGridAt(tp, Number.NaN, 80.0)).toBeNull();
  });
});
