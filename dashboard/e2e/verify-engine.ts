import path from 'node:path';
import type {
  GridColorEngineModule,
  SyntheticMonsoonModule,
  WeatherChannelId,
} from './contracts';
import { importDashboardModule } from './helpers/dynamicImport';

function makeConstantGrid(val: number): number[][] {
  return Array.from({ length: 32 }, () => Array.from({ length: 36 }, () => val));
}

function bandAlphaStats(
  rgba: Uint8ClampedArray,
  width: number,
  yStart: number,
  yEnd: number,
): { meanAlpha: number; maxAlpha: number } {
  let sum = 0;
  let count = 0;
  let maxAlpha = 0;
  for (let y = yStart; y <= yEnd; y++) {
    for (let x = 0; x < width; x++) {
      const a = rgba[(y * width + x) * 4 + 3];
      sum += a;
      if (a > maxAlpha) maxAlpha = a;
      count++;
    }
  }
  return { meanAlpha: count > 0 ? sum / count : 0, maxAlpha };
}

function maxAlpha(rgba: Uint8ClampedArray): number {
  let max = 0;
  for (let i = 3; i < rgba.length; i += 4) {
    if (rgba[i] > max) max = rgba[i];
  }
  return max;
}

async function main(): Promise<void> {
  const engine = await importDashboardModule<GridColorEngineModule>(
    'src/engine/gridColorEngine.ts',
  );
  const synthetic = await importDashboardModule<SyntheticMonsoonModule>(
    'src/engine/syntheticMonsoon.ts',
  );

  const width = engine.CANVAS_WIDTH;
  const height = engine.CANVAS_HEIGHT;
  if (width !== 360 || height !== 320) {
    throw new Error(`Expected 360x320 canvas, got ${width}x${height}`);
  }

  const outRgba = new Uint8ClampedArray(width * height * 4);
  const channels: Array<Exclude<WeatherChannelId, 'terrain'>> = [
    'tp',
    't2m',
    'tcwv',
    'delta_shock',
  ];

  // 1. Timing benchmark (warmup 25 + 100 iterations)
  for (const ch of channels) {
    const grid = synthetic.getSyntheticChannelGrid(ch);
    for (let i = 0; i < 25; i++) {
      engine.renderGridToBuffer(grid, ch, outRgba);
    }
    const timings: number[] = [];
    for (let i = 0; i < 100; i++) {
      const t0 = performance.now();
      engine.renderGridToBuffer(grid, ch, outRgba);
      timings.push(performance.now() - t0);
    }
    timings.sort((a, b) => a - b);
    const medianMs = timings[Math.floor(timings.length * 0.5)];
    const p95Ms = timings[Math.floor(timings.length * 0.95)];
    console.log(
      `[Timing:${ch}] median=${medianMs.toFixed(4)}ms p95=${p95Ms.toFixed(4)}ms`,
    );
    if (medianMs >= 1.5 || p95Ms >= 1.5) {
      throw new Error(
        `Performance budget exceeded for ${ch}: median=${medianMs.toFixed(4)}ms, p95=${p95Ms.toFixed(4)}ms (limit < 1.5ms)`,
      );
    }
  }

  // 2. North-South Y-axis flip verification
  const southHot = makeConstantGrid(0);
  southHot[0].fill(50); // lat index 0 = 6.5°N -> bottom of canvas (y=310..319)
  engine.renderGridToBuffer(southHot, 'tp', outRgba);
  const southBottom = bandAlphaStats(outRgba, width, 310, 319);
  const southTop = bandAlphaStats(outRgba, width, 0, 9);
  if (southBottom.meanAlpha <= 100 || southTop.maxAlpha !== 0) {
    throw new Error(
      `Y-flip South check failed: bottom.meanAlpha=${southBottom.meanAlpha}, top.maxAlpha=${southTop.maxAlpha}`,
    );
  }

  const northHot = makeConstantGrid(0);
  northHot[31].fill(50); // lat index 31 = 37.5°N -> top of canvas (y=0..9)
  engine.renderGridToBuffer(northHot, 'tp', outRgba);
  const northTop = bandAlphaStats(outRgba, width, 0, 9);
  const northBottom = bandAlphaStats(outRgba, width, 310, 319);
  if (northTop.meanAlpha <= 100 || northBottom.maxAlpha !== 0) {
    throw new Error(
      `Y-flip North check failed: top.meanAlpha=${northTop.meanAlpha}, bottom.maxAlpha=${northBottom.maxAlpha}`,
    );
  }
  console.log('[Y-Flip PASS] idx 0 (6.5°N) -> bottom; idx 31 (37.5°N) -> top.');

  // 3. Neutral alpha === 0 checks
  engine.renderGridToBuffer(makeConstantGrid(50), 'terrain', outRgba);
  if (maxAlpha(outRgba) !== 0) {
    throw new Error(`terrain channel must yield alpha=0, got ${maxAlpha(outRgba)}`);
  }
  engine.renderGridToBuffer(makeConstantGrid(0), 'tp', outRgba);
  if (maxAlpha(outRgba) !== 0) {
    throw new Error(`tp=0 must yield alpha=0, got ${maxAlpha(outRgba)}`);
  }
  engine.renderGridToBuffer(makeConstantGrid(5), 'tcwv', outRgba);
  if (maxAlpha(outRgba) !== 0) {
    throw new Error(`tcwv=5 must yield alpha=0, got ${maxAlpha(outRgba)}`);
  }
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
  engine.renderGridToBuffer(makeConstantGrid(neutralMsl), 'msl', outRgba);
  const mslAlpha = maxAlpha(outRgba);
  if (mslAlpha !== 0) {
    throw new Error(
      `Neutral msl (${neutralMsl} for mean=${mslMean.toFixed(2)}) must yield alpha=0, got ${mslAlpha}`,
    );
  }
  engine.renderGridToBuffer(makeConstantGrid(0), 'delta_shock', outRgba);
  if (maxAlpha(outRgba) !== 0) {
    throw new Error(`delta_shock=0 must yield alpha=0, got ${maxAlpha(outRgba)}`);
  }
  console.log('[Neutral Alpha PASS] alpha=0 verified for neutral/zero fields.');

  // 4. Bilinear smoothness check (both horizontal X and vertical Y transitions)
  const hStepGrid = Array.from({ length: 32 }, () =>
    Array.from({ length: 36 }, (_, j) => (j >= 18 ? 50 : 0)),
  );
  engine.renderGridToBuffer(hStepGrid, 'tp', outRgba);
  const rampAlphas: number[] = [];
  for (let x = 170; x <= 190; x++) {
    rampAlphas.push(outRgba[(160 * width + x) * 4 + 3]);
  }
  const distinctSteps = new Set(rampAlphas).size;
  if (distinctSteps <= 2) {
    throw new Error(
      `Expected smooth horizontal bilinear transition (>2 distinct alpha levels), got ${distinctSteps}: ${rampAlphas.join(',')}`,
    );
  }

  const vStepGrid = Array.from({ length: 32 }, (_, i) =>
    Array.from({ length: 36 }, () => (i >= 16 ? 50 : 0)),
  );
  engine.renderGridToBuffer(vStepGrid, 'tp', outRgba);
  const vRampAlphas: number[] = [];
  for (let y = 135; y <= 185; y++) {
    vRampAlphas.push(outRgba[(y * width + 180) * 4 + 3]);
  }
  const distinctVSteps = new Set(vRampAlphas).size;
  if (distinctVSteps <= 2 || vRampAlphas[0] <= vRampAlphas[vRampAlphas.length - 1]) {
    throw new Error(
      `Expected smooth vertical bilinear transition (>2 distinct alpha levels, north>south), got ${distinctVSteps}: ${vRampAlphas.join(',')}`,
    );
  }
  console.log(
    `[Bilinear PASS] horizontal=${distinctSteps} & vertical=${distinctVSteps} distinct alpha levels.`,
  );

  // 5. sampleWeatherGridAt checks
  const tpGrid = synthetic.getSyntheticChannelGrid('tp');
  const sCorner0 = engine.sampleWeatherGridAt(tpGrid, 6.5, 65.5);
  const sCorner1 = engine.sampleWeatherGridAt(tpGrid, 37.5, 100.5);
  const sOob = engine.sampleWeatherGridAt(tpGrid, 5.9, 80.0);
  if (!sCorner0 || sCorner0.latIdx !== 0 || sCorner0.lonIdx !== 0) {
    throw new Error(`sampleWeatherGridAt(6.5, 65.5) failed: ${JSON.stringify(sCorner0)}`);
  }
  if (!sCorner1 || sCorner1.latIdx !== 31 || sCorner1.lonIdx !== 35) {
    throw new Error(`sampleWeatherGridAt(37.5, 100.5) failed: ${JSON.stringify(sCorner1)}`);
  }
  if (sOob !== null) {
    throw new Error(`sampleWeatherGridAt(5.9, 80.0) expected null, got ${JSON.stringify(sOob)}`);
  }
  console.log('[Sampler PASS] sampleWeatherGridAt boundary & OOB checks passed.');
}

const invoked = process.argv[1] ? path.resolve(process.argv[1]) : '';
if (invoked.endsWith('verify-engine.ts')) {
  main().catch((err) => {
    console.error('[verify-engine FAIL]', err);
    process.exit(1);
  });
}
