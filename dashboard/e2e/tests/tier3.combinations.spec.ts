import type { GridColorEngineModule, SyntheticMonsoonModule } from '../contracts';
import { expect, test } from '../pw';
import {
  analyzeRegionStats,
  computeFrameBufferDiff,
} from '../helpers/canvasInspect';
import { importDashboardModule } from '../helpers/dynamicImport';
import {
  getCameraDock,
  getChannelButton,
  getExaggerationSlider,
  getLayerSwitcher,
  getMapCanvas,
  getMaskButton,
  getOpacitySlider,
  getPitchSlider,
  getPresetButton,
  getResetNorthButton,
  getTelemetryPill,
  getToggle2D3DButton,
  getWindToggle,
  getWireframeToggle,
  getZoomInButton,
  getZoomOutButton,
  rectIntersectionArea,
  setRangeSliderValue,
  waitForMapReady,
} from '../helpers/hudLocators';

test.describe('Tier 3 — Cross-Feature Combinations & Imperative Zero-Rerender', () => {
  test('T3-01: Master Zero-Re-render Invariant across full interactive session', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    // 1. Hover sweeps
    for (const [x, y] of [
      [580, 320],
      [720, 450],
      [840, 560],
    ]) {
      await page.mouse.move(x, y, { steps: 4 });
    }
    // 2. Zoom in/out
    await getZoomInButton(page).click();
    await getZoomInButton(page).click();
    await getZoomOutButton(page).click();
    // 3. Pitch 0 <-> 65 & Exaggeration 1.0 <-> 3.5
    await setRangeSliderValue(getPitchSlider(page), 0);
    await setRangeSliderValue(getPitchSlider(page), 65);
    await setRangeSliderValue(getExaggerationSlider(page), 1.0);
    await setRangeSliderValue(getExaggerationSlider(page), 3.5);
    // 4. All 4 presets
    for (const preset of [
      'himalayas',
      'western_ghats',
      'bay_of_bengal',
      'all_india',
    ] as const) {
      await getPresetButton(page, preset).click();
      await page.waitForTimeout(180);
    }
    // 5. All channels, opacity, wind, wireframe, masks
    for (const ch of ['tp', 't2m', 'tcwv', 'delta_shock', 'terrain'] as const) {
      await getChannelButton(page, ch).click();
    }
    await setRangeSliderValue(getOpacitySlider(page), 0.65);
    await getWindToggle(page).click();
    await getWireframeToggle(page).click();
    await getMaskButton(page, 'basin').click();
    await getMaskButton(page, 'satellite').click();
    await getMaskButton(page, 'india').click();
    await page.waitForTimeout(250);

    const metrics = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
    expect(metrics).toBeDefined();
    expect(metrics!.mapCreateCount).toBe(1);
    expect(metrics!.mapComponentRenderCount).toBe(1);
    expect(pageErrors).toEqual([]);
  });

  test('T3-02: Channel x Opacity x Hover Telemetry updates values and visual draping vs terrain', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await getChannelButton(page, 'terrain').click();
    await page.waitForTimeout(250);
    const terrainShot = await page.screenshot({ type: 'png' });

    await setRangeSliderValue(getOpacitySlider(page), 0.85);
    await page.mouse.move(720, 440);
    await page.waitForTimeout(150);

    const seenTexts: string[] = [];
    for (const ch of ['tp', 't2m', 'tcwv', 'delta_shock'] as const) {
      await getChannelButton(page, ch).click();
      await page.mouse.move(721, 441);
      await page.waitForTimeout(250);
      const active = await page.evaluate(
        () => window.__MONSOON_MAP_METRICS__?.activeChannel,
      );
      expect(active).toBe(ch);
      seenTexts.push(await getTelemetryPill(page).innerText());

      const chShot = await page.screenshot({ type: 'png' });
      const diff = computeFrameBufferDiff(terrainShot, chShot);
      expect(diff.changedPixels).toBeGreaterThan(100);
    }
    expect(new Set(seenTexts).size).toBeGreaterThanOrEqual(2);
  });

  test('T3-03: Mask Mode x Wireframe x Terrain switches cleanly without layer conflicts', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.wireframeVisible))) {
      await getWireframeToggle(page).click();
    }
    for (const mode of ['india', 'basin', 'satellite', 'india'] as const) {
      await getMaskButton(page, mode).click();
      await page.waitForTimeout(200);
      const m = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
      expect(m?.activeMask).toBe(mode);
      expect(m?.wireframeVisible).toBe(true);
    }
    expect(errors).toEqual([]);
  });

  test('T3-04: Weather (tp) x Wind ON x 60deg 3D Pitch renders cleanly', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    await getChannelButton(page, 'tp').click();
    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))) {
      await getWindToggle(page).click();
    }
    await setRangeSliderValue(getPitchSlider(page), 60);
    await page.waitForTimeout(500);

    const shot = await page.screenshot({ type: 'png' });
    expect(analyzeRegionStats(shot).nonBlank).toBe(true);
    expect(errors).toEqual([]);
  });

  test('T3-05: flyTo Presets x Exaggeration (3.5x Himalayas -> 2.6x Western Ghats) preserves mapCreateCount === 1', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await getPresetButton(page, 'himalayas').click();
    await setRangeSliderValue(getExaggerationSlider(page), 3.5);
    await page.waitForTimeout(450);

    await getPresetButton(page, 'western_ghats').click();
    await setRangeSliderValue(getExaggerationSlider(page), 2.6);
    await page.waitForTimeout(450);

    const metrics = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
    expect(metrics?.mapCreateCount).toBe(1);
    expect(metrics?.mapComponentRenderCount).toBe(1);
  });

  test('T3-06: msl pressure channel activation via HUD pill or gridColorEngine contract', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    const terrainShot = await page.screenshot({ type: 'png' });
    const mslBtn = getChannelButton(page, 'msl');
    if ((await mslBtn.count()) > 0 && (await mslBtn.isVisible())) {
      await mslBtn.click();
      await page.waitForTimeout(350);
      const active = await page.evaluate(
        () => window.__MONSOON_MAP_METRICS__?.activeChannel,
      );
      expect(active).toBe('msl');
      const mslShot = await page.screenshot({ type: 'png' });
      const diff = computeFrameBufferDiff(terrainShot, mslShot);
      expect(diff.changedPixels).toBeGreaterThan(50);
    } else {
      // Per R4 bullet 3, bottom switcher may expose 5 core pills without msl;
      // verify msl via gridColorEngine + syntheticMonsoon directly.
      const engine = await importDashboardModule<GridColorEngineModule>(
        'src/engine/gridColorEngine.ts',
      );
      const synthetic = await importDashboardModule<SyntheticMonsoonModule>(
        'src/engine/syntheticMonsoon.ts',
      );
      const mslGrid = synthetic.getSyntheticChannelGrid('msl');
      expect(mslGrid.length).toBe(32);
      expect(mslGrid[0].length).toBe(36);

      let min = Infinity;
      let max = -Infinity;
      let sum = 0;
      for (const row of mslGrid) {
        for (const v of row) {
          if (v < min) min = v;
          if (v > max) max = v;
          sum += v;
        }
      }
      expect(max - min).toBeGreaterThan(0);

      const outRgba = new Uint8ClampedArray(engine.CANVAS_WIDTH * engine.CANVAS_HEIGHT * 4);
      engine.renderGridToBuffer(mslGrid, 'msl', outRgba);
      let nonZeroAlphaCount = 0;
      for (let i = 3; i < outRgba.length; i += 4) {
        if (outRgba[i] > 0) nonZeroAlphaCount++;
      }
      expect(nonZeroAlphaCount).toBeGreaterThan(100);

      const mean = sum / (32 * 36);
      const neutralVal =
        mean > 50_000 ? 101325 : mean >= 500 && mean <= 2000 ? 1013.25 : 0;
      const neutralGrid = Array.from({ length: 32 }, () =>
        Array.from({ length: 36 }, () => neutralVal),
      );
      engine.renderGridToBuffer(neutralGrid, 'msl', outRgba);
      let maxNeutralAlpha = 0;
      for (let i = 3; i < outRgba.length; i += 4) {
        if (outRgba[i] > maxNeutralAlpha) maxNeutralAlpha = outRgba[i];
      }
      expect(maxNeutralAlpha).toBe(0);
    }
    expect(errors).toEqual([]);
  });

  test('T3-07: Rapid interrupted flyTo (Himalayas -> immediate Bay of Bengal) with Wind ON', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))) {
      await getWindToggle(page).click();
    }
    await getPresetButton(page, 'himalayas').click();
    await page.waitForTimeout(60);
    await getPresetButton(page, 'bay_of_bengal').click();
    await page.waitForTimeout(600);

    expect(errors).toEqual([]);
    expect(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.mapCreateCount)).toBe(1);
  });

  test('T3-08: Offline Blocked-Tile x Mask Mode cycling keeps fallback visible', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, (route) =>
      route.abort('failed'),
    );

    await page.goto('/');
    await waitForMapReady(page);

    for (const mode of ['india', 'basin', 'satellite', 'india'] as const) {
      await getMaskButton(page, mode).click();
      await page.waitForTimeout(200);
    }

    const shot = await page.screenshot({ type: 'png' });
    expect(analyzeRegionStats(shot).nonBlank).toBe(true);
    expect(pageErrors).toEqual([]);
  });

  test('T3-09: Wireframe x Cursor Telemetry alignment across West->East and South->North sweeps', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await getMaskButton(page, 'basin').click();
    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.wireframeVisible))) {
      await getWireframeToggle(page).click();
    }
    await setRangeSliderValue(getPitchSlider(page), 0);
    await page.waitForTimeout(300);

    const lonIndices: number[] = [];
    for (const x of [520, 650, 780, 900]) {
      await page.mouse.move(x, 450);
      await page.waitForTimeout(80);
      const idx = await page.evaluate(
        () => window.__MONSOON_MAP_METRICS__?.lastCursor?.lonIdx,
      );
      if (typeof idx === 'number') lonIndices.push(idx);
    }
    expect(lonIndices.length).toBeGreaterThanOrEqual(3);
    expect(lonIndices[lonIndices.length - 1]).toBeGreaterThan(lonIndices[0]);

    const latIndices: number[] = [];
    for (const y of [620, 520, 420, 320]) {
      await page.mouse.move(720, y);
      await page.waitForTimeout(80);
      const idx = await page.evaluate(
        () => window.__MONSOON_MAP_METRICS__?.lastCursor?.latIdx,
      );
      if (typeof idx === 'number') latIndices.push(idx);
    }
    expect(latIndices.length).toBeGreaterThanOrEqual(3);
    expect(latIndices[latIndices.length - 1]).toBeGreaterThan(latIndices[0]);
  });

  test('T3-10: 2D (0deg) <-> 3D (48deg) toggle with Weather (tcwv) and Wind active', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    await getChannelButton(page, 'tcwv').click();
    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))) {
      await getWindToggle(page).click();
    }

    await getToggle2D3DButton(page).click();
    await page.waitForTimeout(300);
    await getToggle2D3DButton(page).click();
    await page.waitForTimeout(300);

    const metrics = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
    expect(metrics?.activeChannel).toBe('tcwv');
    expect(metrics?.windEnabled).toBe(true);
    expect(errors).toEqual([]);
  });

  test('T3-11: Channel persistence across pan/tilt and North-Up Reset', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await getChannelButton(page, 'tcwv').click();
    await getPresetButton(page, 'western_ghats').click();
    await page.waitForTimeout(350);
    await getResetNorthButton(page).click();
    await page.waitForTimeout(450);

    const active = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.activeChannel,
    );
    expect(active).toBe('tcwv');
  });

  test('T3-12: Mid-session viewport resize preserves >90% map, <10% HUD, 0 overlap, mapCreateCount===1', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    for (const vp of [
      { width: 1280, height: 800 },
      { width: 1440, height: 900 },
    ]) {
      await page.setViewportSize(vp);
      await page.waitForTimeout(250);

      const canvasBox = await getMapCanvas(page).boundingBox();
      const pillBox = await getTelemetryPill(page).boundingBox();
      const dockBox = await getCameraDock(page).boundingBox();
      const swBox = await getLayerSwitcher(page).boundingBox();

      expect(canvasBox).not.toBeNull();
      expect(pillBox).not.toBeNull();
      expect(dockBox).not.toBeNull();
      expect(swBox).not.toBeNull();

      expect((canvasBox!.width * canvasBox!.height) / (vp.width * vp.height)).toBeGreaterThanOrEqual(0.9);
      const hudArea =
        pillBox!.width * pillBox!.height +
        dockBox!.width * dockBox!.height +
        swBox!.width * swBox!.height;
      expect(hudArea / (vp.width * vp.height)).toBeLessThan(0.1);

      expect(rectIntersectionArea(pillBox!, dockBox!)).toBe(0);
      expect(rectIntersectionArea(pillBox!, swBox!)).toBe(0);
      expect(rectIntersectionArea(dockBox!, swBox!)).toBe(0);
    }

    const metrics = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
    expect(metrics?.mapCreateCount).toBe(1);
    expect(metrics?.mapComponentRenderCount).toBe(1);
  });
});
