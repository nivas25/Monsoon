import { expect, test } from '../pw';
import {
  analyzeRegionStats,
  computeFrameBufferDiff,
} from '../helpers/canvasInspect';
import {
  getChannelButton,
  getExaggerationSlider,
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
  setRangeSliderValue,
  waitForMapReady,
} from '../helpers/hudLocators';

test.describe('Tier 2 — F6/F7/F8 Browser Boundary & Corner Cases', () => {
  test('T2-F6-01: Wind particles remain stable under heavy zoom-in', async ({ page }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))) {
      await getWindToggle(page).click();
    }
    const zoomIn = getZoomInButton(page);
    for (let i = 0; i < 6; i++) {
      await zoomIn.click();
      await page.waitForTimeout(120);
    }
    await page.waitForTimeout(400);
    expect(errors).toEqual([]);
    expect(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled)).toBe(true);
  });

  test('T2-F6-02: Wind particles remain stable under extreme 65deg pitch tilt', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))) {
      await getWindToggle(page).click();
    }
    await setRangeSliderValue(getPitchSlider(page), 65);
    await page.waitForTimeout(500);

    expect(errors).toEqual([]);
    expect(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled)).toBe(true);
  });

  test('T2-F6-03: 10 rapid Wind toggle clicks leave windEnabled consistent with zero errors', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    const initial = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.windEnabled ?? false,
    );
    const windBtn = getWindToggle(page);
    for (let i = 0; i < 10; i++) {
      await windBtn.click();
    }
    await page.waitForTimeout(200);
    const final = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.windEnabled ?? false,
    );
    expect(final).toBe(initial);
    expect(errors).toEqual([]);
  });

  test('T2-F6-04: Responsive viewport resizes (1440x900 -> 1280x800 -> 1024x768 -> 1440x900) preserve map & wind overlay', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    for (const vp of [
      { width: 1440, height: 900 },
      { width: 1280, height: 800 },
      { width: 1024, height: 768 },
      { width: 1440, height: 900 },
    ]) {
      await page.setViewportSize(vp);
      await page.waitForTimeout(250);
      const box = await getMapCanvas(page).boundingBox();
      expect(box).not.toBeNull();
      expect((box!.width * box!.height) / (vp.width * vp.height)).toBeGreaterThanOrEqual(
        0.9,
      );
    }
    expect(errors).toEqual([]);
  });

  test('T2-F6-05: Wind particles adapt cleanly across all 4 flyTo presets', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))) {
      await getWindToggle(page).click();
    }

    for (const preset of [
      'himalayas',
      'western_ghats',
      'bay_of_bengal',
      'all_india',
    ] as const) {
      await getPresetButton(page, preset).click();
      await page.waitForTimeout(450);
    }

    expect(errors).toEqual([]);
    expect(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.mapCreateCount)).toBe(1);
  });

  test('T2-F7-01: Zoom bounds exercise 4.5 <-> 9.5 transitions and clamp within [3.8, 10.5]', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    const zoomIn = getZoomInButton(page);
    const zoomOut = getZoomOutButton(page);
    const initialShot = await page.screenshot({ type: 'png' });

    for (let i = 0; i < 8; i++) {
      await zoomIn.click();
      await page.waitForTimeout(100);
    }
    await page.waitForTimeout(450);
    const zoomedInShot = await page.screenshot({ type: 'png' });
    const inDiff = computeFrameBufferDiff(initialShot, zoomedInShot);
    expect(inDiff.changedRatio).toBeGreaterThan(0.02);
    expect(analyzeRegionStats(zoomedInShot).nonBlank).toBe(true);

    const highZoom = await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.zoom);
    if (typeof highZoom === 'number') {
      expect(highZoom).toBeLessThanOrEqual(10.51);
      expect(highZoom).toBeGreaterThanOrEqual(4.5);
    }

    // Push past maxZoom and verify clean clamp, then zoom back out toward minZoom
    for (let i = 0; i < 4; i++) {
      await zoomIn.click();
      await page.waitForTimeout(80);
    }
    for (let i = 0; i < 14; i++) {
      await zoomOut.click();
      await page.waitForTimeout(100);
    }
    await page.waitForTimeout(450);
    const zoomedOutShot = await page.screenshot({ type: 'png' });
    const outDiff = computeFrameBufferDiff(zoomedInShot, zoomedOutShot);
    expect(outDiff.changedRatio).toBeGreaterThan(0.02);
    expect(analyzeRegionStats(zoomedOutShot).nonBlank).toBe(true);

    const lowZoom = await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.zoom);
    if (typeof lowZoom === 'number') {
      expect(lowZoom).toBeGreaterThanOrEqual(3.79);
    }
    expect(errors).toEqual([]);
  });

  test('T2-F7-02: maxBounds [[56,0],[110,43]] prevents panning completely outside monsoon region', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    for (let i = 0; i < 4; i++) {
      await page.mouse.move(720, 450);
      await page.mouse.down();
      await page.mouse.move(100, 450, { steps: 10 });
      await page.mouse.up();
      await page.waitForTimeout(150);
    }

    await page.mouse.move(720, 450);
    await page.waitForTimeout(250);
    const shot = await page.screenshot({ type: 'png' });
    expect(analyzeRegionStats(shot).nonBlank).toBe(true);
    const cursor = await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.lastCursor);
    if (cursor) {
      expect(cursor.lon).toBeGreaterThanOrEqual(56);
      expect(cursor.lon).toBeLessThanOrEqual(110);
      expect(cursor.lat).toBeGreaterThanOrEqual(0);
      expect(cursor.lat).toBeLessThanOrEqual(43);
    }
    expect(errors).toEqual([]);
  });

  test('T2-F7-03: Pitch slider and 2D/3D toggle exercise 0deg <-> 65deg bounds cleanly', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    const slider = getPitchSlider(page);
    await setRangeSliderValue(slider, 0);
    await page.waitForTimeout(450);
    expect(Number(await slider.inputValue())).toBeCloseTo(0, 1);
    const pitch0Shot = await page.screenshot({ type: 'png' });

    await setRangeSliderValue(slider, 65);
    await page.waitForTimeout(450);
    expect(Number(await slider.inputValue())).toBeCloseTo(65, 1);
    const pitch65Shot = await page.screenshot({ type: 'png' });

    const pitchDiff = computeFrameBufferDiff(pitch0Shot, pitch65Shot);
    expect(pitchDiff.changedRatio).toBeGreaterThan(0.02);
    expect(analyzeRegionStats(pitch65Shot).nonBlank).toBe(true);

    await getToggle2D3DButton(page).click();
    await page.waitForTimeout(450);
    const toggleAShot = await page.screenshot({ type: 'png' });
    await getToggle2D3DButton(page).click();
    await page.waitForTimeout(450);
    const toggleBShot = await page.screenshot({ type: 'png' });

    const toggleDiff = computeFrameBufferDiff(toggleAShot, toggleBShot);
    expect(toggleDiff.changedRatio).toBeGreaterThan(0.02);
    expect(errors).toEqual([]);
  });

  test('T2-F7-04: Terrain exaggeration slider exercises 1.0x <-> 3.5x bounds cleanly', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    // Frame high-relief Himalayas at 62deg pitch so 1.0x vs 3.5x extrusion is visually distinct
    await getPresetButton(page, 'himalayas').click();
    await page.waitForTimeout(1400);

    const slider = getExaggerationSlider(page);
    await setRangeSliderValue(slider, 1.0);
    await page.waitForTimeout(400);
    expect(Number(await slider.inputValue())).toBeCloseTo(1.0, 1);
    const exaggLowShot = await page.screenshot({ type: 'png' });

    await setRangeSliderValue(slider, 3.5);
    await page.waitForTimeout(400);
    expect(Number(await slider.inputValue())).toBeCloseTo(3.5, 1);
    const exaggHighShot = await page.screenshot({ type: 'png' });

    const exaggDiff = computeFrameBufferDiff(exaggLowShot, exaggHighShot);
    expect(exaggDiff.changedRatio).toBeGreaterThan(0.005);
    expect(analyzeRegionStats(exaggHighShot).nonBlank).toBe(true);

    await setRangeSliderValue(slider, 2.6);
    await page.waitForTimeout(250);
    expect(Number(await slider.inputValue())).toBeCloseTo(2.6, 1);
    expect(errors).toEqual([]);
  });

  test('T2-F7-05: North-Up Reset restores India framing and reload re-initializes cleanly', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    const initialShot = await page.screenshot({ type: 'png' });
    await getPresetButton(page, 'himalayas').click();
    await page.waitForTimeout(1400);
    const himalayasShot = await page.screenshot({ type: 'png' });
    expect(computeFrameBufferDiff(initialShot, himalayasShot).changedRatio).toBeGreaterThan(
      0.05,
    );

    await getResetNorthButton(page).click();
    await page.waitForTimeout(1500);
    const resetShot = await page.screenshot({ type: 'png' });
    expect(computeFrameBufferDiff(himalayasShot, resetShot).changedRatio).toBeGreaterThan(
      0.05,
    );
    expect(analyzeRegionStats(resetShot).nonBlank).toBe(true);

    await page.reload({ waitUntil: 'load' });
    await waitForMapReady(page);
    const metrics = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
    expect(metrics?.mapCreateCount).toBe(1);
    expect(errors).toEqual([]);
  });

  test('T2-F7-06: Scroll-wheel rapid zoom bursts update smoothly with zero WebGL errors', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    const beforeWheelShot = await page.screenshot({ type: 'png' });
    await page.mouse.move(720, 450);
    for (let i = 0; i < 6; i++) {
      await page.mouse.wheel(0, -240);
      await page.waitForTimeout(80);
    }
    await page.waitForTimeout(500);
    const afterWheelInShot = await page.screenshot({ type: 'png' });
    expect(
      computeFrameBufferDiff(beforeWheelShot, afterWheelInShot).changedRatio,
    ).toBeGreaterThan(0.02);

    for (let i = 0; i < 6; i++) {
      await page.mouse.wheel(0, 240);
      await page.waitForTimeout(80);
    }
    await page.waitForTimeout(500);
    const afterWheelOutShot = await page.screenshot({ type: 'png' });
    expect(
      computeFrameBufferDiff(afterWheelInShot, afterWheelOutShot).changedRatio,
    ).toBeGreaterThan(0.02);
    expect(errors).toEqual([]);
  });

  test('T2-F8-01: Rapid hover sweeps across India & Monsoon Basin update telemetry without NaN', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    const points = [
      [560, 260],
      [680, 340],
      [760, 440],
      [820, 560],
      [640, 620],
    ];
    for (const [x, y] of points) {
      await page.mouse.move(x, y, { steps: 4 });
      await page.waitForTimeout(80);
    }
    const pillText = await getTelemetryPill(page).innerText();
    expect(pillText).not.toMatch(/NaN|undefined/i);
    expect(pillText).toMatch(/\[\s*\d+\s*,\s*\d+\s*\]/);
  });

  test('T2-F8-02: Extreme/OOB mouse positions never display NaN or undefined in HUD telemetry', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    for (const [x, y] of [
      [2, 2],
      [1435, 895],
      [15, 885],
      [1420, 15],
    ]) {
      await page.mouse.move(x, y);
      await page.waitForTimeout(80);
    }
    const pillText = await getTelemetryPill(page).innerText();
    expect(pillText).not.toMatch(/NaN|undefined/i);
  });

  test('T2-F8-03: Opacity slider extremes (0.0 <-> 1.0) update cleanly without runtime errors', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    await getChannelButton(page, 'tp').click();
    await page.waitForTimeout(300);
    const opacity = getOpacitySlider(page);
    await setRangeSliderValue(opacity, 0);
    await page.waitForTimeout(300);
    expect(Number(await opacity.inputValue())).toBeCloseTo(0, 2);
    const opacity0Shot = await page.screenshot({ type: 'png' });

    await setRangeSliderValue(opacity, 1);
    await page.waitForTimeout(300);
    expect(Number(await opacity.inputValue())).toBeCloseTo(1, 2);
    const opacity1Shot = await page.screenshot({ type: 'png' });

    const diff = computeFrameBufferDiff(opacity0Shot, opacity1Shot);
    expect(diff.changedRatio).toBeGreaterThan(0.02);

    await setRangeSliderValue(opacity, 0.78);
    await page.waitForTimeout(200);
    expect(Number(await opacity.inputValue())).toBeCloseTo(0.78, 2);

    expect(errors).toEqual([]);
  });

  test('T2-F8-04: Rapid channel switching and 5x mask cycling leave metrics accurate', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    for (const ch of ['tp', 't2m', 'tcwv', 'delta_shock', 'terrain', 'tp'] as const) {
      await getChannelButton(page, ch).click();
    }
    for (let i = 0; i < 5; i++) {
      await getMaskButton(page, 'india').click();
      await getMaskButton(page, 'basin').click();
      await getMaskButton(page, 'satellite').click();
    }
    await page.waitForTimeout(200);

    const metrics = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
    expect(metrics?.activeChannel).toBe('tp');
    expect(metrics?.activeMask).toBe('satellite');
    expect(errors).toEqual([]);
  });

  test('T2-F8-05: Rapid 6x 32x36 wireframe toggles update wireframeVisible accurately', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    const start = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.wireframeVisible ?? false,
    );
    const btn = getWireframeToggle(page);
    for (let i = 0; i < 6; i++) {
      await btn.click();
    }
    await page.waitForTimeout(200);
    const end = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.wireframeVisible ?? false,
    );
    expect(end).toBe(start);
    expect(errors).toEqual([]);
  });
});
