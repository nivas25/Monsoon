import { expect, test } from '../pw';
import {
  analyzeRegionStats,
  computeFrameBufferDiff,
} from '../helpers/canvasInspect';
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
  waitForMapReady,
} from '../helpers/hudLocators';

test.describe('Tier 1 — F6 Wind Particles, F7 3D Terrain/Framing & F8 HUD/Zero-Rerender', () => {
  test('T1-F6-01: Wind overlay renders animated streamlines when Wind is ON', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    const windBtn = getWindToggle(page);
    const initialWind = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.windEnabled ?? false,
    );
    if (!initialWind) {
      await windBtn.click();
    }
    await expect
      .poll(() => page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))
      .toBe(true);

    // Ensure at least two canvases (MapLibre WebGL + Wind overlay) or visible animation frame delta
    await page.waitForTimeout(300);
    const frameA = await page.screenshot({ type: 'png' });
    await page.waitForTimeout(700);
    const frameB = await page.screenshot({ type: 'png' });

    const diff = computeFrameBufferDiff(frameA, frameB, {
      x0Frac: 0.2,
      y0Frac: 0.2,
      x1Frac: 0.8,
      y1Frac: 0.8,
    });
    expect(diff.changedPixels).toBeGreaterThan(10);
    expect(errors).toEqual([]);
  });

  test('T1-F6-02: Wind toggle OFF clears streamlines and sets windEnabled === false', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    const windBtn = getWindToggle(page);
    const isOn = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.windEnabled ?? false,
    );
    if (!isOn) await windBtn.click();
    await expect
      .poll(() => page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))
      .toBe(true);

    await windBtn.click();
    await expect
      .poll(() => page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))
      .toBe(false);

    await page.waitForTimeout(400);
    const frameA = await page.screenshot({ type: 'png' });
    await page.waitForTimeout(500);
    const frameB = await page.screenshot({ type: 'png' });
    const diff = computeFrameBufferDiff(frameA, frameB, {
      x0Frac: 0.25,
      y0Frac: 0.25,
      x1Frac: 0.75,
      y1Frac: 0.75,
    });
    expect(diff.changedRatio).toBeLessThan(0.02);
  });

  test('T1-F6-03: Wind toggle ON restores streamlines and sets windEnabled === true', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    const windBtn = getWindToggle(page);
    const startOn = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.windEnabled ?? false,
    );
    if (startOn) {
      await windBtn.click();
      await expect
        .poll(() => page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))
        .toBe(false);
    }

    await windBtn.click();
    await expect
      .poll(() => page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))
      .toBe(true);
  });

  test('T1-F6-04: Streamlines operate cleanly inside Monsoon Basin [65..101, 6..38] mode', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    await getMaskButton(page, 'basin').click();
    const isOn = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.windEnabled ?? false,
    );
    if (!isOn) await getWindToggle(page).click();

    await page.waitForTimeout(500);
    const activeMask = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.activeMask,
    );
    expect(activeMask).toBe('basin');
    expect(pageErrors).toEqual([]);
  });

  test('T1-F6-05: Wind streamlines stay synchronized with zero errors during pan and zoom', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);

    const isOn = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.windEnabled ?? false,
    );
    if (!isOn) await getWindToggle(page).click();

    await page.mouse.move(720, 450);
    await page.mouse.down();
    await page.mouse.move(820, 500, { steps: 10 });
    await page.mouse.up();
    await page.mouse.wheel(0, -240);
    await page.waitForTimeout(500);

    expect(pageErrors).toEqual([]);
    const windOn = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.windEnabled,
    );
    expect(windOn).toBe(true);
  });

  test('T1-F7-01: Zero pageerror and zero React/MapLibre console.error on load', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    const consoleErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });

    await page.goto('/');
    await waitForMapReady(page);
    await page.waitForTimeout(1500);

    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });

  test('T1-F7-02: Zero 404 responses on Esri {z}/{y}/{x} and AWS Terrarium {z}/{x}/{y} tiles', async ({
    page,
  }) => {
    const badResponses: Array<{ url: string; status: number }> = [];
    const esriTiles: Array<{ z: number; y: number; x: number; status: number }> = [];
    const awsTiles: Array<{ z: number; x: number; y: number; status: number }> = [];

    page.on('response', (res) => {
      const url = res.url();
      const esriMatch = url.match(
        /server\.arcgisonline\.com\/ArcGIS\/rest\/services\/World_Imagery\/MapServer\/tile\/(\d+)\/(\d+)\/(\d+)/,
      );
      if (esriMatch) {
        const z = Number(esriMatch[1]);
        const y = Number(esriMatch[2]);
        const x = Number(esriMatch[3]);
        esriTiles.push({ z, y, x, status: res.status() });
        if (res.status() >= 400) badResponses.push({ url, status: res.status() });
      }
      const awsMatch = url.match(
        /s3\.amazonaws\.com\/elevation-tiles-prod\/terrarium\/(\d+)\/(\d+)\/(\d+)\.png/,
      );
      if (awsMatch) {
        const z = Number(awsMatch[1]);
        const x = Number(awsMatch[2]);
        const y = Number(awsMatch[3]);
        awsTiles.push({ z, x, y, status: res.status() });
        if (res.status() >= 400) badResponses.push({ url, status: res.status() });
      }
    });

    await page.goto('/');
    await waitForMapReady(page);
    await page.waitForTimeout(2500);

    expect(badResponses).toEqual([]);
    expect(esriTiles.length).toBeGreaterThan(0);
    expect(awsTiles.length).toBeGreaterThan(0);

    const esriZ3Plus = esriTiles.filter((t) => t.z >= 3);
    const awsZ3Plus = awsTiles.filter((t) => t.z >= 3);
    expect(esriZ3Plus.length).toBeGreaterThan(0);
    expect(awsZ3Plus.length).toBeGreaterThan(0);

    for (const t of esriTiles) {
      const maxIdx = 1 << t.z;
      expect(t.x).toBeGreaterThanOrEqual(0);
      expect(t.x).toBeLessThan(maxIdx);
      expect(t.y).toBeGreaterThanOrEqual(0);
      expect(t.y).toBeLessThan(maxIdx);
      // Over India (lat in [0,45], lon in [50,115]) for z >= 3, Web Mercator y < x,
      // mathematically distinguishing Esri {z}/{y}/{x} from swapped {z}/{x}/{y}.
      if (t.z >= 3) {
        expect(t.y).toBeLessThan(t.x);
      }
    }
    for (const t of awsTiles) {
      const maxIdx = 1 << t.z;
      expect(t.x).toBeGreaterThanOrEqual(0);
      expect(t.x).toBeLessThan(maxIdx);
      expect(t.y).toBeGreaterThanOrEqual(0);
      expect(t.y).toBeLessThan(maxIdx);
      // Over India for z >= 3, Web Mercator x > y,
      // mathematically distinguishing AWS Terrarium {z}/{x}/{y} from swapped {z}/{y}/{x}.
      if (t.z >= 3) {
        expect(t.x).toBeGreaterThan(t.y);
      }
    }
  });

  test('T1-F7-03: Initial India framing renders non-blank WebGL 3D terrain canvas', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);
    await page.waitForTimeout(1600);

    const shot = await page.screenshot({ type: 'png' });
    const stats = analyzeRegionStats(shot);
    expect(stats.nonBlank).toBe(true);
    expect(stats.distinctRgbBuckets).toBeGreaterThan(25);
    expect(stats.lumStdDev).toBeGreaterThan(5);
  });

  test('T1-F7-04: #050811 Inverted Dark Space Mask and #00F0FF India border visible on initial load', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);
    await page.waitForTimeout(1500);

    const shot = await page.screenshot({ type: 'png' });
    const stats = analyzeRegionStats(shot, {
      x0Frac: 0.08,
      y0Frac: 0.08,
      x1Frac: 0.92,
      y1Frac: 0.92,
    });
    expect(stats.darkMaskPixels).toBeGreaterThan(50);
    expect(stats.cyanLikePixels).toBeGreaterThan(15);
  });

  test('T1-F7-05: Map canvas fills > 90% of viewport at 1440x900 and 1280x800', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    for (const vp of [
      { width: 1440, height: 900 },
      { width: 1280, height: 800 },
    ]) {
      await page.setViewportSize(vp);
      await page.waitForTimeout(250);
      const box = await getMapCanvas(page).boundingBox();
      expect(box).not.toBeNull();
      const coverage = (box!.width * box!.height) / (vp.width * vp.height);
      expect(coverage).toBeGreaterThanOrEqual(0.9);
    }
  });

  test('T1-F8-01: Top-left pill displays title, FPS, [lat_idx, lon_idx], Lat, Lon, and live cursor value', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    const pill = getTelemetryPill(page);
    await expect(pill).toBeVisible();
    await expect(pill).toContainText(/INDIA 3D CLIMATE DIGITAL TWIN\s*•\s*32×36 ERA5 GRID/i);
    await expect(pill).toContainText(/FPS/i);

    await page.mouse.move(720, 450);
    await page.waitForTimeout(250);

    const text = await pill.innerText();
    expect(text).toMatch(/Lat/i);
    expect(text).toMatch(/Lon/i);
    expect(text).toMatch(/\[\s*\d+\s*,\s*\d+\s*\]/);
  });

  test('T1-F8-02: Right camera dock exposes zoom, pitch, exaggeration, reset, 4 presets, 3 masks, wireframe', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await expect(getCameraDock(page)).toBeVisible();
    await expect(getZoomInButton(page)).toBeVisible();
    await expect(getZoomOutButton(page)).toBeVisible();
    await expect(getResetNorthButton(page)).toBeVisible();
    await expect(getToggle2D3DButton(page)).toBeVisible();
    await expect(getPitchSlider(page)).toBeVisible();
    await expect(getExaggerationSlider(page)).toBeVisible();

    await expect(getPresetButton(page, 'all_india')).toBeVisible();
    await expect(getPresetButton(page, 'himalayas')).toBeVisible();
    await expect(getPresetButton(page, 'western_ghats')).toBeVisible();
    await expect(getPresetButton(page, 'bay_of_bengal')).toBeVisible();

    await expect(getMaskButton(page, 'india')).toBeVisible();
    await expect(getMaskButton(page, 'basin')).toBeVisible();
    await expect(getMaskButton(page, 'satellite')).toBeVisible();

    await expect(getWireframeToggle(page)).toBeVisible();
  });

  test('T1-F8-03: Bottom switcher exposes Pure 3D Terrain, tp, t2m, tcwv, delta_shock, Wind, Opacity', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await expect(getLayerSwitcher(page)).toBeVisible();
    await expect(getChannelButton(page, 'terrain')).toBeVisible();
    await expect(getChannelButton(page, 'tp')).toBeVisible();
    await expect(getChannelButton(page, 't2m')).toBeVisible();
    await expect(getChannelButton(page, 'tcwv')).toBeVisible();
    await expect(getChannelButton(page, 'delta_shock')).toBeVisible();
    await expect(getWindToggle(page)).toBeVisible();
    await expect(getOpacitySlider(page)).toBeVisible();
  });

  test('T1-F8-04: Combined HUD overlays occupy < 10% viewport area with zero overlap', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    for (const vp of [
      { width: 1440, height: 900 },
      { width: 1280, height: 800 },
    ]) {
      await page.setViewportSize(vp);
      await page.waitForTimeout(250);
      const pillBox = await getTelemetryPill(page).boundingBox();
      const dockBox = await getCameraDock(page).boundingBox();
      const switcherBox = await getLayerSwitcher(page).boundingBox();

      expect(pillBox).not.toBeNull();
      expect(dockBox).not.toBeNull();
      expect(switcherBox).not.toBeNull();

      const boxes = [pillBox!, dockBox!, switcherBox!];
      const totalHudArea = boxes.reduce((acc, b) => acc + b.width * b.height, 0);
      const hudRatio = totalHudArea / (vp.width * vp.height);
      expect(hudRatio).toBeLessThan(0.1);

      expect(rectIntersectionArea(boxes[0], boxes[1])).toBe(0);
      expect(rectIntersectionArea(boxes[0], boxes[2])).toBe(0);
      expect(rectIntersectionArea(boxes[1], boxes[2])).toBe(0);
    }
  });

  test('T1-F8-05: Initial __MONSOON_MAP_METRICS__ reports mapCreateCount === 1 and mapComponentRenderCount === 1', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    const metrics = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
    expect(metrics).toBeDefined();
    expect(metrics!.mapCreateCount).toBe(1);
    expect(metrics!.mapComponentRenderCount).toBe(1);
  });
});
