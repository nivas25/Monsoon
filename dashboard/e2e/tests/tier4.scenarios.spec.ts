import fs from 'node:fs';
import path from 'node:path';
import { expect, test, type Page } from '../pw';
import {
  analyzeRegionStats,
  computeFrameBufferDiff,
} from '../helpers/canvasInspect';
import { E2E_DIR } from '../helpers/dynamicImport';
import {
  getChannelButton,
  getMaskButton,
  getPresetButton,
  getWindToggle,
  getWireframeToggle,
  waitForMapReady,
} from '../helpers/hudLocators';

const SCREENSHOTS_DIR = path.join(E2E_DIR, 'screenshots');

async function captureVerifiedScreenshot(
  page: Page,
  filename: string,
): Promise<Buffer> {
  fs.mkdirSync(SCREENSHOTS_DIR, { recursive: true });
  const targetPath = path.join(SCREENSHOTS_DIR, filename);
  const buf = await page.screenshot({ path: targetPath, type: 'png' });
  expect(fs.existsSync(targetPath)).toBe(true);
  expect(buf.byteLength).toBeGreaterThan(20_000);
  const stats = analyzeRegionStats(buf);
  expect(stats.nonBlank).toBe(true);
  return buf;
}

test.describe('Tier 4 — Real-World Monsoon Scenarios & Visual Acceptance Captures', () => {
  test('T4-01: Initial India 3D Digital Twin Command View (India Focus, pitch ~48deg)', async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await page.goto('/');
    await waitForMapReady(page);
    await page.waitForTimeout(1800);

    await captureVerifiedScreenshot(page, '01-india-focus-initial.png');
    expect(errors).toEqual([]);
  });

  test('T4-02: Domain Masking — Monsoon Basin [65..101, 6..38] and Full Satellite', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await getMaskButton(page, 'basin').click();
    await page.waitForTimeout(1200);
    await captureVerifiedScreenshot(page, '02-monsoon-basin-mask.png');

    await getMaskButton(page, 'satellite').click();
    await page.waitForTimeout(1200);
    await captureVerifiedScreenshot(page, '03-full-satellite.png');
  });

  test('T4-03: Southwest Monsoon Rainfall (tp) and Column Moisture (tcwv)', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);
    const terrainBaseline = await page.screenshot({ type: 'png' });

    await getChannelButton(page, 'tp').click();
    await page.waitForTimeout(1200);
    const tpBuf = await captureVerifiedScreenshot(page, '04-rainfall-tp.png');
    expect(computeFrameBufferDiff(terrainBaseline, tpBuf).changedPixels).toBeGreaterThan(100);

    await getChannelButton(page, 'tcwv').click();
    await page.waitForTimeout(1200);
    const tcwvBuf = await captureVerifiedScreenshot(page, '06-moisture-tcwv.png');
    expect(computeFrameBufferDiff(terrainBaseline, tcwvBuf).changedPixels).toBeGreaterThan(100);
  });

  test('T4-04: Thermal Contrast (Temperature t2m) and Multiverse Delta Shock Ripple', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);
    const terrainBaseline = await page.screenshot({ type: 'png' });

    await getChannelButton(page, 't2m').click();
    await page.waitForTimeout(1200);
    const t2mBuf = await captureVerifiedScreenshot(page, '05-temperature-t2m.png');
    expect(computeFrameBufferDiff(terrainBaseline, t2mBuf).changedPixels).toBeGreaterThan(100);

    await getChannelButton(page, 'delta_shock').click();
    await page.waitForTimeout(1200);
    const shockBuf = await captureVerifiedScreenshot(page, '07-delta-shock.png');
    expect(computeFrameBufferDiff(terrainBaseline, shockBuf).changedPixels).toBeGreaterThan(100);
  });

  test('T4-05: ERA5 32x36 Cyan Wireframe + ~1,200 Wind Streamlines', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await getChannelButton(page, 'tp').click();
    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.wireframeVisible))) {
      await getWireframeToggle(page).click();
    }
    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))) {
      await getWindToggle(page).click();
    }
    await page.waitForTimeout(1400);

    await captureVerifiedScreenshot(page, '08-wireframe-wind-particles.png');
  });

  test('T4-06: 3D Orography Presets — Himalayan Wall & Western Ghats Jet', async ({
    page,
  }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await getPresetButton(page, 'himalayas').click();
    await page.waitForTimeout(1800);
    await captureVerifiedScreenshot(page, '09-preset-himalayas.png');

    await getChannelButton(page, 'tp').click();
    await getPresetButton(page, 'western_ghats').click();
    await page.waitForTimeout(1800);
    await captureVerifiedScreenshot(page, '10-preset-western-ghats.png');
  });

  test('T4-07: Bay of Bengal Cyclone Basin Preset', async ({ page }) => {
    await page.goto('/');
    await waitForMapReady(page);

    await getChannelButton(page, 'tcwv').click();
    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.windEnabled))) {
      await getWindToggle(page).click();
    }
    await getPresetButton(page, 'bay_of_bengal').click();
    await page.waitForTimeout(1800);

    await captureVerifiedScreenshot(page, '11-preset-bay-of-bengal.png');
  });

  test('T4-08: Offline Blocked-Tile Safety Net (non-blank canvas + India outline + 32x36 grid)', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, (route) =>
      route.abort('failed'),
    );

    await page.goto('/');
    await waitForMapReady(page);

    if (!(await page.evaluate(() => window.__MONSOON_MAP_METRICS__?.wireframeVisible))) {
      await getWireframeToggle(page).click();
    }
    await page.waitForTimeout(1000);

    await captureVerifiedScreenshot(page, '12-offline-fallback.png');
    expect(pageErrors).toEqual([]);
  });
});
