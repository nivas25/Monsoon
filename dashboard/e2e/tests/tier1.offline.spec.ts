import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '../pw';
import { analyzeRegionStats } from '../helpers/canvasInspect';
import { DASHBOARD_DIR } from '../helpers/dynamicImport';
import {
  getChannelButton,
  getMaskButton,
  getWireframeToggle,
  waitForMapReady,
} from '../helpers/hudLocators';

test.describe('Tier 1 — F9 Procedural Offline / Weak Wi-Fi Safety Net', () => {
  test('T1-F9-01: Blocking Esri + AWS tiles via page.route yields zero pageerror', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, (route) =>
      route.abort('failed'),
    );

    await page.goto('/');
    await waitForMapReady(page);
    await page.waitForTimeout(1000);

    expect(pageErrors).toEqual([]);
  });

  test('T1-F9-02: Blocked-tile map canvas shows non-blank RGB and luminance variance', async ({
    page,
  }) => {
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, (route) =>
      route.abort('failed'),
    );

    await page.goto('/');
    await waitForMapReady(page);
    await page.waitForTimeout(1000);

    const shot = await page.screenshot({ type: 'png' });
    const stats = analyzeRegionStats(shot, {
      x0Frac: 0.2,
      y0Frac: 0.15,
      x1Frac: 0.8,
      y1Frac: 0.82,
    });
    expect(stats.nonBlank).toBe(true);
    expect(stats.distinctRgbBuckets).toBeGreaterThan(15);
    expect(stats.lumStdDev).toBeGreaterThan(3.5);
  });

  test('T1-F9-03: Procedural fallback renders India outline and 32x36 grid immediately under blocked tiles', async ({
    page,
  }) => {
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, (route) =>
      route.abort('failed'),
    );

    await page.goto('/');
    await waitForMapReady(page);

    const wireframeOn = await page.evaluate(
      () => window.__MONSOON_MAP_METRICS__?.wireframeVisible ?? false,
    );
    if (!wireframeOn) {
      await getWireframeToggle(page).click();
      await page.waitForTimeout(300);
    }

    const shot = await page.screenshot({ type: 'png' });
    const stats = analyzeRegionStats(shot, {
      x0Frac: 0.15,
      y0Frac: 0.12,
      x1Frac: 0.85,
      y1Frac: 0.85,
    });
    expect(stats.cyanLikePixels).toBeGreaterThan(15);
  });

  test('T1-F9-04: offlineFallback.ts exists and provides procedural resilience without unhandled rejections', async ({
    page,
  }) => {
    const fallbackPath = path.join(DASHBOARD_DIR, 'src', 'engine', 'offlineFallback.ts');
    expect(fs.existsSync(fallbackPath)).toBe(true);

    const unhandled: string[] = [];
    page.on('pageerror', (e) => unhandled.push(e.message));
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, (route) =>
      route.abort('internetdisconnected'),
    );

    await page.goto('/');
    await waitForMapReady(page);
    expect(unhandled).toEqual([]);
  });

  test('T1-F9-05: HUD controls and synthetic weather overlays remain interactive while offline', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, (route) =>
      route.abort('failed'),
    );

    await page.goto('/');
    await waitForMapReady(page);

    await getChannelButton(page, 'tp').click();
    await getMaskButton(page, 'basin').click();

    const metrics = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
    expect(metrics?.activeChannel).toBe('tp');
    expect(metrics?.activeMask).toBe('basin');
    expect(pageErrors).toEqual([]);
  });
});
