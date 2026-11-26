import { expect, test } from '../pw';
import { analyzeRegionStats } from '../helpers/canvasInspect';
import {
  getMapCanvas,
  getMaskButton,
  getPresetButton,
  waitForMapReady,
} from '../helpers/hudLocators';

test.describe('Tier 2 — F9 Offline & Partial-Failure Corner Cases', () => {
  test('T2-F9-01: Esri-only blocked + AWS online yields zero pageerror and visible fallback', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route(/arcgisonline\.com/, (route) => route.abort('failed'));

    await page.goto('/');
    await waitForMapReady(page);
    await page.waitForTimeout(900);

    const shot = await page.screenshot({ type: 'png' });
    expect(analyzeRegionStats(shot).nonBlank).toBe(true);
    expect(pageErrors).toEqual([]);
  });

  test('T2-F9-02: AWS-only blocked + Esri online yields zero pageerror and non-blank map', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route(/s3\.amazonaws\.com/, (route) => route.abort('failed'));

    await page.goto('/');
    await waitForMapReady(page);
    await page.waitForTimeout(900);

    const shot = await page.screenshot({ type: 'png' });
    expect(analyzeRegionStats(shot).nonBlank).toBe(true);
    expect(pageErrors).toEqual([]);
  });

  test('T2-F9-03: 4000ms throttled tile requests still render immediate non-blank India outline (< 3000ms)', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, async (route) => {
      await new Promise((r) => setTimeout(r, 4000));
      await route.abort('timedout').catch(() => {});
    });

    const t0 = Date.now();
    await page.goto('/');
    await getMapCanvas(page).waitFor({ state: 'visible', timeout: 25_000 });
    await page.waitForFunction(
      () => Boolean(window.__MONSOON_MAP_METRICS__ && window.__MONSOON_MAP_METRICS__.mapCreateCount >= 1),
      undefined,
      { timeout: 25_000 },
    );
    const elapsed = Date.now() - t0;
    expect(elapsed).toBeLessThan(3000);

    await page.waitForTimeout(1500);
    const shot = await page.screenshot({ type: 'png' });
    const stats = analyzeRegionStats(shot);
    expect(stats.nonBlank).toBe(true);
    expect(pageErrors).toEqual([]);
  });

  test('T2-F9-04: HTTP 503 tile error responses cause zero unhandled rejections or UI freeze', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, (route) =>
      route.fulfill({ status: 503, body: 'Service Unavailable' }),
    );

    await page.goto('/');
    await waitForMapReady(page);
    await getMaskButton(page, 'basin').click();
    await getMaskButton(page, 'india').click();

    expect(pageErrors).toEqual([]);
  });

  test('T2-F9-05: Offline blocked-tile mode + flyTo presets & mask switching yield zero errors', async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on('pageerror', (e) => pageErrors.push(e.message));
    await page.route(/arcgisonline\.com|s3\.amazonaws\.com/, (route) =>
      route.abort('failed'),
    );

    await page.goto('/');
    await waitForMapReady(page);

    await getPresetButton(page, 'himalayas').click();
    await page.waitForTimeout(300);
    await getPresetButton(page, 'western_ghats').click();
    await page.waitForTimeout(300);
    await getMaskButton(page, 'satellite').click();
    await getMaskButton(page, 'india').click();

    const metrics = await page.evaluate(() => window.__MONSOON_MAP_METRICS__);
    expect(metrics?.mapCreateCount).toBe(1);
    expect(pageErrors).toEqual([]);
  });
});
