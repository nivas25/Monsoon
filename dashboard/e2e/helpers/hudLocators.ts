import type { FlyToPresetId, MaskMode, WeatherChannelId } from '../contracts';
import type { BoundingBox, Locator, Page } from '../pw';

export function getMapCanvas(page: Page): Locator {
  return page.locator('canvas.maplibregl-canvas').first();
}

export function getTelemetryPill(page: Page): Locator {
  return page
    .getByTestId('hud-telemetry-pill')
    .or(
      page
        .locator('div, section, aside, header')
        .filter({ hasText: /INDIA 3D CLIMATE DIGITAL TWIN\s*•\s*32×36 ERA5 GRID/i })
        .filter({ hasText: /FPS/i })
        .filter({ hasText: /Lat/i })
        .last(),
    )
    .first();
}

export function getCameraDock(page: Page): Locator {
  return page
    .getByTestId('hud-camera-dock')
    .or(
      page
        .locator('div, section, aside, nav')
        .filter({ has: page.getByRole('button', { name: /All India/i }) })
        .filter({ has: page.getByRole('button', { name: /Monsoon Basin/i }) })
        .last(),
    )
    .first();
}

export function getLayerSwitcher(page: Page): Locator {
  return page
    .getByTestId('hud-layer-switcher')
    .or(
      page
        .locator('div, section, footer, nav')
        .filter({ has: page.getByRole('button', { name: /Pure 3D Terrain|Terrain Only/i }) })
        .filter({ has: page.getByRole('button', { name: /Rainfall/i }) })
        .last(),
    )
    .first();
}

export function getChannelButton(page: Page, channel: WeatherChannelId): Locator {
  const patterns: Record<WeatherChannelId, RegExp> = {
    terrain: /Pure 3D Terrain|Terrain Only/i,
    tp: /Rainfall/i,
    t2m: /Temperature/i,
    tcwv: /Moisture/i,
    msl: /Pressure|msl/i,
    delta_shock: /Shock/i,
  };
  return page.getByRole('button', { name: patterns[channel] }).first();
}

export function getMaskButton(page: Page, mode: MaskMode): Locator {
  const patterns: Record<MaskMode, RegExp> = {
    india: /India Only|India Focus/i,
    basin: /Monsoon Basin/i,
    satellite: /Full Satellite/i,
  };
  return page.getByRole('button', { name: patterns[mode] }).first();
}

export function getPresetButton(page: Page, preset: FlyToPresetId): Locator {
  const patterns: Record<FlyToPresetId, RegExp> = {
    all_india: /All India/i,
    himalayas: /Himalayan?/i,
    western_ghats: /Western Ghats|W\.?\s*Ghats/i,
    bay_of_bengal: /Bay of Bengal/i,
  };
  return page.getByRole('button', { name: patterns[preset] }).first();
}

export function getZoomInButton(page: Page): Locator {
  return getCameraDock(page)
    .locator('[data-testid="zoom-in"]')
    .or(getCameraDock(page).getByRole('button', { name: /^\+$|zoom\s*in/i }))
    .first();
}

export function getZoomOutButton(page: Page): Locator {
  return getCameraDock(page)
    .locator('[data-testid="zoom-out"]')
    .or(getCameraDock(page).getByRole('button', { name: /^[-−]$|zoom\s*out/i }))
    .first();
}

export function getResetNorthButton(page: Page): Locator {
  return getCameraDock(page)
    .locator('[data-testid="reset-north"]')
    .or(getCameraDock(page).getByRole('button', { name: /reset|north|compass/i }))
    .first();
}

export function getToggle2D3DButton(page: Page): Locator {
  return getCameraDock(page)
    .locator('[data-testid="toggle-2d-3d"]')
    .or(
      getCameraDock(page).getByRole('button', {
        name: /2d\s*[↔\/\-]?\s*3d|\b2d\b|pitch\s*toggle/i,
      }),
    )
    .first();
}

export function getWireframeToggle(page: Page): Locator {
  return page
    .getByRole('button', { name: /32×36|wireframe/i })
    .or(page.getByRole('switch', { name: /32×36|wireframe/i }))
    .or(page.getByRole('checkbox', { name: /32×36|wireframe/i }))
    .first();
}

export function getWindToggle(page: Page): Locator {
  return page
    .getByRole('button', { name: /Wind/i })
    .or(page.getByRole('switch', { name: /Wind/i }))
    .first();
}

export function getPitchSlider(page: Page): Locator {
  return page
    .getByTestId('pitch-slider')
    .or(page.getByRole('slider', { name: /pitch|tilt/i }))
    .first();
}

export function getExaggerationSlider(page: Page): Locator {
  return page
    .getByTestId('exaggeration-slider')
    .or(page.getByRole('slider', { name: /exaggeration|relief/i }))
    .first();
}

export function getOpacitySlider(page: Page): Locator {
  return page
    .getByTestId('opacity-slider')
    .or(page.getByRole('slider', { name: /opacity/i }))
    .first();
}

export async function setRangeSliderValue(locator: Locator, value: number): Promise<void> {
  await locator.evaluate((el, v) => {
    const input = el as HTMLInputElement;
    const setter = Object.getOwnPropertyDescriptor(
      window.HTMLInputElement.prototype,
      'value',
    )?.set;
    if (setter) {
      setter.call(input, String(v));
    } else {
      input.value = String(v);
    }
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }, value);
}

export function rectIntersectionArea(a: BoundingBox, b: BoundingBox): number {
  const xOverlap = Math.max(0, Math.min(a.x + a.width, b.x + b.width) - Math.max(a.x, b.x));
  const yOverlap = Math.max(0, Math.min(a.y + a.height, b.y + b.height) - Math.max(a.y, b.y));
  return xOverlap * yOverlap;
}

export async function waitForMapReady(page: Page, timeout = 25_000): Promise<void> {
  await getMapCanvas(page).waitFor({ state: 'visible', timeout });
  await page.waitForFunction(
    () => {
      const m = window.__MONSOON_MAP_METRICS__;
      return Boolean(m && m.mapCreateCount >= 1);
    },
    undefined,
    { timeout },
  );
  // Wait >= 1400ms so initial fitBounds(..., { duration: 1200 }) settles cleanly
  await page.waitForTimeout(1500);
}
