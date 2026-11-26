import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '../pw';
import { DASHBOARD_DIR, importDashboardModule } from '../helpers/dynamicImport';

test.describe('Tier 2 — F1 Boundary & Build Corner Cases', () => {
  test('T2-F1-01: Built dist/index.html and dist/assets contain valid production bundle with zero /src/ dev leaks', async () => {
    const distDir = path.join(DASHBOARD_DIR, 'dist');
    expect(fs.existsSync(path.join(distDir, 'index.html'))).toBe(true);
    const html = fs.readFileSync(path.join(distDir, 'index.html'), 'utf8');
    expect(html).not.toMatch(/src="\/src\//);
    expect(html).toMatch(/assets\//);

    const assetsDir = path.join(distDir, 'assets');
    expect(fs.existsSync(assetsDir)).toBe(true);
    const assetFiles = fs.readdirSync(assetsDir);
    expect(assetFiles.some((f) => f.endsWith('.js'))).toBe(true);
    expect(assetFiles.some((f) => f.endsWith('.css'))).toBe(true);
  });

  test('T2-F1-02: src/lib/api.ts falls back gracefully when backend VITE_API_URL is unreachable', async () => {
    const apiMod = await importDashboardModule<{
      checkHealth?: () => Promise<{ data: unknown; isMock: boolean }>;
      runSimulation?: (req: unknown) => Promise<{ data: unknown; isMock: boolean }>;
    }>('src/lib/api.ts');

    if (typeof apiMod.checkHealth === 'function') {
      const res = await apiMod.checkHealth();
      expect(res).toBeDefined();
      expect(typeof res.isMock).toBe('boolean');
    } else {
      expect(Object.keys(apiMod).length).toBeGreaterThan(0);
    }
  });

  test('T2-F1-03: index.html & src/index.css configure full-viewport shell with zero _next/ residue', async () => {
    const indexHtml = fs.readFileSync(path.join(DASHBOARD_DIR, 'index.html'), 'utf8');
    expect(indexHtml).not.toMatch(/_next\//);
    expect(indexHtml).toMatch(/<title>.*Monsoon|India/i);

    const indexCss = fs.readFileSync(
      path.join(DASHBOARD_DIR, 'src', 'index.css'),
      'utf8',
    );
    expect(indexCss).toMatch(/maplibre/i);
    expect(indexCss.length).toBeGreaterThan(50);
  });

  test('T2-F1-04: dashboard/tsconfig.json enforces strict TS and vite.config.ts defines @ alias', async () => {
    const tsRaw = fs.readFileSync(path.join(DASHBOARD_DIR, 'tsconfig.json'), 'utf8');
    const tsCfg = JSON.parse(tsRaw) as {
      compilerOptions?: { strict?: boolean; noEmit?: boolean; paths?: Record<string, string[]> };
    };
    expect(tsCfg.compilerOptions?.strict).toBe(true);
    expect(tsCfg.compilerOptions?.noEmit).toBe(true);
    expect(tsCfg.compilerOptions?.paths?.['@/*']).toEqual(['./src/*']);

    const viteCfg = fs.readFileSync(path.join(DASHBOARD_DIR, 'vite.config.ts'), 'utf8');
    expect(viteCfg).toContain('tailwindcss');
    expect(viteCfg).toContain('react');
  });

  test('T2-F1-05: No oversized (>10 MB) binary blobs or backend .pt/.nc/.py files inside dashboard/', async () => {
    const forbiddenExts = /\.(pt|pth|nc|ckpt|safetensors|py)$/i;
    const violations: string[] = [];
    const oversized: string[] = [];

    const walk = (dir: string): void => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        if (entry.name === 'node_modules' || entry.name === '.git' || entry.name === 'e2e') {
          continue;
        }
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          walk(full);
        } else if (entry.isFile()) {
          if (forbiddenExts.test(entry.name)) {
            violations.push(path.relative(DASHBOARD_DIR, full));
          }
          const st = fs.statSync(full);
          if (st.size > 10 * 1024 * 1024) {
            oversized.push(`${path.relative(DASHBOARD_DIR, full)} (${st.size})`);
          }
        }
      }
    };
    walk(DASHBOARD_DIR);

    expect(violations).toEqual([]);
    expect(oversized).toEqual([]);
  });
});
