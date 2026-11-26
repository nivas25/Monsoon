import fs from 'node:fs';
import path from 'node:path';
import { expect, test } from '../pw';
import { DASHBOARD_DIR } from '../helpers/dynamicImport';
import { verifyWorkspaceBoundary } from '../verify-boundary-geojson';

test.describe('Tier 1 — F1 Workspace Boundary & Vite Setup', () => {
  test('T1-F1-01: Zero files created or modified outside dashboard/ after baseline', async () => {
    const result = verifyWorkspaceBoundary();
    expect(result.checkedCount).toBeGreaterThan(20);
    expect(result.errors).toEqual([]);
  });

  test('T1-F1-02: dashboard/package.json declares Vite, React 19, TS, Tailwind v4, maplibre-gl, lucide-react and zero Next.js', async () => {
    const pkgPath = path.join(DASHBOARD_DIR, 'package.json');
    const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8')) as {
      dependencies?: Record<string, string>;
      devDependencies?: Record<string, string>;
      scripts?: Record<string, string>;
    };
    const deps = { ...(pkg.dependencies ?? {}), ...(pkg.devDependencies ?? {}) };

    expect(deps['react']).toMatch(/19/);
    expect(deps['react-dom']).toMatch(/19/);
    expect(deps['maplibre-gl']).toBeDefined();
    expect(deps['lucide-react']).toBeDefined();
    expect(deps['vite']).toBeDefined();
    expect(deps['typescript']).toBeDefined();
    expect(deps['tailwindcss']).toBeDefined();
    expect(deps['@tailwindcss/vite']).toBeDefined();

    expect(deps['next']).toBeUndefined();
    expect(deps['eslint-config-next']).toBeUndefined();
    expect(pkg.scripts?.build).toContain('vite build');
  });

  test('T1-F1-03: Zero app/, next.config.ts, or NEXT_PUBLIC_ references inside dashboard/src/', async () => {
    expect(fs.existsSync(path.join(DASHBOARD_DIR, 'app'))).toBe(false);
    expect(fs.existsSync(path.join(DASHBOARD_DIR, 'next.config.ts'))).toBe(false);

    const srcDir = path.join(DASHBOARD_DIR, 'src');
    expect(fs.existsSync(srcDir)).toBe(true);

    const hits: string[] = [];
    const scan = (dir: string): void => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) scan(full);
        else if (entry.isFile() && /\.(ts|tsx|js|jsx|css)$/.test(entry.name)) {
          const content = fs.readFileSync(full, 'utf8');
          if (/NEXT_PUBLIC_|from\s+['"]next(?:\/|['"])/.test(content)) {
            hits.push(path.relative(DASHBOARD_DIR, full));
          }
        }
      }
    };
    scan(srcDir);
    expect(hits).toEqual([]);
  });

  test('T1-F1-04: vite.config.ts, tsconfig.json, and built dist/index.html exist', async () => {
    expect(fs.existsSync(path.join(DASHBOARD_DIR, 'vite.config.ts'))).toBe(true);
    expect(fs.existsSync(path.join(DASHBOARD_DIR, 'tsconfig.json'))).toBe(true);
    const distIndex = path.join(DASHBOARD_DIR, 'dist', 'index.html');
    expect(fs.existsSync(distIndex)).toBe(true);
    const html = fs.readFileSync(distIndex, 'utf8');
    expect(html).toContain('<div id="root"');
  });

  test('T1-F1-05: dashboard/src/engine/* contains no copied OSS license/repo headers (demo integrity)', async () => {
    const engineDir = path.join(DASHBOARD_DIR, 'src', 'engine');
    expect(fs.existsSync(engineDir)).toBe(true);

    const files = fs
      .readdirSync(engineDir)
      .filter((f) => f.endsWith('.ts') || f.endsWith('.tsx'));
    expect(files.length).toBeGreaterThanOrEqual(4);

    const suspicious: string[] = [];
    for (const file of files) {
      const content = fs.readFileSync(path.join(engineDir, file), 'utf8');
      if (
        /Copyright\s*\(c\)|Permission is hereby granted|SPDX-License-Identifier|github\.com\/[a-z0-9_-]+\/[a-z0-9_-]+/i.test(
          content,
        )
      ) {
        suspicious.push(file);
      }
    }
    expect(suspicious).toEqual([]);
  });
});
