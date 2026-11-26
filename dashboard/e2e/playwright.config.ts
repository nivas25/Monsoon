import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const currentFile =
  typeof __filename !== 'undefined' ? __filename : fileURLToPath(import.meta.url);
const configDir = path.dirname(currentFile);
const dashboardDir = path.resolve(configDir, '..');
const req = createRequire(currentFile);

function bootstrapPlaywrightNodePath(): void {
  const candidates: string[] = [];

  const localNodeModules = path.join(dashboardDir, 'node_modules');
  if (fs.existsSync(path.join(localNodeModules, 'playwright', 'test.js'))) {
    candidates.push(localNodeModules);
  }

  const cliEntry = process.argv[1];
  if (cliEntry) {
    const cliNodeModules = path.resolve(path.dirname(cliEntry), '..', '..');
    if (fs.existsSync(path.join(cliNodeModules, 'playwright', 'test.js'))) {
      candidates.push(cliNodeModules);
    }
    const cliParent = path.resolve(path.dirname(cliEntry), '..');
    if (fs.existsSync(path.join(cliParent, 'playwright', 'test.js'))) {
      candidates.push(cliParent);
    }
  }

  const localAppData = process.env.LOCALAPPDATA;
  if (localAppData) {
    const npxCacheDir = path.join(localAppData, 'npm-cache', '_npx');
    if (fs.existsSync(npxCacheDir)) {
      for (const entry of fs.readdirSync(npxCacheDir)) {
        const nm = path.join(npxCacheDir, entry, 'node_modules');
        if (fs.existsSync(path.join(nm, 'playwright', 'test.js'))) {
          candidates.push(nm);
        }
      }
    }
  }

  const existing = (process.env.NODE_PATH ?? '')
    .split(path.delimiter)
    .filter(Boolean);
  const merged = Array.from(new Set([...candidates, ...existing]));
  if (merged.length > 0) {
    process.env.NODE_PATH = merged.join(path.delimiter);
    const mod = req('node:module') as { _initPaths?: () => void };
    mod._initPaths?.();
  }
}

bootstrapPlaywrightNodePath();

function findCachedChromium(): string | undefined {
  const envExe = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH;
  if (envExe && fs.existsSync(envExe)) {
    return envExe;
  }

  try {
    const pw = req('playwright') as {
      chromium?: { executablePath?: () => string };
    };
    const defaultExe = pw.chromium?.executablePath?.();
    if (defaultExe && fs.existsSync(defaultExe)) {
      return defaultExe;
    }
  } catch {
    // Fall through to ms-playwright cache scan
  }

  const msPlaywrightDirs = [
    process.env.PLAYWRIGHT_BROWSERS_PATH,
    process.env.LOCALAPPDATA
      ? path.join(process.env.LOCALAPPDATA, 'ms-playwright')
      : undefined,
  ].filter((d): d is string => Boolean(d && fs.existsSync(d)));

  for (const baseDir of msPlaywrightDirs) {
    const entries = fs.readdirSync(baseDir).sort().reverse();
    const chromiumDirs = entries.filter((e) => /^chromium-\d+$/.test(e));
    // Prefer chromium-1228 when present, otherwise newest cached chromium-*
    chromiumDirs.sort((a, b) => {
      if (a === 'chromium-1228') return -1;
      if (b === 'chromium-1228') return 1;
      const revA = Number(a.replace(/\D+/g, ''));
      const revB = Number(b.replace(/\D+/g, ''));
      return revB - revA;
    });
    for (const dir of chromiumDirs) {
      const exe = path.join(baseDir, dir, 'chrome-win64', 'chrome.exe');
      if (fs.existsSync(exe)) {
        return exe;
      }
    }

    const shellDirs = entries.filter((e) => /^chromium_headless_shell-\d+$/.test(e));
    for (const dir of shellDirs) {
      const exe = path.join(
        baseDir,
        dir,
        'chrome-headless-shell-win64',
        'chrome-headless-shell.exe',
      );
      if (fs.existsSync(exe)) {
        return exe;
      }
    }
  }

  return undefined;
}

const isNodeOnlyInvocation =
  process.env.E2E_NO_SERVER === '1' ||
  process.argv.some((arg, i) => {
    if (arg === '--project=node-contracts') return true;
    if (arg === '--project' && process.argv[i + 1] === 'node-contracts') return true;
    return false;
  });

const chromiumExecutable = findCachedChromium();

const config = {
  testDir: path.join(configDir, 'tests'),
  outputDir: path.join(configDir, 'test-results'),
  fullyParallel: false,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  timeout: 45_000,
  expect: {
    timeout: 10_000,
  },
  reporter: [['list']],
  projects: [
    {
      name: 'node-contracts',
      testMatch: [
        'tier1.boundaries.spec.ts',
        'tier1.geojson.spec.ts',
        'tier1.maskBuilder.spec.ts',
        'tier1.synthetic.spec.ts',
        'tier1.gridEngine.spec.ts',
        'tier2.boundaries.spec.ts',
        'tier2.geojson.spec.ts',
        'tier2.maskBuilder.spec.ts',
        'tier2.synthetic.spec.ts',
        'tier2.gridEngine.spec.ts',
      ],
    },
    {
      name: 'chromium-webgl',
      testMatch: [
        'tier1.browser.spec.ts',
        'tier1.offline.spec.ts',
        'tier2.browser.spec.ts',
        'tier2.offline.spec.ts',
        'tier3.combinations.spec.ts',
        'tier4.scenarios.spec.ts',
      ],
      use: {
        baseURL: 'http://127.0.0.1:4173',
        viewport: { width: 1440, height: 900 },
        headless: true,
        launchOptions: {
          ...(chromiumExecutable ? { executablePath: chromiumExecutable } : {}),
          args: [
            '--use-gl=angle',
            '--use-angle=swiftshader',
            '--enable-webgl',
            '--ignore-gpu-blocklist',
          ],
        },
      },
    },
  ],
  ...(isNodeOnlyInvocation
    ? {}
    : {
        webServer: {
          command: 'npx vite preview --host 127.0.0.1 --port 4173 --strictPort',
          cwd: dashboardDir,
          url: 'http://127.0.0.1:4173',
          reuseExistingServer: !process.env.CI,
          timeout: 60_000,
        },
      }),
};

export default config;
