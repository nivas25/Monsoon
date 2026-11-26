import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type { GeoJsonFeatureCollection } from './contracts';
import { E2E_DIR, DASHBOARD_DIR, REPO_ROOT } from './helpers/dynamicImport';
import {
  computeGeoJsonStats,
  pointInFeatureCollection,
} from './helpers/geojsonAssert';

interface BaselineEntry {
  size: number;
  mtimeMs: number;
  sha256: string;
}

interface BaselineManifest {
  generatedAt: string;
  protectedRoots: string[];
  files: Record<string, BaselineEntry>;
}

function sha256File(absPath: string): string {
  const buf = fs.readFileSync(absPath);
  return crypto.createHash('sha256').update(buf).digest('hex').toUpperCase();
}

function collectFiles(relPath: string, out: string[]): void {
  const abs = path.join(REPO_ROOT, relPath);
  if (!fs.existsSync(abs)) return;
  const st = fs.statSync(abs);
  if (st.isDirectory()) {
    for (const name of fs.readdirSync(abs).sort()) {
      if (name === '__pycache__' || name === '.pytest_cache') continue;
      collectFiles(`${relPath}/${name}`, out);
    }
  } else if (st.isFile()) {
    out.push(relPath);
  }
}

export function verifyWorkspaceBoundary(): { checkedCount: number; errors: string[] } {
  const manifestPath = path.join(E2E_DIR, 'baseline-manifest.json');
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8')) as BaselineManifest;
  const errors: string[] = [];

  const currentFiles: string[] = [];
  for (const root of manifest.protectedRoots) {
    collectFiles(root, currentFiles);
  }

  const currentSet = new Set(currentFiles);
  const expectedSet = new Set(Object.keys(manifest.files));

  for (const rel of currentFiles) {
    if (!expectedSet.has(rel)) {
      errors.push(`Unauthorized new file outside dashboard/: ${rel}`);
      continue;
    }
    const actualHash = sha256File(path.join(REPO_ROOT, rel));
    if (actualHash !== manifest.files[rel].sha256) {
      errors.push(
        `Protected file modified outside dashboard/: ${rel} (expected ${manifest.files[rel].sha256}, got ${actualHash})`,
      );
    }
  }

  for (const rel of expectedSet) {
    if (!currentSet.has(rel)) {
      errors.push(`Protected file deleted outside dashboard/: ${rel}`);
    }
  }

  // Scan dashboard/src and dashboard/public for ../ escapes into protected backend folders
  const escapePattern =
    /(?:\.\.\/)+(?:serve\.py|model|training|inference|weights|data|monsoon_r1)\b/;
  const scanDirs = [
    path.join(DASHBOARD_DIR, 'src'),
    path.join(DASHBOARD_DIR, 'public'),
  ];
  const walkDashboard = (dir: string): void => {
    if (!fs.existsSync(dir)) return;
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walkDashboard(full);
      } else if (
        entry.isFile() &&
        /\.(ts|tsx|js|jsx|mjs|cjs|json|html|css)$/i.test(entry.name)
      ) {
        const text = fs.readFileSync(full, 'utf8');
        if (escapePattern.test(text)) {
          errors.push(
            `Boundary escape reference found in ${path.relative(DASHBOARD_DIR, full)}`,
          );
        }
      }
    }
  };
  for (const d of scanDirs) walkDashboard(d);

  return { checkedCount: currentFiles.length, errors };
}

export function verifyIndiaGeoJson(): {
  stats: ReturnType<typeof computeGeoJsonStats>;
  errors: string[];
} {
  const geoPath = path.join(DASHBOARD_DIR, 'public', 'india_official.geojson');
  const errors: string[] = [];
  if (!fs.existsSync(geoPath)) {
    throw new Error(`Missing official GeoJSON at ${geoPath} (expected after M1).`);
  }

  const fc = JSON.parse(fs.readFileSync(geoPath, 'utf8')) as GeoJsonFeatureCollection;
  if (fc.type !== 'FeatureCollection' || !Array.isArray(fc.features)) {
    throw new Error('india_official.geojson is not a valid GeoJSON FeatureCollection.');
  }

  const stats = computeGeoJsonStats(fc);
  if (stats.featureCount < 28) {
    errors.push(`Expected >= 28 state/UT features, got ${stats.featureCount}`);
  }
  if (stats.invalidCoords > 0) {
    errors.push(`Found ${stats.invalidCoords} invalid/non-finite coordinates`);
  }
  if (stats.minLon < 67.0 || stats.maxLon > 98.5 || stats.minLat < 6.0 || stats.maxLat > 38.0) {
    errors.push(
      `Coordinates outside WGS84 India bounds [67..98.5, 6..38]: [${stats.minLon}, ${stats.minLat}, ${stats.maxLon}, ${stats.maxLat}]`,
    );
  }
  if (stats.minLon > 68.5 || stats.maxLon < 97.0 || stats.minLat > 7.0 || stats.maxLat < 36.8) {
    errors.push(
      `GeoJSON bbox does not span full India extent (68E-97.5E, 6.7N-37.1N): [${stats.minLon}, ${stats.minLat}, ${stats.maxLon}, ${stats.maxLat}]`,
    );
  }
  if (stats.unclosedRings > 0) {
    errors.push(`Found ${stats.unclosedRings} unclosed polygon rings`);
  }
  if (stats.shortRings > 0) {
    errors.push(`Found ${stats.shortRings} degenerate (<4 vertices) rings`);
  }
  if (stats.zeroAreaOuterRings > 0) {
    errors.push(`Found ${stats.zeroAreaOuterRings} zero-area outer rings`);
  }
  if (stats.disputedHits.length > 0) {
    errors.push(`Disputed/dashed properties detected: ${stats.disputedHits.join('; ')}`);
  }

  const criticalPoints: Array<[string, number, number]> = [
    ['Srinagar (J&K)', 74.8, 34.08],
    ['Leh (Ladakh)', 77.58, 34.15],
    ['PoK / Gilgit-Baltistan', 74.0, 35.5],
    ['Aksai Chin', 79.2, 35.0],
    ['Itanagar (Arunachal)', 93.62, 27.1],
    ['Eastern Arunachal', 96.5, 28.1],
  ];
  for (const [label, lon, lat] of criticalPoints) {
    if (!pointInFeatureCollection(lon, lat, fc)) {
      errors.push(`Point-in-polygon failed for ${label} [${lon}, ${lat}]`);
    }
  }

  return { stats, errors };
}

function isDirectEntry(): boolean {
  const invoked = process.argv[1] ? path.resolve(process.argv[1]) : '';
  return invoked.endsWith('verify-boundary-geojson.ts');
}

if (isDirectEntry()) {
  const boundary = verifyWorkspaceBoundary();
  console.log(`[Boundary] Checked ${boundary.checkedCount} protected files.`);
  if (boundary.errors.length > 0) {
    for (const e of boundary.errors) console.error(`[Boundary FAIL] ${e}`);
    process.exit(1);
  }
  console.log('[Boundary PASS] Zero unauthorized modifications outside dashboard/.');

  const geo = verifyIndiaGeoJson();
  console.log(
    `[GeoJSON] features=${geo.stats.featureCount}, bbox=[${geo.stats.minLon.toFixed(2)}, ${geo.stats.minLat.toFixed(2)}, ${geo.stats.maxLon.toFixed(2)}, ${geo.stats.maxLat.toFixed(2)}], vertices=${geo.stats.vertexCount}`,
  );
  if (geo.errors.length > 0) {
    for (const e of geo.errors) console.error(`[GeoJSON FAIL] ${e}`);
    process.exit(1);
  }
  console.log('[GeoJSON PASS] WGS84 India extent, J&K, Ladakh, Arunachal, and zero-dashed verified.');
}
