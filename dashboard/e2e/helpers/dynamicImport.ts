import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const currentFile =
  typeof __filename !== 'undefined' ? __filename : fileURLToPath(import.meta.url);
const helpersDir = path.dirname(currentFile);

export const E2E_DIR = path.resolve(helpersDir, '..');
export const DASHBOARD_DIR = path.resolve(E2E_DIR, '..');
export const REPO_ROOT = path.resolve(DASHBOARD_DIR, '..');

export function resolveDashboardPath(relPathFromDashboard: string): string {
  return path.resolve(DASHBOARD_DIR, relPathFromDashboard);
}

export function resolveRepoPath(relPathFromRepo: string): string {
  return path.resolve(REPO_ROOT, relPathFromRepo);
}

export async function importDashboardModule<T>(
  relPathFromDashboard: string,
): Promise<T> {
  const absPath = resolveDashboardPath(relPathFromDashboard);
  if (!fs.existsSync(absPath)) {
    throw new Error(
      `Missing dashboard module at ${absPath} (expected once its milestone is implemented).`,
    );
  }
  const spec = pathToFileURL(absPath).href;
  return (await import(spec)) as T;
}
