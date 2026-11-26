import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const currentFile =
  typeof __filename !== 'undefined' ? __filename : fileURLToPath(import.meta.url);
const req = createRequire(currentFile);

// IMPORTANT: Never call req('@playwright/test') here — tsconfig paths maps it to ./pw.ts
const pwMod = req('playwright/test') as typeof import('./pw-types');

export const test = pwMod.test;
export const expect = pwMod.expect;
export const defineConfig = pwMod.defineConfig;

export type {
  BoundingBox,
  BrowserContext,
  ConsoleMessage,
  Expect,
  Locator,
  Page,
  Request,
  Response,
  Route,
  TestInfo,
  ViewportSize,
} from './pw-types';
