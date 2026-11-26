import type {
  HealthResponse,
  SimulateRequest,
  SimulateResponse,
} from '@/types/climate';

const DEFAULT_API_URL = 'http://localhost:8000';
const SIMULATE_TIMEOUT_MS = 30_000;
const HEALTH_TIMEOUT_MS = 8_000;

export function getApiBaseUrl(): string {
  const raw = (import.meta.env?.VITE_API_URL || DEFAULT_API_URL).replace(/\/+$/, '');
  return raw.replace('://localhost', '://127.0.0.1');
}

function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === 'AbortError';
}

function combineSignal(timeoutMs: number, parent?: AbortSignal): AbortSignal {
  const timeout = AbortSignal.timeout(timeoutMs);
  if (!parent) return timeout;
  if (typeof AbortSignal.any === 'function') return AbortSignal.any([timeout, parent]);
  const ctrl = new AbortController();
  const abort = () => ctrl.abort();
  timeout.addEventListener('abort', abort);
  parent.addEventListener('abort', abort);
  return ctrl.signal;
}

async function request(
  path: string,
  init: RequestInit,
  timeoutMs: number,
  parent?: AbortSignal,
): Promise<Response> {
  const targets = [`${getApiBaseUrl()}${path}`, `/api${path}`];
  let lastError: unknown;

  for (let i = 0; i < targets.length; i++) {
    if (parent?.aborted) throw parent.reason ?? new DOMException('Aborted', 'AbortError');
    try {
      const response = await fetch(targets[i], {
        ...init,
        signal: combineSignal(timeoutMs, parent),
      });
      if (response.status === 500) {
        const text = await response.clone().text();
        if (/proxy|ECONNREFUSED/i.test(text)) {
          throw new TypeError(text.slice(0, 180) || 'Backend unreachable');
        }
      }
      return response;
    } catch (err) {
      lastError = err;
      if (isAbort(err) || parent?.aborted) throw err;
      const canRetry = i === 0 && err instanceof TypeError;
      if (!canRetry) throw err;
    }
  }
  throw lastError;
}

function assertRollout(data: SimulateResponse, steps: number): void {
  const rollout = data?.rollout;
  if (!Array.isArray(rollout) || rollout.length !== steps) {
    throw new Error(`Rollout length ${Array.isArray(rollout) ? rollout.length : 0} does not match ${steps} steps`);
  }
  const step = rollout[0];
  if (!Array.isArray(step) || step.length !== 6) {
    throw new Error('Rollout channel count is not 6');
  }
  const plane = step[0];
  if (!Array.isArray(plane) || plane.length !== 32 || !Array.isArray(plane[0]) || plane[0].length !== 36) {
    throw new Error('Rollout grid is not 32×36');
  }
  if (typeof data.inference_ms !== 'number') {
    throw new Error('Simulate response is missing inference_ms');
  }
}

/**
 * GET /health, then POST /health if the server only accepts POST.
 * Throws if the live model server is unreachable.
 */
export async function checkHealth(parent?: AbortSignal): Promise<HealthResponse> {
  let response = await request('/health', { method: 'GET' }, HEALTH_TIMEOUT_MS, parent);
  if (response.status === 405) {
    response = await request(
      '/health',
      { method: 'POST', headers: { 'Content-Type': 'application/json' } },
      HEALTH_TIMEOUT_MS,
      parent,
    );
  }
  if (!response.ok) {
    throw new Error(`Health HTTP ${response.status}`);
  }
  return (await response.json()) as HealthResponse;
}

/**
 * POST /simulate. Strictly requires live FastAPI model output — zero mock fallbacks.
 */
export async function runSimulation(
  payload: SimulateRequest,
  parent?: AbortSignal,
): Promise<SimulateResponse> {
  const response = await request(
    '/simulate',
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    SIMULATE_TIMEOUT_MS,
    parent,
  );
  if (!response.ok) {
    let detail = '';
    try {
      detail = await response.text();
    } catch {
      detail = '';
    }
    throw new Error(`Simulate HTTP ${response.status}${detail ? `: ${detail.slice(0, 180)}` : ''}`);
  }
  const data = (await response.json()) as SimulateResponse;
  assertRollout(data, payload.steps);
  return data;
}
