export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ViewportSize {
  width: number;
  height: number;
}

export interface ConsoleMessage {
  type(): string;
  text(): string;
  location(): { url: string; lineNumber: number; columnNumber: number };
}

export interface Request {
  url(): string;
  method(): string;
  resourceType(): string;
}

export interface Response {
  url(): string;
  status(): number;
  statusText(): string;
  ok(): boolean;
  request(): Request;
}

export interface Route {
  abort(errorCode?: string): Promise<void>;
  fulfill(response: {
    status?: number;
    contentType?: string;
    body?: string | Buffer;
    headers?: Record<string, string>;
  }): Promise<void>;
  continue(options?: { url?: string; headers?: Record<string, string> }): Promise<void>;
}

export interface Mouse {
  move(x: number, y: number, options?: { steps?: number }): Promise<void>;
  down(options?: { button?: 'left' | 'right' | 'middle' }): Promise<void>;
  up(options?: { button?: 'left' | 'right' | 'middle' }): Promise<void>;
  click(x: number, y: number, options?: { button?: 'left' | 'right' | 'middle'; clickCount?: number; delay?: number }): Promise<void>;
  wheel(deltaX: number, deltaY: number): Promise<void>;
}

export interface Locator {
  first(): Locator;
  last(): Locator;
  nth(index: number): Locator;
  count(): Promise<number>;
  isVisible(options?: { timeout?: number }): Promise<boolean>;
  isEnabled(options?: { timeout?: number }): Promise<boolean>;
  waitFor(options?: { state?: 'attached' | 'detached' | 'visible' | 'hidden'; timeout?: number }): Promise<void>;
  click(options?: { force?: boolean; timeout?: number; position?: { x: number; y: number } }): Promise<void>;
  fill(value: string, options?: { force?: boolean; timeout?: number }): Promise<void>;
  evaluate<R, Arg = unknown>(
    pageFunction: (el: Element, arg: Arg) => R | Promise<R>,
    arg?: Arg,
  ): Promise<R>;
  boundingBox(options?: { timeout?: number }): Promise<BoundingBox | null>;
  textContent(options?: { timeout?: number }): Promise<string | null>;
  innerText(options?: { timeout?: number }): Promise<string>;
  getAttribute(name: string, options?: { timeout?: number }): Promise<string | null>;
  inputValue(options?: { timeout?: number }): Promise<string>;
  locator(selector: string): Locator;
  getByRole(role: string, options?: { name?: string | RegExp; exact?: boolean }): Locator;
  getByText(text: string | RegExp, options?: { exact?: boolean }): Locator;
  or(locator: Locator): Locator;
  filter(options: { hasText?: string | RegExp; has?: Locator }): Locator;
  screenshot(options?: { path?: string; type?: 'png' | 'jpeg' }): Promise<Buffer>;
}

export interface BrowserContext {
  route(url: string | RegExp, handler: (route: Route, request: Request) => Promise<void> | void): Promise<void>;
  pages(): Page[];
  close(): Promise<void>;
}

export interface Page {
  goto(url: string, options?: { waitUntil?: 'load' | 'domcontentloaded' | 'networkidle' | 'commit'; timeout?: number }): Promise<Response | null>;
  reload(options?: { waitUntil?: 'load' | 'domcontentloaded' | 'networkidle' | 'commit'; timeout?: number }): Promise<Response | null>;
  setViewportSize(viewportSize: ViewportSize): Promise<void>;
  viewportSize(): ViewportSize | null;
  waitForTimeout(timeout: number): Promise<void>;
  waitForFunction<R, Arg = unknown>(
    pageFunction: (arg: Arg) => R | Promise<R>,
    arg?: Arg,
    options?: { timeout?: number; polling?: number | 'raf' },
  ): Promise<unknown>;
  evaluate<R, Arg = unknown>(
    pageFunction: (arg: Arg) => R | Promise<R>,
    arg?: Arg,
  ): Promise<R>;
  locator(selector: string): Locator;
  getByRole(role: string, options?: { name?: string | RegExp; exact?: boolean }): Locator;
  getByText(text: string | RegExp, options?: { exact?: boolean }): Locator;
  getByTestId(testId: string): Locator;
  on(event: 'pageerror', listener: (error: Error) => void): void;
  on(event: 'console', listener: (msg: ConsoleMessage) => void): void;
  on(event: 'response', listener: (res: Response) => void): void;
  on(event: 'requestfailed', listener: (req: Request) => void): void;
  route(url: string | RegExp, handler: (route: Route, request: Request) => Promise<void> | void): Promise<void>;
  unroute(url: string | RegExp): Promise<void>;
  screenshot(options?: { path?: string; fullPage?: boolean; type?: 'png' | 'jpeg'; animations?: 'allow' | 'disabled' }): Promise<Buffer>;
  mouse: Mouse;
  context(): BrowserContext;
  url(): string;
  title(): Promise<string>;
}

export interface TestInfo {
  title: string;
  attach(name: string, options?: { body?: string | Buffer; path?: string; contentType?: string }): Promise<void>;
  setTimeout(timeout: number): void;
}

export interface TestFixtures {
  page: Page;
  context: BrowserContext;
}

export interface TestType {
  (title: string, testFunction: (fixtures: TestFixtures, testInfo: TestInfo) => Promise<void> | void): void;
  describe(title: string, callback: () => void): void;
  beforeEach(hook: (fixtures: TestFixtures) => Promise<void> | void): void;
  afterEach(hook: (fixtures: TestFixtures) => Promise<void> | void): void;
  setTimeout(timeout: number): void;
  skip(condition?: boolean, description?: string): void;
}

export interface Matchers<T> {
  toBe(expected: T): void;
  toEqual(expected: unknown): void;
  toStrictEqual(expected: unknown): void;
  toBeTruthy(): void;
  toBeFalsy(): void;
  toBeNull(): void;
  toBeDefined(): void;
  toBeUndefined(): void;
  toBeNaN(): void;
  toBeGreaterThan(expected: number): void;
  toBeGreaterThanOrEqual(expected: number): void;
  toBeLessThan(expected: number): void;
  toBeLessThanOrEqual(expected: number): void;
  toBeCloseTo(expected: number, numDigits?: number): void;
  toContain(expected: unknown): void;
  toMatch(expected: string | RegExp): void;
  toHaveLength(expected: number): void;
  toThrow(expected?: string | RegExp): void;
  not: Matchers<T>;
}

export interface LocatorMatchers {
  toBeVisible(options?: { timeout?: number }): Promise<void>;
  toBeEnabled(options?: { timeout?: number }): Promise<void>;
  toContainText(expected: string | RegExp | readonly (string | RegExp)[], options?: { timeout?: number }): Promise<void>;
  toHaveText(expected: string | RegExp | readonly (string | RegExp)[], options?: { timeout?: number }): Promise<void>;
  toHaveValue(expected: string | RegExp, options?: { timeout?: number }): Promise<void>;
  toHaveAttribute(name: string, value: string | RegExp, options?: { timeout?: number }): Promise<void>;
  not: LocatorMatchers;
}

export interface Expect {
  <T>(actual: T): [T] extends [Locator] ? LocatorMatchers : Matchers<T>;
  poll<T>(fn: () => T | Promise<T>, options?: { timeout?: number; intervals?: number[] }): Matchers<T> & {
    toBe(expected: T): Promise<void>;
    toBeGreaterThan(expected: number): Promise<void>;
    toBeGreaterThanOrEqual(expected: number): Promise<void>;
    toBeLessThan(expected: number): Promise<void>;
    toBeTruthy(): Promise<void>;
    toEqual(expected: unknown): Promise<void>;
  };
}

export const test: TestType;
export const expect: Expect;
export function defineConfig<T = Record<string, unknown>>(config: T): T;
