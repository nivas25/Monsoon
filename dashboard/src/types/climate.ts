export type ClimateVariableId = 't2m' | 'tp' | 'u10' | 'v10' | 'msl' | 'tcwv';

export interface ClimateVariableMeta {
  id: ClimateVariableId;
  channelIndex: number;
  label: string;
  shortLabel: string;
  unit: string;
  description: string;
  minExpected: number;
  maxExpected: number;
  colorRamp: readonly string[];
}

export type ShockPresetId =
  | 'none'
  | 'warm_bay_of_bengal'
  | 'weak_arabian_wind'
  | 'central_heat_moisture'
  | 'null_shock';

export interface ShockConfig {
  presetId: ShockPresetId;
  intensity: number; // Multiplier from 0.0 to 2.0 (1.0 = standard preset)
}

export interface ShockPresetMeta {
  id: ShockPresetId;
  label: string;
  description: string;
  regionHint: string;
}

export interface HealthResponse {
  status: string;
  model_name: string;
}

export interface SimulateRequest {
  /** Shape: [3, 6, 32, 36] — last 3 days of physical state */
  init_states: number[][][][];
  /** [sin(2*pi*doy/365), cos(2*pi*doy/365)] for the last input day */
  doy_sincos: [number, number];
  /** Number of forecast lead days to roll out */
  steps: number;
  /** Shape: [6, 32, 36] or null — physical delta added to init_states[-1] */
  perturbation: number[][][] | null;
}

export interface SimulateResponse {
  /** Shape: [steps, 6, 32, 36] */
  rollout: number[][][][];
  inference_ms: number;
}

export interface ApiResult<T> {
  data: T;
  isMock: boolean;
  error?: string;
}

export interface GridSummaryStats {
  mean: number;
  min: number;
  max: number;
  std: number;
  p95: number;
  anomalyMean: number | null;
}

export type BackendStatus = 'checking' | 'connected' | 'mock';

export type WeatherChannelId =
  | 'terrain'
  | 'tp'
  | 't2m'
  | 'tcwv'
  | 'msl'
  | 'wind'
  | 'cascade'
  | 'delta_shock';

export interface CustomShockParams {
  lat: number;
  lon: number;
  radiusDeg: number;
  dTempC: number;
  dMoistPct: number;
  dWindPct: number;
  dPressHpa: number;
}

export interface ShockOverlayState {
  active: boolean;
  kind: 'warm_bay_of_bengal' | 'weak_arabian_wind' | 'custom';
  label: string;
  summary: string;
  box?: { lat0: number; lat1: number; lon0: number; lon1: number };
  center?: { lat: number; lon: number; radiusDeg: number };
  dayFloat: number;
  simulating?: boolean;
}

export type MaskMode = 'india' | 'basin' | 'satellite';

export type FlyToPresetId =
  | 'all_india'
  | 'himalayas'
  | 'western_ghats'
  | 'bay_of_bengal';

export interface FlyToPresetMeta {
  id: FlyToPresetId;
  label: string;
  shortLabel: string;
  description: string;
  center: [number, number]; // [lon, lat]
  zoom: number;
  pitch: number;
  bearing: number;
  bounds?: [[number, number], [number, number]];
}

export interface ColorStop {
  t: number; // normalized 0..1
  rgba: [number, number, number, number];
}

export interface WeatherChannelMeta {
  id: WeatherChannelId;
  label: string;
  shortLabel: string;
  unit: string;
  min: number;
  max: number;
  /** Values whose normalized magnitude is <= neutralThreshold render with alpha = 0 */
  neutralThreshold: number;
  stops: readonly ColorStop[];
  legendColors: readonly string[];
}

export interface CursorTelemetry {
  latIdx: number;
  lonIdx: number;
  lat: number;
  lon: number;
  value: number | null;
  channel: WeatherChannelId;
}

export interface ValueRange {
  min: number;
  max: number;
}

/**
 * Imperative weather update. The map keeps this in refs and paints the canvas
 * directly, so a day or variable change does not re-render MapLibre.
 * `values` is a south-row-first 32×36 field in display units (already °C or hPa).
 */
export interface LiveField {
  values: Float32Array | null;
  colorChannel: WeatherChannelId;
  range?: ValueRange;
  u10?: Float32Array | null;
  v10?: Float32Array | null;
  ripple?: boolean;
  telemetryChannel: WeatherChannelId;
}

export interface MapInspect {
  lat: number;
  lon: number;
  latIdx: number;
  lonIdx: number;
  place: string;
}

export interface MapViewState {
  pitch: number;
  is3D: boolean;
}

export interface CascadeDayMetrics {
  sHydro: number;
  sWind: number;
  supply: number;
  dAgri: number;
  dCooling: number;
  demand: number;
  netBalance: number;
  waterVolumeBL: number;
  economicImpactCr: number;
  avgRho: number;
  avgFeelsC: number;
  avgWaterDeficitMm: number;
  avgElevM: number;
}

export interface CascadeTowerSelection {
  cellIndex: number;
  latIdx: number;
  lonIdx: number;
  lat: number;
  lon: number;
  elevM: number;
  place: string;
}

export interface MapController {
  setChannel(channel: WeatherChannelId): void;
  setOpacity(opacity: number): void;
  setLiveField(field: LiveField): void;
  setShockOverlay(overlay: ShockOverlayState | null): void;
  setCustomShockMode(enabled: boolean): void;
  setCascadeActive(active: boolean): void;
  updateCascadeTowers(fc: GeoJSON.FeatureCollection): void;
  setSelectedCascadeCell(cellIndex: number | null): void;
  setExaggeration(exaggeration: number): void;
  setPitch(pitch: number): void;
  toggle2D3D(): void;
  setMaskMode(mode: MaskMode): void;
  setWireframeVisible(visible: boolean): void;
  setWindEnabled(enabled: boolean): void;
  zoomIn(): void;
  zoomOut(): void;
  resetNorthView(): void;
  flyToPreset(presetId: FlyToPresetId): void;
}

export interface MapMetrics {
  mapCreateCount: number;
  mapComponentRenderCount: number;
  lastGridRenderMs: number;
  activeChannel: WeatherChannelId;
  activeMask: MaskMode;
  wireframeVisible: boolean;
  windEnabled: boolean;
  lastCursor: CursorTelemetry | null;
}

declare global {
  interface Window {
    __MONSOON_MAP_METRICS__?: MapMetrics;
  }
}
