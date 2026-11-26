export type WeatherChannelId =
  | 'terrain'
  | 'tp'
  | 't2m'
  | 'tcwv'
  | 'msl'
  | 'delta_shock';

export type MaskMode = 'india' | 'basin' | 'satellite';

export type FlyToPresetId =
  | 'all_india'
  | 'himalayas'
  | 'western_ghats'
  | 'bay_of_bengal';

export const INDIA_GRID = {
  latCount: 32,
  lonCount: 36,
  latMin: 6.5,
  latMax: 37.5,
  lonMin: 65.5,
  lonMax: 100.5,
  resolutionDeg: 1.0,
  bounds: {
    lonMin: 65.0,
    lonMax: 101.0,
    latMin: 6.0,
    latMax: 38.0,
  },
} as const;

export interface CursorTelemetry {
  latIdx: number;
  lonIdx: number;
  lat: number;
  lon: number;
  value: number | null;
  channel?: WeatherChannelId;
}

export interface MonsoonMapMetrics {
  mapCreateCount: number;
  mapComponentRenderCount: number;
  lastGridRenderMs: number;
  activeChannel: WeatherChannelId;
  activeMask: MaskMode;
  wireframeVisible: boolean;
  windEnabled: boolean;
  lastCursor: CursorTelemetry | null;
  zoom?: number;
  pitch?: number;
  bearing?: number;
  exaggeration?: number;
  opacity?: number;
}

export interface MapController {
  setChannel(channel: WeatherChannelId): void;
  setOpacity(opacity: number): void;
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

export interface GeoJsonGeometry {
  type: 'Polygon' | 'MultiPolygon' | 'LineString' | 'MultiLineString' | 'Point' | 'MultiPoint';
  coordinates: unknown;
}

export interface GeoJsonFeature {
  type: 'Feature';
  properties: Record<string, unknown> | null;
  geometry: GeoJsonGeometry;
}

export interface GeoJsonFeatureCollection {
  type: 'FeatureCollection';
  features: GeoJsonFeature[];
}

export interface GridColorEngineModule {
  CANVAS_WIDTH: number;
  CANVAS_HEIGHT: number;
  WEATHER_COORDINATES: [
    [number, number],
    [number, number],
    [number, number],
    [number, number],
  ];
  renderGridToBuffer(
    data32x36: number[][] | Float32Array,
    channel: WeatherChannelId,
    outRgba: Uint8ClampedArray,
  ): void;
  sampleWeatherGridAt(
    data32x36: number[][] | Float32Array,
    lat: number,
    lon: number,
  ): { latIdx: number; lonIdx: number; value: number } | null;
  WeatherCanvasLayer: new (...args: unknown[]) => {
    getCanvas(): HTMLCanvasElement;
    updateWeatherGrid(
      data32x36: number[][],
      channel: WeatherChannelId,
      opacity?: number,
    ): number;
  };
}

export interface MaskBuilderModule {
  buildInvertedMaskFeature(
    mode: MaskMode,
    indiaGeoJson: GeoJsonFeatureCollection,
    seaGeoJson?: GeoJsonFeatureCollection,
  ): GeoJsonFeatureCollection;
  buildOceanVeilFeature(
    mode: MaskMode,
    seaGeoJson?: GeoJsonFeatureCollection,
  ): GeoJsonFeatureCollection;
  buildBasinBoundaryGeoJson(): GeoJsonFeatureCollection;
  buildEra5WireframeGeoJson(): GeoJsonFeatureCollection;
  validateRingWinding(ring: number[][]): number;
}

export interface SyntheticMonsoonModule {
  getSyntheticChannelGrid(
    channel: Exclude<WeatherChannelId, 'terrain'>,
  ): number[][];
  getSyntheticWindFields(): {
    u10: number[][];
    v10: number[][];
  };
}

declare global {
  interface Window {
    __MONSOON_MAP_METRICS__?: MonsoonMapMetrics;
  }
}
