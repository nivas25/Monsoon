/**
 * India3DMap.tsx
 *
 * Core 3D map component. MapLibre GL JS initialized once in useEffect with stable useRef.
 * All weather, mask, terrain, wind, and hover updates are imperative (zero React re-renders).
 *
 * Layers (bottom to top):
 *   1. Esri World Imagery satellite raster
 *   2. AWS Terrarium terrain + hillshade
 *   3. Dark space mask, then a light ocean veil
 *   4. Weather canvas, then wind canvas (above the mask so the field covers land and sea)
 *   5. India border, wireframe, basin box, hover cell
 *
 * With terrain on, MapLibre composites those layers into a drape texture and
 * reuses it until a source revision changes. A canvas source never bumps that
 * revision, so a publish clears the drape once and uploads the canvas, then
 * pauses. Idle pans do not re-upload the weather texture.
 */

import maplibregl, { type LngLatBoundsLike } from 'maplibre-gl';
import { memo, useEffect, useRef, useCallback, type RefObject } from 'react';
import { CHANNEL_METADATA, INDIA_GRID, MAP_PRESETS, MAP_VIEW_CONFIG } from '@/lib/constants';
import {
  buildInvertedMaskFeature,
  buildOceanVeilFeature,
  buildEra5WireframeGeoJson,
  buildBasinBoundaryGeoJson,
} from '@/engine/maskBuilder';
import { createGridColorEngine } from '@/engine/gridColorEngine';
import {
  buildCascadeTowerFootprints,
  type CascadeTowerCollection,
} from '@/engine/gridCascadePhysics';
import { buildEdgeFade, cityCollection, placeName, preparePlaces, rasterizeIndiaMask } from '@/engine/indiaClip';
import { createShockOverlayEngine } from '@/engine/shockOverlay';
import { createWindParticleEngine } from '@/engine/windParticles';
import type {
  CascadeTowerSelection,
  CursorTelemetry,
  FlyToPresetId,
  LiveField,
  MapController,
  MapInspect,
  MapMetrics,
  MapViewState,
  MaskMode,
  ShockOverlayState,
  ValueRange,
  WeatherChannelId,
} from '@/types/climate';

interface India3DMapProps {
  onController?: (ctrl: MapController) => void;
  onCursor?: (tel: CursorTelemetry) => void;
  onFpsUpdate?: (fps: number) => void;
  onInspect?: (hit: MapInspect) => void;
  onViewChange?: (view: MapViewState) => void;
  onCustomShockPick?: (lat: number, lon: number) => void;
  onCascadeCellsReady?: (collection: CascadeTowerCollection) => void;
  onCascadeTowerClick?: (selection: CascadeTowerSelection) => void;
  hoverTextRef?: RefObject<HTMLElement | null>;
}

const ESRI_TILES = MAP_VIEW_CONFIG.ESRI_SATELLITE_TILES;
const AWS_TILES = MAP_VIEW_CONFIG.AWS_TERRARIUM_TILES;

// Terrain drapes cache a raster stack until the source revision changes.
// Canvas sources never change that revision, so drop the cache when the
// weather bitmap changes. freeRtt is MapLibre's own hook for this.
function invalidateTerrainDrape(map: maplibregl.Map): void {
  const manager = (map as unknown as {
    terrain?: {
      tileManager?: {
        freeRtt?: () => void;
        _tiles?: Record<string, { rtt: unknown[]; rttFingerprint: Record<string, string> }>;
      };
    };
  }).terrain?.tileManager;
  if (!manager) return;
  manager.freeRtt?.();
  const tiles = manager._tiles;
  if (!tiles) return;
  for (const key in tiles) {
    const tile = tiles[key];
    tile.rtt.length = 0;
    tile.rttFingerprint = {};
  }
}

// MapLibre source / layer IDs
const SRC = {
  SATELLITE: 'esri-satellite',
  TERRAIN_DEM: 'terrain-dem',
  WEATHER: 'weather-canvas',
  WIND: 'wind-canvas',
  SHOCK_OVERLAY: 'shock-overlay-canvas',
  MASK: 'space-mask',
  OCEAN_VEIL: 'ocean-veil',
  INDIA_BORDER: 'india-border',
  CASCADE_TOWERS: 'cascade-towers-src',
  CASCADE_SELECTED: 'cascade-selected-src',
  CITIES: 'india-cities',
  WIREFRAME: 'era5-wireframe',
  BASIN_BOUNDARY: 'basin-boundary',
} as const;

const LYR = {
  SATELLITE: 'layer-satellite',
  HILLSHADE: 'layer-hillshade',
  WEATHER: 'layer-weather',
  WIND: 'layer-wind',
  SHOCK_OVERLAY: 'layer-shock-overlay',
  MASK_FILL: 'layer-mask-fill',
  OCEAN_VEIL: 'layer-ocean-veil',
  STATE_BORDER: 'india-states-border',
  COAST_GLOW: 'india-coast-and-border-glow',
  COAST_CORE: 'india-coast-and-border-core',
  CASCADE_TOWERS: 'cascade-3d-towers',
  CASCADE_SELECTED: 'cascade-selected-outline',
  CITY_DOTS: 'india-city-dots',
  CITY_LABELS: 'india-major-cities',
  WIREFRAME: 'layer-wireframe',
  BASIN_BOUNDARY: 'layer-basin-boundary',
} as const;

// The bottom dock is about 260px tall. Pitch plus terrain elevation push
// Tamil Nadu under it when the inset is only 215, so the frame sits higher.
const INDIA_FRAME_PADDING = { top: 65, bottom: 460, left: 60, right: 230 };

const RIPPLE_MS = 520;

interface StoredField {
  values: Float32Array | null;
  colorChannel: WeatherChannelId;
  range?: ValueRange;
  telemetryChannel: WeatherChannelId;
}

function India3DMapComponent({
  onController,
  onFpsUpdate,
  onInspect,
  onViewChange,
  onCustomShockPick,
  onCascadeCellsReady,
  onCascadeTowerClick,
  hoverTextRef,
}: India3DMapProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);

  // State tracked in refs to avoid React re-renders
  const maskModeRef = useRef<MaskMode>('india');
  const channelRef = useRef<WeatherChannelId>('tp');
  const opacityRef = useRef(0.82);
  const exaggerationRef = useRef<number>(MAP_VIEW_CONFIG.DEFAULT_EXAGGERATION);
  const wireframeRef = useRef(false);
  const windEnabledRef = useRef(true);
  const metricsRef = useRef<MapMetrics>({
    mapCreateCount: 0,
    mapComponentRenderCount: 0,
    lastGridRenderMs: 0,
    activeChannel: 'tp',
    activeMask: 'india',
    wireframeVisible: false,
    windEnabled: true,
    lastCursor: null,
  });

  // FPS tracking
  const fpsRef = useRef({ count: 0, last: performance.now() });

  const colorEngineRef = useRef(createGridColorEngine());
  const windEngineRef = useRef(createWindParticleEngine(1200));
  const shockOverlayEngineRef = useRef(createShockOverlayEngine());
  const customShockModeRef = useRef(false);
  const cascadeActiveRef = useRef(false);
  const cascadeCollectionRef = useRef<CascadeTowerCollection | null>(null);
  const inspectMarkerRef = useRef<maplibregl.Marker | null>(null);
  const onCustomShockPickRef = useRef(onCustomShockPick);
  onCustomShockPickRef.current = onCustomShockPick;
  const onCascadeCellsReadyRef = useRef(onCascadeCellsReady);
  onCascadeCellsReadyRef.current = onCascadeCellsReady;
  const onCascadeTowerClickRef = useRef(onCascadeTowerClick);
  onCascadeTowerClickRef.current = onCascadeTowerClick;
  const edgeFadeRef = useRef<Uint8Array | null>(null);
  const indiaMaskRef = useRef<Uint8Array | null>(null);
  const placesRef = useRef<ReturnType<typeof preparePlaces>>([]);
  const publishGenRef = useRef(0);
  const liveRef = useRef<StoredField | null>(null);
  const rippleTokenRef = useRef(0);

  // Store GeoJSON refs loaded from public/
  const indiaGeoJsonRef = useRef<GeoJSON.FeatureCollection | null>(null);

  // ─── Fallback procedural canvas for offline / tile-load failure ──────────────
  const drawFallbackCanvas = useCallback(() => {
    const eng = colorEngineRef.current;
    // Draw a simple India-shaped outline procedurally using the ERA5 domain fill
    const ctx = (eng.canvas as HTMLCanvasElement).getContext?.('2d');
    if (!ctx) return;
    ctx.clearRect(0, 0, 360, 320);
    ctx.strokeStyle = 'rgba(0,240,255,0.5)';
    ctx.lineWidth = 1;
    // Grid lines as fallback indicator
    for (let i = 0; i <= 32; i++) {
      const y = (i / 32) * 320;
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(360, y); ctx.stroke();
    }
    for (let j = 0; j <= 36; j++) {
      const x = (j / 36) * 360;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 320); ctx.stroke();
    }
  }, []);

  // ─── Grid + wind update helpers ───────────────────────────────────────────────
  const syncClip = useCallback((mode: MaskMode) => {
    if (!edgeFadeRef.current) edgeFadeRef.current = buildEdgeFade();
    const engine = colorEngineRef.current;
    if (mode === 'india') engine.setClip(indiaMaskRef.current, true);
    else engine.setClip(edgeFadeRef.current, false);
  }, []);

  const publishCanvases = useCallback((map: maplibregl.Map) => {
    // isStyleLoaded() stays false while satellite tiles are in flight, which
    // used to drop the first forecast upload and leave the drape empty.
    const weather = map.getSource(SRC.WEATHER) as maplibregl.CanvasSource | undefined;
    if (!weather) return;
    const token = ++publishGenRef.current;
    const wind = map.getSource(SRC.WIND) as maplibregl.CanvasSource | undefined;
    const shockOv = map.getSource(SRC.SHOCK_OVERLAY) as maplibregl.CanvasSource | undefined;
    // Two drawn frames. The first can still sample the canvas from before this
    // paint; the second rebuilds the drape from the flushed bitmap, then pauses
    // so pan and zoom do not upload the texture again.
    const kick = () => {
      if (token !== publishGenRef.current) return;
      invalidateTerrainDrape(map);
      weather.play();
      wind?.play();
      shockOv?.play();
    };
    kick();
    map.once('render', () => {
      if (token !== publishGenRef.current) return;
      kick();
      map.once('render', () => {
        if (token !== publishGenRef.current) return;
        weather?.pause();
        wind?.pause();
        shockOv?.pause();
      });
    });
  }, []);

  const paintField = useCallback((
    map: maplibregl.Map,
    values: Float32Array | null,
    colorChannel: WeatherChannelId,
    range: ValueRange | undefined,
    ripple: boolean,
  ) => {
    const eng = colorEngineRef.current;
    syncClip(maskModeRef.current);
    if (!ripple) {
      rippleTokenRef.current += 1;
      const ms = eng.updateWeatherGrid(values, colorChannel, 1, range);
      metricsRef.current.lastGridRenderMs = ms;
      if (window.__MONSOON_MAP_METRICS__) window.__MONSOON_MAP_METRICS__.lastGridRenderMs = ms;
      publishCanvases(map);
      return;
    }

    const before = eng.snapshot();
    const ms = eng.updateWeatherGrid(values, colorChannel, 1, range);
    const after = eng.snapshot();
    metricsRef.current.lastGridRenderMs = ms;
    if (window.__MONSOON_MAP_METRICS__) window.__MONSOON_MAP_METRICS__.lastGridRenderMs = ms;
    const token = rippleTokenRef.current + 1;
    rippleTokenRef.current = token;
    const started = performance.now();

    const step = (now: number) => {
      if (token !== rippleTokenRef.current) return;
      const t = Math.min(1, (now - started) / RIPPLE_MS);
      const eased = 1 - (1 - t) ** 3;
      if (t >= 1) eng.paint(after);
      else eng.paintRipple(before, after, eased);
      publishCanvases(map);
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }, [publishCanvases, syncClip]);

  const refreshWeatherCanvas = useCallback((map: maplibregl.Map) => {
    const live = liveRef.current;
    if (live) {
      paintField(map, live.values, live.colorChannel, live.range, false);
      return;
    }
    paintField(map, null, 'terrain', undefined, false);
  }, [paintField]);

  const refreshMask = useCallback((map: maplibregl.Map) => {
    const mode = maskModeRef.current;
    const indiaGeoJson = indiaGeoJsonRef.current ?? {
      type: 'FeatureCollection' as const,
      features: [],
    };

    const maskFC = buildInvertedMaskFeature(mode, indiaGeoJson);
    const veilFC = buildOceanVeilFeature(mode, undefined, indiaGeoJson);

    const maskSrc = map.getSource(SRC.MASK) as maplibregl.GeoJSONSource | undefined;
    maskSrc?.setData(maskFC);

    const veilSrc = map.getSource(SRC.OCEAN_VEIL) as maplibregl.GeoJSONSource | undefined;
    veilSrc?.setData(veilFC);

    // Show/hide basin boundary
    const basinVisible = mode === 'basin' ? 'visible' : 'none';
    if (map.getLayer(LYR.BASIN_BOUNDARY)) {
      map.setLayoutProperty(LYR.BASIN_BOUNDARY, 'visibility', basinVisible);
    }
  }, []);

  // ─── Main map setup ───────────────────────────────────────────────────────────
  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    metricsRef.current.mapCreateCount++;
    metricsRef.current.mapComponentRenderCount++;
    if (!window.__MONSOON_MAP_METRICS__) window.__MONSOON_MAP_METRICS__ = metricsRef.current;

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: {
        version: 8,
        sources: {},
        layers: [],
        glyphs: 'https://demotiles.maplibre.org/font/{fontstack}/{range}.pbf',
      },
      minZoom: MAP_VIEW_CONFIG.MIN_ZOOM,
      maxZoom: MAP_VIEW_CONFIG.MAX_ZOOM,
      maxBounds: MAP_VIEW_CONFIG.MAX_BOUNDS as LngLatBoundsLike,
      maxPitch: MAP_VIEW_CONFIG.MAX_PITCH,
      pitch: MAP_VIEW_CONFIG.INITIAL_PITCH,
      bearing: MAP_VIEW_CONFIG.INITIAL_BEARING,
      attributionControl: { compact: true },
    });

    mapRef.current = map;

    // ─── Load GeoJSON ──────────────────────────────────────────────────────────
    const adoptIndia = (json: GeoJSON.FeatureCollection | null) => {
      indiaGeoJsonRef.current = json;
      if (!json) return;
      indiaMaskRef.current = rasterizeIndiaMask(json);
      placesRef.current = preparePlaces(json);
      const collection = buildCascadeTowerFootprints(json);
      cascadeCollectionRef.current = collection;
      onCascadeCellsReadyRef.current?.(collection);
      const live = mapRef.current;
      if (!live || !live.isStyleLoaded() || !live.getSource(SRC.INDIA_BORDER)) return;
      refreshMask(live);
      (live.getSource(SRC.INDIA_BORDER) as maplibregl.GeoJSONSource).setData(json);
      (live.getSource(SRC.CASCADE_TOWERS) as maplibregl.GeoJSONSource | undefined)?.setData(collection.geojson);
      refreshWeatherCanvas(live);
    };

    fetch('/india_official.geojson')
      .then((r) => r.ok ? r.json() : null)
      .then((json: GeoJSON.FeatureCollection | null) => adoptIndia(json))
      .catch(() => { indiaGeoJsonRef.current = null; });

    // Pitched terrain will not zoom out past the camera-altitude limit, and
    // fitBounds padding is dropped. A center south of the geographic middle
    // lifts Tamil Nadu above the dock while Kashmir stays under the top bar.
    const frameIndia = (pitch: number, _duration: number) => {
      void _duration;
      map.jumpTo({
        center: [82.2, 15.2],
        zoom: pitch > 5 ? 4.2 : 3.9,
        pitch,
        bearing: 0,
      });
    };

    // ─── Map load ─────────────────────────────────────────────────────────────
    map.on('load', () => {
      // 1. Esri satellite raster
      map.addSource(SRC.SATELLITE, {
        type: 'raster',
        tiles: [ESRI_TILES],
        tileSize: 256,
        attribution: '© Esri, Maxar, Earthstar Geographics',
      });
      map.addLayer({
        id: LYR.SATELLITE,
        type: 'raster',
        source: SRC.SATELLITE,
        paint: {
          'raster-brightness-min': 0.15,
          'raster-brightness-max': 1,
          'raster-contrast': 0.18,
          'raster-saturation': 0.25,
        },
      });

      // 2. AWS Terrarium DEM. maxzoom 7 keeps the mesh light while pitched.
      map.addSource(SRC.TERRAIN_DEM, {
        type: 'raster-dem',
        tiles: [AWS_TILES],
        tileSize: 512,
        maxzoom: 7,
        encoding: 'terrarium',
        attribution: 'Terrain: AWS Open Data',
      });
      map.setTerrain({ source: SRC.TERRAIN_DEM, exaggeration: exaggerationRef.current });

      // 3. Hillshade
      map.addLayer({
        id: LYR.HILLSHADE,
        type: 'hillshade',
        source: SRC.TERRAIN_DEM,
        paint: {
          'hillshade-shadow-color': '#0a0f1a',
          'hillshade-highlight-color': '#e8f4f8',
          'hillshade-accent-color': '#1e3a5f',
          'hillshade-exaggeration': 0.42,
          'hillshade-illumination-direction': 335,
        },
      });

      // 4. Sky / atmosphere
      map.setSky({
        'sky-color': '#0d1b3e',
        'sky-horizon-blend': 0.5,
        'horizon-color': '#0a2744',
        'horizon-fog-blend': 0.3,
        'fog-color': '#061020',
        'fog-ground-blend': 0.6,
      });

      // 5. Dark space mask
      const indiaGeoJson = indiaGeoJsonRef.current ?? { type: 'FeatureCollection', features: [] };
      map.addSource(SRC.MASK, {
        type: 'geojson',
        data: buildInvertedMaskFeature('india', indiaGeoJson as GeoJSON.FeatureCollection),
      });
      map.addLayer({
        id: LYR.MASK_FILL,
        type: 'fill',
        source: SRC.MASK,
        paint: { 'fill-color': '#050811', 'fill-opacity': 0.65 },
      });

      // 8. Ocean veil
      map.addSource(SRC.OCEAN_VEIL, {
        type: 'geojson',
        data: buildOceanVeilFeature('india', undefined, indiaGeoJson as GeoJSON.FeatureCollection),
      });
      map.addLayer({
        id: LYR.OCEAN_VEIL,
        type: 'fill',
        source: SRC.OCEAN_VEIL,
        paint: { 'fill-color': '#050811', 'fill-opacity': 0.08 },
      });

      // Weather sits above the mask so the colour field covers land and the seas.
      const canvasCorners: [[number, number], [number, number], [number, number], [number, number]] = [
        [INDIA_GRID.bounds.lonMin, INDIA_GRID.bounds.latMax],
        [INDIA_GRID.bounds.lonMax, INDIA_GRID.bounds.latMax],
        [INDIA_GRID.bounds.lonMax, INDIA_GRID.bounds.latMin],
        [INDIA_GRID.bounds.lonMin, INDIA_GRID.bounds.latMin],
      ];
      const weatherCanvas = colorEngineRef.current.canvas;
      map.addSource(SRC.WEATHER, {
        type: 'canvas',
        canvas: weatherCanvas,
        coordinates: canvasCorners,
        animate: false,
      });
      map.addLayer({
        id: LYR.WEATHER,
        type: 'raster',
        source: SRC.WEATHER,
        paint: { 'raster-opacity': opacityRef.current, 'raster-fade-duration': 0 },
      });

      const windCanvas = windEngineRef.current.canvas;
      map.addSource(SRC.WIND, {
        type: 'canvas',
        canvas: windCanvas,
        coordinates: canvasCorners,
        animate: false,
      });
      map.addLayer({
        id: LYR.WIND,
        type: 'raster',
        source: SRC.WIND,
        paint: {
          'raster-opacity': 0.85,
          'raster-fade-duration': 0,
          'raster-resampling': 'nearest',
        },
      });

      const shockOverlayCanvas = shockOverlayEngineRef.current.canvas;
      map.addSource(SRC.SHOCK_OVERLAY, {
        type: 'canvas',
        canvas: shockOverlayCanvas,
        coordinates: canvasCorners,
        animate: false,
      });
      map.addLayer({
        id: LYR.SHOCK_OVERLAY,
        type: 'raster',
        source: SRC.SHOCK_OVERLAY,
        paint: {
          'raster-opacity': 1,
          'raster-fade-duration': 0,
        },
      });

      // Borders and cities sit above the heatmap so India's shape stays readable.
      map.addSource(SRC.INDIA_BORDER, {
        type: 'geojson',
        data: indiaGeoJson as GeoJSON.FeatureCollection,
      });
      map.addLayer({
        id: LYR.STATE_BORDER,
        type: 'line',
        source: SRC.INDIA_BORDER,
        filter: ['==', ['get', 'kind'], 'state'],
        paint: { 'line-color': 'rgba(255, 255, 255, 0.35)', 'line-width': 1 },
      });
      map.addLayer({
        id: LYR.COAST_GLOW,
        type: 'line',
        source: SRC.INDIA_BORDER,
        filter: ['==', ['get', 'kind'], 'national'],
        paint: {
          'line-color': '#00F0FF',
          'line-width': 3.5,
          'line-blur': 2,
          'line-opacity': 0.55,
        },
      });
      map.addLayer({
        id: LYR.COAST_CORE,
        type: 'line',
        source: SRC.INDIA_BORDER,
        filter: ['==', ['get', 'kind'], 'national'],
        paint: { 'line-color': '#E0FFFF', 'line-width': 1.6, 'line-opacity': 0.95 },
      });
      map.addSource(SRC.CASCADE_TOWERS, {
        type: 'geojson',
        data: cascadeCollectionRef.current?.geojson ?? { type: 'FeatureCollection', features: [] },
      });
      map.addLayer({
        id: LYR.CASCADE_TOWERS,
        type: 'fill-extrusion',
        source: SRC.CASCADE_TOWERS,
        layout: { visibility: 'none' },
        paint: {
          'fill-extrusion-height': ['get', 'height'],
          'fill-extrusion-base': 0,
          'fill-extrusion-color': ['get', 'color'],
          'fill-extrusion-opacity': 0.88,
          'fill-extrusion-vertical-gradient': true,
          'fill-extrusion-height-transition': { duration: 80, delay: 0 },
          'fill-extrusion-color-transition': { duration: 80, delay: 0 },
        },
      });
      map.addSource(SRC.CASCADE_SELECTED, {
        type: 'geojson',
        data: { type: 'FeatureCollection', features: [] },
      });
      map.addLayer({
        id: LYR.CASCADE_SELECTED,
        type: 'line',
        source: SRC.CASCADE_SELECTED,
        layout: { visibility: 'none' },
        paint: {
          'line-color': '#E0FFFF',
          'line-width': 2.5,
          'line-opacity': 0.95,
        },
      });
      map.addSource(SRC.CITIES, {
        type: 'geojson',
        data: cityCollection(),
      });
      map.addLayer({
        id: LYR.CITY_DOTS,
        type: 'circle',
        source: SRC.CITIES,
        paint: {
          'circle-radius': 4.5,
          'circle-color': '#E0FFFF',
          'circle-stroke-width': 3,
          'circle-stroke-color': 'rgba(0, 240, 255, 0.55)',
        },
      });
      map.addLayer({
        id: LYR.CITY_LABELS,
        type: 'symbol',
        source: SRC.CITIES,
        layout: {
          'text-field': ['get', 'name'],
          'text-font': ['Open Sans Regular'],
          'text-size': 13,
          'text-offset': [0, 0.85],
          'text-anchor': 'top',
          'text-allow-overlap': true,
        },
        paint: {
          'text-color': '#E0FFFF',
          'text-halo-color': '#041018',
          'text-halo-width': 1.4,
        },
      });

      // 10. ERA5 wireframe grid (initially hidden)
      map.addSource(SRC.WIREFRAME, {
        type: 'geojson',
        data: buildEra5WireframeGeoJson(),
      });
      map.addLayer({
        id: LYR.WIREFRAME,
        type: 'line',
        source: SRC.WIREFRAME,
        layout: { visibility: 'none' },
        paint: {
          'line-color': '#00F0FF',
          'line-width': 0.4,
          'line-opacity': 0.35,
        },
      });

      // 11. Basin boundary box
      map.addSource(SRC.BASIN_BOUNDARY, {
        type: 'geojson',
        data: buildBasinBoundaryGeoJson(),
      });
      map.addLayer({
        id: LYR.BASIN_BOUNDARY,
        type: 'line',
        source: SRC.BASIN_BOUNDARY,
        layout: { visibility: 'none' },
        paint: {
          'line-color': '#00F0FF',
          'line-width': 2,
          'line-opacity': 0.7,
          'line-dasharray': [4, 2],
        },
      });

      const syncTerrain = (pitch: number) => {
        if (pitch <= 5) {
          if (map.getTerrain()) map.setTerrain(null);
          return;
        }
        map.setTerrain({ source: SRC.TERRAIN_DEM, exaggeration: exaggerationRef.current });
      };

      frameIndia(MAP_VIEW_CONFIG.INITIAL_PITCH, MAP_VIEW_CONFIG.INITIAL_DURATION_MS);
      // Terrain elevation shifts the camera after the first fit. Reframe once
      // the mesh has settled so Kanyakumari stays above the dock.
      let framedOnTerrain = false;
      map.on('idle', () => {
        if (framedOnTerrain || !map.getTerrain()) return;
        framedOnTerrain = true;
        frameIndia(map.getPitch() > 5 ? MAP_VIEW_CONFIG.INITIAL_PITCH : 0, 600);
      });

      refreshWeatherCanvas(map);
      if (liveRef.current) {
        publishCanvases(map);
      }

      const dot = document.createElement('div');
      dot.style.cssText = 'width:10px;height:10px;border-radius:999px;background:#00F0FF;box-shadow:0 0 8px #00F0FF;border:1.5px solid #E0FFFF;';
      const marker = new maplibregl.Marker({ element: dot, anchor: 'center' });
      inspectMarkerRef.current = marker;

      const cellAt = (lng: number, lat: number) => {
        const { lonMin, latMin, resolutionDeg, lonCount, latCount } = INDIA_GRID;
        const latIdx = Math.round((lat - latMin) / resolutionDeg);
        const lonIdx = Math.round((lng - lonMin) / resolutionDeg);
        if (latIdx < 0 || latIdx >= latCount || lonIdx < 0 || lonIdx >= lonCount) return null;
        return { latIdx, lonIdx };
      };

      map.on('mousemove', (event) => {
        const hit = cellAt(event.lngLat.lng, event.lngLat.lat);
        const label = hoverTextRef?.current;
        if (!hit) {
          if (label) {
            label.textContent = '';
            label.classList.add('hidden');
          }
          return;
        }
        const ch = channelRef.current;
        let value: number | null = null;
        if (ch !== 'terrain') {
          const liveValues = liveRef.current?.values;
          if (liveValues) value = liveValues[hit.latIdx * INDIA_GRID.lonCount + hit.lonIdx];
        }
        const unit = CHANNEL_METADATA.find((meta) => meta.id === ch)?.unit ?? '';
        const prefix = liveRef.current?.colorChannel === 'delta_shock' ? 'Δ ' : '';
        const valueText = value === null || !unit ? '' : ` · ${prefix}${value.toFixed(1)} ${unit}`;
        if (label) {
          label.classList.remove('hidden');
          label.textContent = `Lat ${event.lngLat.lat.toFixed(2)}°N · Lon ${event.lngLat.lng.toFixed(2)}°E${valueText}`;
        }
        const telemetry: CursorTelemetry = {
          latIdx: hit.latIdx,
          lonIdx: hit.lonIdx,
          lat: event.lngLat.lat,
          lon: event.lngLat.lng,
          value,
          channel: ch,
        };
        metricsRef.current.lastCursor = telemetry;
        if (window.__MONSOON_MAP_METRICS__) window.__MONSOON_MAP_METRICS__.lastCursor = telemetry;
      });

      map.on('click', (event) => {
        if (customShockModeRef.current) {
          const { lat, lng } = event.lngLat;
          if (
            lat >= INDIA_GRID.bounds.latMin &&
            lat <= INDIA_GRID.bounds.latMax &&
            lng >= INDIA_GRID.bounds.lonMin &&
            lng <= INDIA_GRID.bounds.lonMax
          ) {
            onCustomShockPickRef.current?.(lat, lng);
          }
          return;
        }
        const hit = cellAt(event.lngLat.lng, event.lngLat.lat);
        if (!hit) return;

        if (cascadeActiveRef.current) {
          const features = map.queryRenderedFeatures(event.point, { layers: [LYR.CASCADE_TOWERS] });
          let targetCell = cascadeCollectionRef.current?.cells.find(
            (c) => c.latIdx === hit.latIdx && c.lonIdx === hit.lonIdx,
          );
          if (features.length > 0 && features[0].properties?.cellIndex !== undefined) {
            const idx = Number(features[0].properties.cellIndex);
            targetCell = cascadeCollectionRef.current?.cells.find((c) => c.cellIndex === idx) ?? targetCell;
          }
          if (targetCell) {
            onCascadeTowerClickRef.current?.({
              cellIndex: targetCell.cellIndex,
              latIdx: targetCell.latIdx,
              lonIdx: targetCell.lonIdx,
              lat: targetCell.lat,
              lon: targetCell.lon,
              elevM: targetCell.elevM,
              place: placeName(placesRef.current, targetCell.lon, targetCell.lat),
            });
          }
          return;
        }

        marker.setLngLat(event.lngLat).addTo(map);
        onInspect?.({
          lat: event.lngLat.lat,
          lon: event.lngLat.lng,
          latIdx: hit.latIdx,
          lonIdx: hit.lonIdx,
          place: placeName(placesRef.current, event.lngLat.lng, event.lngLat.lat),
        });
      });

      map.on('pitch', () => {
        syncTerrain(map.getPitch());
      });
      map.on('pitchend', () => {
        const pitch = Math.round(map.getPitch());
        onViewChange?.({ pitch, is3D: pitch > 5 });
      });
    });

    map.on('render', () => {
      fpsRef.current.count++;
      const now = performance.now();
      const elapsed = now - fpsRef.current.last;
      if (elapsed >= 1000) {
        const fps = Math.round(fpsRef.current.count / (elapsed / 1000));
        fpsRef.current.count = 0;
        fpsRef.current.last = now;
        onFpsUpdate?.(fps);
      }
      const counter = window as unknown as { __MONSOON_FRAMES?: number };
      counter.__MONSOON_FRAMES = (counter.__MONSOON_FRAMES ?? 0) + 1;
    });

    // ─── Tile error handler (offline safety net) ──────────────────────────────
    map.on('error', (e) => {
      if ((e as unknown as { error?: { message?: string } }).error?.message?.includes('tiles')) {
        drawFallbackCanvas();
      }
    });

    // ─── Build controller ─────────────────────────────────────────────────────
    const ctrl: MapController = {
      setChannel(channel) {
        channelRef.current = channel;
        metricsRef.current.activeChannel = channel;
        if (window.__MONSOON_MAP_METRICS__) window.__MONSOON_MAP_METRICS__.activeChannel = channel;
        if (channel === 'terrain') {
          liveRef.current = null;
          paintField(map, null, 'terrain', undefined, false);
        }
      },
      setOpacity(opacity) {
        opacityRef.current = opacity;
        if (map.getLayer(LYR.WEATHER)) {
          map.setPaintProperty(LYR.WEATHER, 'raster-opacity', opacity);
        }
        invalidateTerrainDrape(map);
        map.triggerRepaint();
      },
      setLiveField(field: LiveField) {
        channelRef.current = field.telemetryChannel;
        metricsRef.current.activeChannel = field.telemetryChannel;
        if (window.__MONSOON_MAP_METRICS__) {
          window.__MONSOON_MAP_METRICS__.activeChannel = field.telemetryChannel;
        }
        colorEngineRef.current.setDeltaSource(field.telemetryChannel);
        liveRef.current = {
          values: field.values,
          colorChannel: field.colorChannel,
          range: field.range,
          telemetryChannel: field.telemetryChannel,
        };
        if (field.u10 && field.v10) {
          windEngineRef.current.updateWindFields(field.u10, field.v10);
        }
        paintField(map, field.values, field.colorChannel, field.range, false);
      },
      setShockOverlay(overlay: ShockOverlayState | null) {
        shockOverlayEngineRef.current.render(overlay);
        const src = map.getSource(SRC.SHOCK_OVERLAY) as maplibregl.CanvasSource | undefined;
        if (src) {
          invalidateTerrainDrape(map);
          src.play();
          map.once('render', () => src.pause());
        }
      },
      setCustomShockMode(enabled: boolean) {
        customShockModeRef.current = enabled;
        map.getCanvas().style.cursor = enabled ? 'crosshair' : '';
        if (enabled) inspectMarkerRef.current?.remove();
      },
      setCascadeActive(active: boolean) {
        cascadeActiveRef.current = active;
        if (active) {
          inspectMarkerRef.current?.remove();
          if (!map.getTerrain()) {
            map.setTerrain({ source: SRC.TERRAIN_DEM, exaggeration: exaggerationRef.current });
          }
          map.easeTo({
            pitch: 54,
            bearing: -10,
            zoom: Math.max(map.getZoom(), 4.65),
            duration: 900,
          });
          onViewChange?.({ pitch: 54, is3D: true });
          if (map.getLayer(LYR.WEATHER)) {
            map.setPaintProperty(LYR.WEATHER, 'raster-opacity', 0.18);
          }
          if (map.getLayer(LYR.CASCADE_TOWERS)) {
            map.setLayoutProperty(LYR.CASCADE_TOWERS, 'visibility', 'visible');
          }
          if (map.getLayer(LYR.CASCADE_SELECTED)) {
            map.setLayoutProperty(LYR.CASCADE_SELECTED, 'visibility', 'visible');
          }
        } else {
          if (map.getLayer(LYR.WEATHER)) {
            map.setPaintProperty(LYR.WEATHER, 'raster-opacity', opacityRef.current);
          }
          if (map.getLayer(LYR.CASCADE_TOWERS)) {
            map.setLayoutProperty(LYR.CASCADE_TOWERS, 'visibility', 'none');
          }
          if (map.getLayer(LYR.CASCADE_SELECTED)) {
            map.setLayoutProperty(LYR.CASCADE_SELECTED, 'visibility', 'none');
          }
        }
      },
      updateCascadeTowers(fc: GeoJSON.FeatureCollection) {
        (map.getSource(SRC.CASCADE_TOWERS) as maplibregl.GeoJSONSource | undefined)?.setData(fc);
      },
      setSelectedCascadeCell(cellIndex: number | null) {
        const src = map.getSource(SRC.CASCADE_SELECTED) as maplibregl.GeoJSONSource | undefined;
        if (!src) return;
        if (cellIndex === null || !cascadeCollectionRef.current) {
          src.setData({ type: 'FeatureCollection', features: [] });
          return;
        }
        const feat = cascadeCollectionRef.current.geojson.features.find(
          (f) => f.properties?.cellIndex === cellIndex,
        );
        src.setData({
          type: 'FeatureCollection',
          features: feat ? [feat] : [],
        });
      },
      setExaggeration(exaggeration) {
        exaggerationRef.current = exaggeration;
        if (map.getPitch() > 5) {
          map.setTerrain({ source: SRC.TERRAIN_DEM, exaggeration });
        }
      },
      setPitch(pitch) {
        map.jumpTo({ pitch });
        if (pitch <= 5) {
          if (map.getTerrain()) map.setTerrain(null);
        } else if (!map.getTerrain()) {
          map.setTerrain({ source: SRC.TERRAIN_DEM, exaggeration: exaggerationRef.current });
        }
      },
      toggle2D3D() {
        const next = map.getPitch() > 5 ? 0 : MAP_VIEW_CONFIG.INITIAL_PITCH;
        map.easeTo({ pitch: next, duration: 450 });
      },
      setMaskMode(mode) {
        maskModeRef.current = mode;
        metricsRef.current.activeMask = mode;
        if (window.__MONSOON_MAP_METRICS__) window.__MONSOON_MAP_METRICS__.activeMask = mode;
        syncClip(mode);
        refreshMask(map);
        refreshWeatherCanvas(map);
      },
      setWireframeVisible(visible) {
        wireframeRef.current = visible;
        metricsRef.current.wireframeVisible = visible;
        if (window.__MONSOON_MAP_METRICS__) window.__MONSOON_MAP_METRICS__.wireframeVisible = visible;
        if (map.getLayer(LYR.WIREFRAME)) {
          map.setLayoutProperty(LYR.WIREFRAME, 'visibility', visible ? 'visible' : 'none');
        }
      },
      setWindEnabled(enabled) {
        windEnabledRef.current = enabled;
        metricsRef.current.windEnabled = enabled;
        if (window.__MONSOON_MAP_METRICS__) window.__MONSOON_MAP_METRICS__.windEnabled = enabled;
        windEngineRef.current.setEnabled(enabled);
        if (map.getLayer(LYR.WIND)) {
          map.setLayoutProperty(LYR.WIND, 'visibility', enabled ? 'visible' : 'none');
        }
        if (enabled) publishCanvases(map);
      },
      zoomIn() { map.zoomIn({ duration: 300 }); },
      zoomOut() { map.zoomOut({ duration: 300 }); },
      resetNorthView() {
        const pitch = map.getPitch() > 5 ? MAP_VIEW_CONFIG.INITIAL_PITCH : 0;
        frameIndia(pitch, 800);
      },
      flyToPreset(presetId: FlyToPresetId) {
        const preset = MAP_PRESETS.find((p) => p.id === presetId);
        if (!preset) return;
        if (preset.id === 'all_india') {
          const pitch = map.getPitch() > 5 ? MAP_VIEW_CONFIG.INITIAL_PITCH : 0;
          frameIndia(pitch, 800);
          return;
        }
        if (preset.bounds) {
          map.fitBounds(preset.bounds as LngLatBoundsLike, {
            padding: INDIA_FRAME_PADDING,
            pitch: preset.pitch,
            bearing: preset.bearing,
            duration: 800,
          });
        } else {
          map.flyTo({
            center: preset.center,
            zoom: preset.zoom,
            pitch: preset.pitch,
            bearing: preset.bearing,
            duration: 1800,
          });
        }
      },
    };

    onController?.(ctrl);

    return () => {
      windEngineRef.current.dispose();
      map.remove();
      mapRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div ref={containerRef} style={{ width: '100%', height: '100%' }} />
  );
}

export const India3DMap = memo(India3DMapComponent);






