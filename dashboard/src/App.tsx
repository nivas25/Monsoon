import { useState, useCallback, useRef, useEffect, useMemo } from 'react';
import {
  Activity,
  Boxes,
  ChevronRight,
  CloudRain,
  Crosshair,
  Droplets,
  Gauge,
  Globe,
  Grid3X3,
  Layers,
  Mountain,
  Pause,
  Play,
  RotateCcw,
  Thermometer,
  Wind,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { CascadeAnalyticsPanel } from '@/components/CascadeAnalyticsPanel';
import { CustomShockPopover } from '@/components/CustomShockPopover';
import { India3DMap } from '@/components/India3DMap';
import {
  computeCascadeDeltaScaleMax,
  computeRolloutCascadeSeries,
  updateCascadeTowersGeoJson,
  type CascadeTowerCollection,
} from '@/engine/gridCascadePhysics';
import { Badge } from '@/components/ui/badge';
import { GlassPanel } from '@/components/ui/glass-panel';
import { Slider } from '@/components/ui/slider';
import { checkHealth, runSimulation } from '@/lib/api';
import { CHANNEL_METADATA, INDIA_GRID, MAP_PRESETS, MAP_VIEW_CONFIG } from '@/lib/constants';
import {
  DELTA_RANGE,
  FORECAST_DOY,
  FORECAST_STEPS,
  SHOCK_BOX,
  blendGrids,
  buildCustomPerturbationTensor,
  buildPerturbationTensor,
  computeDynamicDeltaRange,
  deltaLegendColors,
  displayGrids,
  doySincos,
  feelsLikeC,
  gridMean,
  gridPeak,
  isScalarChannel,
  scalarGrid,
  smoothstep,
  subtractGrids,
} from '@/lib/forecast';
import { buildInitialClimateState } from '@/lib/initStates';
import type {
  CascadeTowerSelection,
  CustomShockParams,
  FlyToPresetId,
  MapController,
  MapInspect,
  MapViewState,
  MaskMode,
  ShockOverlayState,
  SimulateRequest,
  SimulateResponse,
  WeatherChannelId,
} from '@/types/climate';

type ForecastShock = 'none' | 'warm_bay_of_bengal' | 'weak_arabian_wind' | 'custom';
type ForecastStatus = 'loading' | 'live' | 'error';
type PlaybackSpeed = 0.5 | 1 | 2;

const SECONDS_PER_DAY_1X = 1.4;
const SPEED_OPTIONS: PlaybackSpeed[] = [0.5, 1, 2];

const MASK_MODES: { id: MaskMode; label: string }[] = [
  { id: 'india', label: 'India Focus' },
  { id: 'basin', label: 'Monsoon Basin' },
  { id: 'satellite', label: 'Full Satellite' },
];

const SHOCKS: { id: ForecastShock; label: string }[] = [
  { id: 'none', label: 'Normal' },
  { id: 'warm_bay_of_bengal', label: 'Bay of Bengal' },
  { id: 'weak_arabian_wind', label: 'Arabian Sea' },
  { id: 'custom', label: 'Custom' },
];

const CHANNEL_ICON: Record<WeatherChannelId, typeof Mountain> = {
  terrain: Mountain,
  tp: CloudRain,
  t2m: Thermometer,
  tcwv: Droplets,
  msl: Gauge,
  wind: Wind,
  cascade: Boxes,
  delta_shock: Activity,
};

const VISIBLE_CHANNELS = CHANNEL_METADATA.filter((meta) => meta.id !== 'delta_shock');

const DEFAULT_CUSTOM_PARAMS: CustomShockParams = {
  lat: 16.5,
  lon: 78.5,
  radiusDeg: 5,
  dTempC: 3.0,
  dMoistPct: 25,
  dWindPct: 10,
  dPressHpa: -6,
};

function formatNumber(value: number, signed = false): string {
  const prefix = signed && value > 0 ? '+' : '';
  return `${prefix}${value.toFixed(1)}`;
}

function buildShockOverlay(
  shock: ForecastShock,
  dayFloat: number,
  customParams: CustomShockParams,
  simulating: boolean,
): ShockOverlayState | null {
  if (shock === 'none') return null;
  if (shock === 'warm_bay_of_bengal') {
    return {
      active: true,
      kind: 'warm_bay_of_bengal',
      label: 'BAY OF BENGAL',
      summary: '+3.0°C / +15% TCWV',
      box: SHOCK_BOX.warm_bay_of_bengal,
      dayFloat,
      simulating,
    };
  }
  if (shock === 'weak_arabian_wind') {
    return {
      active: true,
      kind: 'weak_arabian_wind',
      label: 'ARABIAN SEA',
      summary: '-40% WIND',
      box: SHOCK_BOX.weak_arabian_wind,
      dayFloat,
      simulating,
    };
  }
  return {
    active: true,
    kind: 'custom',
    label: 'CUSTOM',
    summary: `${customParams.dTempC >= 0 ? '+' : ''}${customParams.dTempC.toFixed(1)}°C / ${customParams.dMoistPct >= 0 ? '+' : ''}${customParams.dMoistPct}%`,
    center: {
      lat: customParams.lat,
      lon: customParams.lon,
      radiusDeg: customParams.radiusDeg,
    },
    dayFloat,
    simulating,
  };
}

export default function App() {
  const ctrlRef = useRef<MapController | null>(null);
  const initRef = useRef(buildInitialClimateState());
  const cacheRef = useRef(new Map<'none' | 'warm_bay_of_bengal' | 'weak_arabian_wind', SimulateResponse>());
  const inflightRef = useRef(new Map<string, Promise<SimulateResponse>>());
  const shockRef = useRef<ForecastShock>('none');
  const channelRef = useRef<WeatherChannelId>('tp');
  const loadAbortRef = useRef<AbortController | null>(null);
  const [reloadNonce, setReloadNonce] = useState(0);

  // Reusable typed-array scratch buffers for zero-GC 60-FPS sub-day blending
  const scratchSize = INDIA_GRID.latCount * INDIA_GRID.lonCount;
  const blendBaseRef = useRef(new Float32Array(scratchSize));
  const blendShockRef = useRef(new Float32Array(scratchSize));
  const diffBufRef = useRef(new Float32Array(scratchSize));
  const uBlendRef = useRef(new Float32Array(scratchSize));
  const vBlendRef = useRef(new Float32Array(scratchSize));

  const hoverTextRef = useRef<HTMLDivElement>(null);
  const [channel, setChannel] = useState<WeatherChannelId>('tp');
  channelRef.current = channel;
  const [opacity, setOpacity] = useState(0.82);
  const [exaggeration, setExaggeration] = useState(2.6);
  const [pitch, setPitch] = useState<number>(MAP_VIEW_CONFIG.INITIAL_PITCH);
  const [is3D, setIs3D] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState<PlaybackSpeed>(1);
  const [inspect, setInspect] = useState<MapInspect | null>(null);
  const [maskMode, setMaskMode] = useState<MaskMode>('india');
  const [wireframe, setWireframe] = useState(false);
  const [windEnabled, setWindEnabled] = useState(true);
  const [dayFloat, setDayFloat] = useState(1.0);
  const dayFloatRef = useRef(1.0);
  const lastCascadeTowerMsRef = useRef(0);
  const lastCascadeBaseplateMsRef = useRef(0);
  const [shock, setShock] = useState<ForecastShock>('none');
  const [diffMode, setDiffMode] = useState(true);
  const [status, setStatus] = useState<ForecastStatus>('loading');
  const [detail, setDetail] = useState('Running the 10-day forecast...');
  const [modelName, setModelName] = useState('Local model');
  const [inferenceMs, setInferenceMs] = useState<number | null>(null);
  const [baseline, setBaseline] = useState<SimulateResponse | null>(null);
  const [shockRoll, setShockRoll] = useState<SimulateResponse | null>(null);
  const [shockRollId, setShockRollId] = useState<ForecastShock | null>(null);
  const [readyShocks, setReadyShocks] = useState<ForecastShock[]>(['none']);
  const [controllerEpoch, setControllerEpoch] = useState(0);

  // Custom map-click shock state
  const [customPopoverOpen, setCustomPopoverOpen] = useState(false);
  const [customParams, setCustomParams] = useState<CustomShockParams>(DEFAULT_CUSTOM_PARAMS);
  const [customSimulating, setCustomSimulating] = useState(false);

  // 3D Grid Cascade ("Monsoon Scissors") state
  const [cascadeCollection, setCascadeCollection] = useState<CascadeTowerCollection | null>(null);
  const [selectedCascadeTower, setSelectedCascadeTower] = useState<CascadeTowerSelection | null>(null);

  const requestFor = useCallback((preset: 'none' | 'warm_bay_of_bengal' | 'weak_arabian_wind'): SimulateRequest => {
    const init = initRef.current;
    const last = init[init.length - 1];
    return {
      init_states: init,
      doy_sincos: doySincos(FORECAST_DOY),
      steps: FORECAST_STEPS,
      perturbation: preset === 'none' ? null : buildPerturbationTensor(preset, last, 1),
    };
  }, []);

  const fetchPreset = useCallback((preset: 'none' | 'warm_bay_of_bengal' | 'weak_arabian_wind', signal: AbortSignal) => {
    const cached = cacheRef.current.get(preset);
    if (cached) return Promise.resolve(cached);
    const pending = inflightRef.current.get(preset);
    if (pending) return pending;
    const task = runSimulation(
      requestFor(preset),
      signal,
    ).finally(() => {
      inflightRef.current.delete(preset);
    });
    inflightRef.current.set(preset, task);
    return task;
  }, [requestFor]);

  useEffect(() => {
    inflightRef.current.clear();
    const abort = new AbortController();
    loadAbortRef.current = abort;
    let cancelled = false;

    const load = async () => {
      setStatus('loading');
      setDetail('Running 10-day forecast...');
      try {
        const healthPromise = checkHealth(abort.signal).catch(() => null);
        const [health, base] = await Promise.all([healthPromise, fetchPreset('none', abort.signal)]);
        if (cancelled) return;
        cacheRef.current.set('none', base);
        setBaseline(base);
        setInferenceMs(base.inference_ms);
        setStatus('live');
        setModelName(health?.model_name ?? 'V1+DirectRegimeNet');
        setDetail('10-day live rollout');

        for (const preset of ['warm_bay_of_bengal', 'weak_arabian_wind'] as const) {
          if (cancelled) return;
          try {
            const result = await fetchPreset(preset, abort.signal);
            if (cancelled) return;
            cacheRef.current.set(preset, result);
            setReadyShocks((prev) => (prev.includes(preset) ? prev : [...prev, preset]));
            if (shockRef.current === preset) {
              setShockRoll(result);
              setShockRollId(preset);
            }
          } catch (err) {
            if (cancelled || abort.signal.aborted) return;
            setDetail(err instanceof Error ? err.message : 'Shock forecast failed');
          }
        }
      } catch (err) {
        if (cancelled || abort.signal.aborted) return;
        if (err instanceof DOMException && err.name === 'AbortError') return;
        setStatus('error');
        setBaseline(null);
        setDetail(err instanceof Error ? err.message : 'Model server unreachable');
      }
    };

    void load();
    return () => {
      cancelled = true;
      abort.abort();
    };
  }, [fetchPreset, reloadNonce]);

  // Pre-unpack all 10 days of baseline & shocked rollouts so 60-FPS blending has zero overhead
  const baseDays = useMemo(() => {
    if (!baseline) return null;
    return Array.from({ length: FORECAST_STEPS }, (_, idx) => displayGrids(baseline.rollout, idx));
  }, [baseline]);

  const shockDays = useMemo(() => {
    if (!shockRoll || shock === 'none' || shockRollId !== shock) return null;
    return Array.from({ length: FORECAST_STEPS }, (_, idx) => displayGrids(shockRoll.rollout, idx));
  }, [shockRoll, shockRollId, shock]);

  // Dynamic Δ Anomaly range adapted per channel & shock so waves are always vivid
  const dynamicDeltaRange = useMemo(() => {
    if (!isScalarChannel(channel)) return undefined;
    if (!baseDays || !shockDays) return DELTA_RANGE[channel];
    return computeDynamicDeltaRange(baseDays, shockDays, channel);
  }, [baseDays, shockDays, channel]);

  // 3D Grid Cascade 10-day series (All-India or clicked 3D tower)
  const cascadeBaseSeries = useMemo(() => {
    if (!baseline || !cascadeCollection) return null;
    return computeRolloutCascadeSeries(
      baseline.rollout,
      cascadeCollection.cells,
      selectedCascadeTower?.cellIndex ?? null,
    );
  }, [baseline, cascadeCollection, selectedCascadeTower]);

  const cascadeShockSeries = useMemo(() => {
    if (!shockRoll || shock === 'none' || shockRollId !== shock || !cascadeCollection) return null;
    return computeRolloutCascadeSeries(
      shockRoll.rollout,
      cascadeCollection.cells,
      selectedCascadeTower?.cellIndex ?? null,
    );
  }, [shockRoll, shockRollId, shock, cascadeCollection, selectedCascadeTower]);

  const cascadeDeltaScaleMax = useMemo(() => {
    if (!baseline || !shockRoll || shock === 'none' || shockRollId !== shock || !cascadeCollection) return 1.2;
    return computeCascadeDeltaScaleMax(baseline.rollout, shockRoll.rollout, cascadeCollection.cells);
  }, [baseline, shockRoll, shockRollId, shock, cascadeCollection]);

  // Paint a specific continuous dayFloat [1.0 .. 10.0] imperatively onto the MapLibre canvas
  const paintAtDayFloat = useCallback((tFloat: number) => {
    const ctrl = ctrlRef.current;
    if (!ctrl || !baseDays) return;

    const clamped = Math.max(1, Math.min(FORECAST_STEPS, tFloat));
    const overlay = buildShockOverlay(shock, clamped, customParams, customSimulating);
    ctrl.setShockOverlay(overlay);

    const idxA = Math.min(FORECAST_STEPS - 1, Math.max(0, Math.floor(clamped) - 1));
    const idxB = Math.min(FORECAST_STEPS - 1, idxA + 1);
    const alpha = idxA === idxB ? 0 : smoothstep(clamped - Math.floor(clamped));

    if (channel === 'cascade') {
      const nowMs = performance.now();
      const shouldUpdateTowers = !playing || nowMs - lastCascadeTowerMsRef.current >= 60;
      if (cascadeCollection && baseline && shouldUpdateTowers) {
        lastCascadeTowerMsRef.current = nowMs;
        const activeShockRoll =
          shock !== 'none' && shockRoll && shockRollId === shock ? shockRoll.rollout : null;
        const fc = updateCascadeTowersGeoJson(
          cascadeCollection,
          baseline.rollout,
          activeShockRoll,
          idxA,
          idxB,
          alpha,
          diffMode,
          cascadeDeltaScaleMax,
        );
        ctrl.updateCascadeTowers(fc);
      }
      // Throttle the subtle 0.18 surface baseplate drape so terrain FBO never stalls 3D towers
      if (!playing || nowMs - lastCascadeBaseplateMsRef.current >= 180) {
        lastCascadeBaseplateMsRef.current = nowMs;
        const gridA = baseDays[idxA];
        const gridB = baseDays[idxB];
        const activeDays = shockDays;
        const showDiff = Boolean(activeDays && diffMode);
        const baseInterp = blendGrids(gridA.tp, gridB.tp, alpha, blendBaseRef.current);
        const surfaceVals = showDiff && activeDays
          ? subtractGrids(
              blendGrids(activeDays[idxA].tp, activeDays[idxB].tp, alpha, blendShockRef.current),
              baseInterp,
              diffBufRef.current,
            )
          : activeDays
            ? blendGrids(activeDays[idxA].tp, activeDays[idxB].tp, alpha, blendShockRef.current)
            : baseInterp;
        const u10Field = blendGrids((activeDays ?? baseDays)[idxA].u10, (activeDays ?? baseDays)[idxB].u10, alpha, uBlendRef.current);
        const v10Field = blendGrids((activeDays ?? baseDays)[idxA].v10, (activeDays ?? baseDays)[idxB].v10, alpha, vBlendRef.current);
        ctrl.setLiveField({
          values: surfaceVals,
          colorChannel: showDiff ? 'delta_shock' : 'tp',
          range: showDiff ? DELTA_RANGE.tp : undefined,
          u10: u10Field,
          v10: v10Field,
          ripple: false,
          telemetryChannel: 'cascade',
        });
      }
      return;
    }

    if (channel === 'terrain') {
      ctrl.setChannel('terrain');
      return;
    }
    if (!isScalarChannel(channel)) return;

    const gridA = baseDays[idxA];
    const gridB = baseDays[idxB];

    const activeDays = shockDays;
    const showDiff = Boolean(activeDays && diffMode);

    let finalValues: Float32Array;
    let u10Field: Float32Array;
    let v10Field: Float32Array;

    if (showDiff && activeDays) {
      const baseInterp = blendGrids(
        scalarGrid(gridA, channel),
        scalarGrid(gridB, channel),
        alpha,
        blendBaseRef.current,
      );
      const shockInterp = blendGrids(
        scalarGrid(activeDays[idxA], channel),
        scalarGrid(activeDays[idxB], channel),
        alpha,
        blendShockRef.current,
      );
      finalValues = subtractGrids(shockInterp, baseInterp, diffBufRef.current);
      u10Field = blendGrids(activeDays[idxA].u10, activeDays[idxB].u10, alpha, uBlendRef.current);
      v10Field = blendGrids(activeDays[idxA].v10, activeDays[idxB].v10, alpha, vBlendRef.current);
    } else if (activeDays) {
      finalValues = blendGrids(
        scalarGrid(activeDays[idxA], channel),
        scalarGrid(activeDays[idxB], channel),
        alpha,
        blendShockRef.current,
      );
      u10Field = blendGrids(activeDays[idxA].u10, activeDays[idxB].u10, alpha, uBlendRef.current);
      v10Field = blendGrids(activeDays[idxA].v10, activeDays[idxB].v10, alpha, vBlendRef.current);
    } else {
      finalValues = blendGrids(
        scalarGrid(gridA, channel),
        scalarGrid(gridB, channel),
        alpha,
        blendBaseRef.current,
      );
      u10Field = blendGrids(gridA.u10, gridB.u10, alpha, uBlendRef.current);
      v10Field = blendGrids(gridA.v10, gridB.v10, alpha, vBlendRef.current);
    }

    ctrl.setLiveField({
      values: finalValues,
      colorChannel: showDiff ? 'delta_shock' : channel,
      range: showDiff ? (dynamicDeltaRange ?? DELTA_RANGE[channel]) : undefined,
      u10: u10Field,
      v10: v10Field,
      ripple: false,
      telemetryChannel: channel,
    });
  }, [baseDays, shockDays, channel, diffMode, shock, customParams, customSimulating, dynamicDeltaRange, baseline, shockRoll, shockRollId, cascadeCollection, cascadeDeltaScaleMax, playing]);

  // Sync map whenever state changes while paused or on initial load
  useEffect(() => {
    dayFloatRef.current = dayFloat;
    paintAtDayFloat(dayFloat);
  }, [dayFloat, paintAtDayFloat, controllerEpoch]);

  // Continuous 60-FPS requestAnimationFrame loop during playback
  useEffect(() => {
    if (!playing || !baseDays) return;
    let rafId = 0;
    let lastTime = performance.now();
    let lastUiSync = lastTime;

    const tick = (now: number) => {
      const dtSec = Math.min(0.1, (now - lastTime) / 1000);
      lastTime = now;

      let next = dayFloatRef.current + (dtSec * speed) / SECONDS_PER_DAY_1X;
      if (next > FORECAST_STEPS) {
        next = 1.0;
      }
      dayFloatRef.current = next;
      paintAtDayFloat(next);

      if (now - lastUiSync >= 50) {
        lastUiSync = now;
        setDayFloat(next);
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [playing, speed, baseDays, paintAtDayFloat]);

  const handleController = useCallback((ctrl: MapController) => {
    ctrlRef.current = ctrl;
    setControllerEpoch((n) => n + 1);
  }, []);

  const handleView = useCallback((view: MapViewState) => {
    setPitch(view.pitch);
    setIs3D(view.is3D);
  }, []);

  useEffect(() => {
    ctrlRef.current?.setCustomShockMode(shock === 'custom' && customPopoverOpen);
  }, [shock, customPopoverOpen, controllerEpoch]);

  const readout = useMemo(() => {
    if (!baseDays || !isScalarChannel(channel)) return null;
    if (shock !== 'none' && !shockDays) return null;

    const clamped = Math.max(1, Math.min(FORECAST_STEPS, dayFloat));
    const idxA = Math.min(FORECAST_STEPS - 1, Math.max(0, Math.floor(clamped) - 1));
    const idxB = Math.min(FORECAST_STEPS - 1, idxA + 1);
    const alpha = idxA === idxB ? 0 : smoothstep(clamped - Math.floor(clamped));

    const showDiff = Boolean(shockDays && diffMode);
    let values: Float32Array;
    if (showDiff && shockDays) {
      const b = blendGrids(scalarGrid(baseDays[idxA], channel), scalarGrid(baseDays[idxB], channel), alpha);
      const s = blendGrids(scalarGrid(shockDays[idxA], channel), scalarGrid(shockDays[idxB], channel), alpha);
      values = subtractGrids(s, b);
    } else if (shockDays) {
      values = blendGrids(scalarGrid(shockDays[idxA], channel), scalarGrid(shockDays[idxB], channel), alpha);
    } else {
      values = blendGrids(scalarGrid(baseDays[idxA], channel), scalarGrid(baseDays[idxB], channel), alpha);
    }
    return { mean: gridMean(values), peak: gridPeak(values), showDiff };
  }, [baseDays, shockDays, dayFloat, channel, shock, diffMode]);

  const restartAndPlay = useCallback(() => {
    dayFloatRef.current = 1.0;
    setDayFloat(1.0);
    setPlaying(true);
  }, []);

  const launchCustomShock = useCallback(async (params: CustomShockParams) => {
    shockRef.current = 'custom';
    setShock('custom');
    setDiffMode(true);
    if (channelRef.current === 'terrain') setChannel('t2m');
    setCustomSimulating(true);
    setPlaying(false);

    const init = initRef.current;
    const last = init[init.length - 1];
    const perturbation = buildCustomPerturbationTensor(params, last);
    const signal = loadAbortRef.current?.signal;

    try {
      const result = await runSimulation(
        {
          init_states: init,
          doy_sincos: doySincos(FORECAST_DOY),
          steps: FORECAST_STEPS,
          perturbation,
        },
        signal,
      );
      if (shockRef.current !== 'custom') return;
      setShockRoll(result);
      setShockRollId('custom');
      setInferenceMs(result.inference_ms);
      setCustomSimulating(false);
      restartAndPlay();
    } catch (err) {
      setCustomSimulating(false);
      if (signal?.aborted) return;
      setDetail(err instanceof Error ? err.message : 'Custom shock failed');
    }
  }, [restartAndPlay]);

  const handleCustomMapPick = useCallback((lat: number, lon: number) => {
    setCustomParams((prev) => {
      const next = { ...prev, lat: Number(lat.toFixed(2)), lon: Number(lon.toFixed(2)) };
      void launchCustomShock(next);
      return next;
    });
  }, [launchCustomShock]);

  const handleSelectChannel = useCallback((nextCh: WeatherChannelId) => {
    setChannel(nextCh);
    const isCascade = nextCh === 'cascade';
    ctrlRef.current?.setCascadeActive(isCascade);
    if (isCascade) {
      setPitch(54);
      setIs3D(true);
      setInspect(null);
    }
    if (nextCh === 'wind') {
      setWindEnabled(true);
      ctrlRef.current?.setWindEnabled(true);
    }
    if (shockRef.current !== 'none' && nextCh !== 'terrain') {
      restartAndPlay();
    }
  }, [restartAndPlay]);

  const chooseShock = useCallback((preset: ForecastShock) => {
    shockRef.current = preset;
    setShock(preset);

    if (preset === 'none') {
      setCustomPopoverOpen(false);
      setShockRoll(null);
      setShockRollId(null);
      setPlaying(false);
      return;
    }

    setDiffMode(true);

    // Smart default channel if currently on Pure Terrain
    if (channelRef.current === 'terrain') {
      if (preset === 'weak_arabian_wind') {
        setChannel('wind');
        setWindEnabled(true);
        ctrlRef.current?.setWindEnabled(true);
      } else {
        setChannel('t2m');
      }
    }

    if (preset === 'custom') {
      setCustomPopoverOpen(true);
      if (shockRollId !== 'custom') {
        void launchCustomShock(customParams);
      } else {
        restartAndPlay();
      }
      return;
    }

    setCustomPopoverOpen(false);
    const hit = cacheRef.current.get(preset);
    if (hit) {
      setShockRoll(hit);
      setShockRollId(preset);
      restartAndPlay();
      return;
    }

    setShockRoll(null);
    setShockRollId(null);
    const signal = loadAbortRef.current?.signal;
    if (!signal || signal.aborted) return;
    void fetchPreset(preset, signal)
      .then((result) => {
        if (shockRef.current !== preset) return;
        cacheRef.current.set(preset, result);
        setReadyShocks((prev) => (prev.includes(preset) ? prev : [...prev, preset]));
        setShockRoll(result);
        setShockRollId(preset);
        setInferenceMs(result.inference_ms);
        restartAndPlay();
      })
      .catch((err: unknown) => {
        if (shockRef.current !== preset || signal.aborted) return;
        setDetail(err instanceof Error ? err.message : 'Shock forecast failed');
      });
  }, [customParams, fetchPreset, launchCustomShock, restartAndPlay, shockRollId]);

  const handleOpacity = useCallback((val: number) => {
    setOpacity(val);
    ctrlRef.current?.setOpacity(val);
  }, []);

  const handleExaggeration = useCallback((val: number) => {
    setExaggeration(val);
    ctrlRef.current?.setExaggeration(val);
  }, []);

  const handlePitch = useCallback((val: number) => {
    setPitch(val);
    ctrlRef.current?.setPitch(val);
  }, []);

  const handleToggle3D = useCallback(() => {
    const next = !is3D;
    setIs3D(next);
    setPitch(next ? MAP_VIEW_CONFIG.INITIAL_PITCH : 0);
    ctrlRef.current?.toggle2D3D();
  }, [is3D]);

  const handleMask = useCallback((mode: MaskMode) => {
    setMaskMode(mode);
    ctrlRef.current?.setMaskMode(mode);
  }, []);

  const handleWireframe = useCallback(() => {
    const next = !wireframe;
    setWireframe(next);
    ctrlRef.current?.setWireframeVisible(next);
  }, [wireframe]);

  const handleWind = useCallback(() => {
    const next = !windEnabled;
    setWindEnabled(next);
    ctrlRef.current?.setWindEnabled(next);
  }, [windEnabled]);

  const handleFlyTo = useCallback((id: FlyToPresetId) => {
    ctrlRef.current?.flyToPreset(id);
  }, []);

  const activeMeta = CHANNEL_METADATA.find((meta) => meta.id === channel);
  const legendMeta = readout?.showDiff
    ? CHANNEL_METADATA.find((meta) => meta.id === 'delta_shock')
    : activeMeta;
  const legendRange = readout?.showDiff && isScalarChannel(channel)
    ? (dynamicDeltaRange ?? DELTA_RANGE[channel])
    : activeMeta
      ? { min: activeMeta.min, max: activeMeta.max }
      : null;
  const shockPending = shock !== 'none' && shockRollId !== shock;
  const unit = activeMeta?.unit ?? '';
  const diffLegend = deltaLegendColors(channel);
  const dayInt = Math.max(1, Math.min(FORECAST_STEPS, Math.round(dayFloat)));

  const inspected = useMemo(() => {
    if (!inspect || !baseline) return null;
    const index = inspect.latIdx * 36 + inspect.lonIdx;
    const pack = (rollout: SimulateResponse['rollout']) => {
      const days = [];
      for (let step = 0; step < FORECAST_STEPS; step++) {
        const grids = displayGrids(rollout, step);
        days.push({
          tp: grids.tp[index] ?? 0,
          t2m: grids.t2mC[index] ?? 0,
          feels: feelsLikeC(grids.t2mC[index] ?? 0, grids.tcwv[index] ?? 0),
        });
      }
      return days;
    };
    const normal = pack(baseline.rollout);
    const shocked = shock !== 'none' && shockRoll && shockRollId === shock ? pack(shockRoll.rollout) : null;
    const from = dayInt - 1;
    const sumRain = (days: { tp: number }[]) => {
      let total = 0;
      for (let step = from; step < Math.min(days.length, from + 3); step++) total += days[step].tp;
      return total;
    };
    return {
      normal,
      shocked,
      floodNormal: sumRain(normal),
      floodShock: shocked ? sumRain(shocked) : null,
    };
  }, [inspect, baseline, shock, shockRoll, shockRollId, dayInt]);

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-[#050811] text-base">
      <div className="absolute inset-0">
        <India3DMap
          onController={handleController}
          onInspect={setInspect}
          onViewChange={handleView}
          onCustomShockPick={handleCustomMapPick}
          onCascadeCellsReady={setCascadeCollection}
          onCascadeTowerClick={(sel) => {
            setSelectedCascadeTower(sel);
            ctrlRef.current?.setSelectedCascadeCell(sel.cellIndex);
          }}
          hoverTextRef={hoverTextRef}
        />
      </div>

      {/* Top-Left Compact Glass Telemetry */}
      <div className="pointer-events-none absolute top-3.5 left-3.5 z-10 flex flex-col gap-1.5">
        <GlassPanel className="flex items-center gap-2.5 rounded-xl border-white/[0.08] bg-slate-950/85 px-3 py-1.5 backdrop-blur-xl">
          <Globe className="h-3.5 w-3.5 shrink-0 text-cyan-400" strokeWidth={1.75} />
          <span className="text-xs font-semibold tracking-wide text-slate-100">
            India Climate Digital Twin
          </span>
          <Badge variant={status === 'error' ? 'amber' : 'cyan'}>
            {status === 'error' ? 'Offline' : status === 'loading' ? 'Connecting' : 'Live'}
          </Badge>
        </GlassPanel>

        <GlassPanel
          ref={hoverTextRef}
          className="hidden rounded-lg border-white/[0.08] bg-slate-950/85 px-3 py-1 text-xs text-slate-200 backdrop-blur-xl"
        />
      </div>

      {/* Honest Offline Banner when Live Model Server is Unreachable */}
      {status === 'error' && (
        <div className="absolute top-3.5 left-1/2 z-20 -translate-x-1/2">
          <GlassPanel className="flex items-center gap-3 rounded-full border-rose-500/35 bg-slate-950/90 px-4 py-1.5 text-xs text-rose-200 backdrop-blur-xl">
            <span>Waiting for Live Model Server at localhost:8000/simulate...</span>
            <button
              type="button"
              onClick={() => {
                cacheRef.current.clear();
                setReloadNonce((n) => n + 1);
              }}
              className="cursor-pointer rounded-full border border-rose-400/40 bg-rose-500/20 px-2.5 py-0.5 text-[11px] font-medium text-rose-100 transition hover:bg-rose-500/30"
            >
              Retry
            </button>
          </GlassPanel>
        </div>
      )}

      {/* Top-Center Tactical Banner when Custom Click-on-Map Mode is Active */}
      {status !== 'error' && shock === 'custom' && customPopoverOpen && (
        <div className="pointer-events-none absolute top-3.5 left-1/2 z-10 -translate-x-1/2">
          <GlassPanel className="flex items-center gap-2 rounded-full border-cyan-500/35 bg-slate-950/85 px-3.5 py-1.5 text-xs font-medium text-cyan-100 backdrop-blur-xl">
            <Crosshair className="h-3.5 w-3.5 text-cyan-400" strokeWidth={1.75} />
            <span>Click anywhere on India or the ocean to place shock epicenter</span>
          </GlassPanel>
        </div>
      )}

      {/* Right-Side Compact Glass Camera Dock */}
      <div className="absolute top-1/2 right-3.5 z-10 flex w-[172px] -translate-y-1/2 flex-col gap-1.5">
        <GlassPanel className="flex flex-col gap-1.5 rounded-xl border-white/[0.08] bg-slate-950/85 p-1.5 backdrop-blur-xl">
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => ctrlRef.current?.zoomIn()}
              className="flex cursor-pointer items-center justify-center rounded-lg border border-white/[0.07] bg-slate-900/90 py-1.5 text-slate-200 transition hover:bg-slate-800 hover:text-white"
              title="Zoom in"
            >
              <ZoomIn className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
            <button
              type="button"
              onClick={() => ctrlRef.current?.zoomOut()}
              className="flex cursor-pointer items-center justify-center rounded-lg border border-white/[0.07] bg-slate-900/90 py-1.5 text-slate-200 transition hover:bg-slate-800 hover:text-white"
              title="Zoom out"
            >
              <ZoomOut className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
          </div>

          <div className="grid grid-cols-[1fr_auto] gap-1.5">
            <button
              type="button"
              onClick={handleToggle3D}
              title={is3D ? 'Switch to 2D' : 'Switch to 3D terrain'}
              className={`flex cursor-pointer items-center justify-center rounded-lg border py-1.5 text-xs font-medium transition ${
                is3D
                  ? 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300'
                  : 'border-white/[0.07] bg-slate-900/90 text-slate-300 hover:bg-slate-800'
              }`}
            >
              <Mountain className="mr-1 h-3.5 w-3.5" strokeWidth={1.75} />
              {is3D ? '3D' : '2D'}
            </button>
            <button
              type="button"
              onClick={() => ctrlRef.current?.resetNorthView()}
              className="flex cursor-pointer items-center justify-center rounded-lg border border-white/[0.07] bg-slate-900/90 px-2.5 py-1.5 text-slate-200 transition hover:bg-slate-800 hover:text-white"
              title="Reset full India view"
            >
              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
          </div>
        </GlassPanel>

        <GlassPanel className="flex flex-col gap-2.5 rounded-xl border-white/[0.08] bg-slate-950/85 px-2.5 py-2 backdrop-blur-xl">
          <div>
            <div className="mb-1.5 flex justify-between text-[11px]">
              <span className="text-slate-400">Pitch</span>
              <span className="font-medium text-slate-200 tabular-nums">{pitch}°</span>
            </div>
            <Slider
              min={0}
              max={65}
              step={1}
              value={[pitch]}
              onValueChange={([val]) => handlePitch(val)}
              aria-label="Camera pitch"
            />
          </div>

          <div>
            <div className="mb-1.5 flex justify-between text-[11px]">
              <span className="text-slate-400">Terrain</span>
              <span className="font-medium text-slate-200 tabular-nums">{exaggeration.toFixed(1)}×</span>
            </div>
            <Slider
              min={1.0}
              max={3.5}
              step={0.1}
              value={[exaggeration]}
              onValueChange={([val]) => handleExaggeration(val)}
              rangeClassName="from-violet-400 to-fuchsia-400"
              thumbClassName="border-violet-200/80 bg-violet-300 shadow-[0_0_10px_rgba(167,139,250,0.65)]"
              aria-label="Terrain exaggeration"
            />
          </div>
        </GlassPanel>

        <GlassPanel className="flex flex-col gap-1 rounded-xl border-white/[0.08] bg-slate-950/85 p-1.5 backdrop-blur-xl">
          <div className="px-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Fly to
          </div>
          {MAP_PRESETS.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => handleFlyTo(preset.id)}
              className="flex w-full cursor-pointer items-center gap-1 rounded-lg border border-transparent bg-slate-900/60 px-2 py-1 text-left text-xs text-slate-200 transition hover:bg-slate-800 hover:text-white"
            >
              <ChevronRight className="h-3 w-3 shrink-0 text-slate-500" strokeWidth={1.75} />
              <span className="truncate">{preset.shortLabel}</span>
            </button>
          ))}
        </GlassPanel>

        <GlassPanel className="flex flex-col gap-1 rounded-xl border-white/[0.08] bg-slate-950/85 p-1.5 backdrop-blur-xl">
          <div className="px-1.5 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
            Mask
          </div>
          {MASK_MODES.map((mode) => (
            <button
              key={mode.id}
              type="button"
              onClick={() => handleMask(mode.id)}
              className={`w-full cursor-pointer rounded-lg border px-2 py-1 text-left text-xs transition ${
                maskMode === mode.id
                  ? 'border-white/15 bg-slate-800 font-medium text-white shadow-sm'
                  : 'border-transparent bg-slate-900/60 text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
              }`}
            >
              {mode.label}
            </button>
          ))}
        </GlassPanel>

        <GlassPanel className="grid grid-cols-2 gap-1.5 rounded-xl border-white/[0.08] bg-slate-950/85 p-1.5 backdrop-blur-xl">
          <button
            type="button"
            onClick={handleWireframe}
            title="Toggle the 32×36 grid"
            className={`flex cursor-pointer items-center justify-center gap-1 rounded-lg border py-1.5 text-xs transition ${
              wireframe
                ? 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300'
                : 'border-white/[0.07] bg-slate-900/90 text-slate-400 hover:bg-slate-800 hover:text-slate-200'
            }`}
          >
            <Grid3X3 className="h-3.5 w-3.5" strokeWidth={1.75} /> Grid
          </button>
          <button
            type="button"
            onClick={handleWind}
            title="Toggle wind particles"
            className={`flex cursor-pointer items-center justify-center gap-1 rounded-lg border py-1.5 text-xs transition ${
              windEnabled
                ? 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300'
                : 'border-white/[0.07] bg-slate-900/90 text-slate-400 hover:bg-slate-800 hover:text-slate-200'
            }`}
          >
            <Wind className="h-3.5 w-3.5" strokeWidth={1.75} /> Wind
          </button>
        </GlassPanel>
      </div>

      {/* 3D Grid Cascade ("Monsoon Scissors") Analytics Panel */}
      {channel === 'cascade' && cascadeBaseSeries && cascadeCollection && (
        <CascadeAnalyticsPanel
          baseSeries={cascadeBaseSeries}
          shockSeries={cascadeShockSeries}
          dayFloat={dayFloat}
          cellCount={cascadeCollection.cells.length}
          selectedTower={selectedCascadeTower}
          onResetAllIndia={() => {
            setSelectedCascadeTower(null);
            ctrlRef.current?.setSelectedCascadeCell(null);
          }}
        />
      )}

      {/* Custom Map Shock Popover */}
      {shock === 'custom' && customPopoverOpen && (
        <CustomShockPopover
          params={customParams}
          simulating={customSimulating}
          onChange={setCustomParams}
          onLaunch={(p) => void launchCustomShock(p)}
          onClose={() => setCustomPopoverOpen(false)}
        />
      )}

      {/* Inspect Cell Popover (when not in custom shock mode) */}
      {inspect && inspected && !(shock === 'custom' && customPopoverOpen) && (
        <GlassPanel
          variant="elevated"
          data-inspect="1"
          className="absolute bottom-[176px] left-6 z-20 w-[min(600px,calc(100%-220px))] rounded-xl border-white/[0.08] bg-slate-950/85 p-3.5 text-xs text-slate-200 shadow-2xl backdrop-blur-xl"
        >
          <div className="mb-2 flex items-start justify-between gap-3">
            <div>
              <div className="text-base font-semibold text-slate-100">{inspect.place}</div>
              <div className="text-slate-400">
                {inspect.lat.toFixed(2)}°N, {inspect.lon.toFixed(2)}°E
                <span className="mx-1.5 text-slate-600">·</span>
                Day {dayInt} of 10
              </div>
            </div>
            <button
              type="button"
              onClick={() => setInspect(null)}
              className="cursor-pointer rounded-md border border-white/10 bg-slate-900 px-2.5 py-0.5 text-xs text-slate-300 hover:bg-slate-800"
            >
              Close
            </button>
          </div>
          <div className="grid grid-cols-[120px_1fr_1fr] gap-x-3 gap-y-1">
            <span />
            <span className="text-slate-400">Normal</span>
            <span className="text-slate-400">Shocked</span>
            <span className="text-slate-300">Rainfall</span>
            <span>{formatNumber(inspected.normal[dayInt - 1].tp)} mm/day</span>
            <span>{inspected.shocked ? `${formatNumber(inspected.shocked[dayInt - 1].tp)} mm/day` : '—'}</span>
            <span className="text-slate-300">Temperature</span>
            <span>{formatNumber(inspected.normal[dayInt - 1].t2m)} °C</span>
            <span>{inspected.shocked ? `${formatNumber(inspected.shocked[dayInt - 1].t2m)} °C` : '—'}</span>
            <span className="text-slate-300">Feels-like</span>
            <span>{formatNumber(inspected.normal[dayInt - 1].feels)} °C</span>
            <span>{inspected.shocked ? `${formatNumber(inspected.shocked[dayInt - 1].feels)} °C` : '—'}</span>
            <span className="text-slate-300">3-day rain</span>
            <span>{formatNumber(inspected.floodNormal)} mm</span>
            <span>{inspected.floodShock !== null ? `${formatNumber(inspected.floodShock)} mm` : '—'}</span>
          </div>
          <div className="mt-2.5 text-[11px] text-slate-400">10-day rainfall (normal)</div>
          <div className="mt-1 flex gap-1">
            {inspected.normal.map((point, index) => (
              <div key={index} className="flex-1 text-center">
                <div
                  className="mx-auto w-full rounded-sm bg-cyan-400/80"
                  style={{ height: `${4 + Math.min(22, point.tp)}px` }}
                />
                <div className={`mt-1 text-[10px] ${index + 1 === dayInt ? 'font-semibold text-cyan-200' : 'text-slate-500'}`}>{index + 1}</div>
              </div>
            ))}
          </div>
        </GlassPanel>
      )}

      {/* Bottom Fixed 3-Row Shadcn Glass Dock */}
      <GlassPanel
        variant="elevated"
        className="absolute bottom-3.5 left-4 z-10 flex w-[min(1180px,calc(100%-200px))] flex-col gap-1.5 rounded-2xl border-white/[0.1] bg-slate-950/80 px-3.5 py-2.5 shadow-[0_16px_48px_rgba(2,6,23,0.75)] backdrop-blur-2xl"
      >
        {/* Row 1: Timeline Bar */}
        <div className="flex items-center gap-2.5">
          <div className="flex items-center gap-1.5">
            <span
              data-day={dayInt}
              className="w-14 text-sm font-semibold tracking-wide text-slate-100 tabular-nums"
            >
              DAY {dayInt}
            </span>
            <button
              type="button"
              data-play={playing ? '1' : '0'}
              disabled={!baseline}
              onClick={() => setPlaying((value) => !value)}
              className="flex h-7 cursor-pointer items-center gap-1 rounded-lg border border-cyan-500/35 bg-cyan-500/15 px-2.5 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/25 disabled:cursor-wait disabled:opacity-50"
            >
              {playing ? (
                <Pause className="h-3.5 w-3.5" strokeWidth={1.75} />
              ) : (
                <Play className="h-3.5 w-3.5" strokeWidth={1.75} />
              )}
              <span>{playing ? 'Pause' : 'Play'}</span>
            </button>
            <button
              type="button"
              disabled={!baseline}
              onClick={restartAndPlay}
              title="Replay from Day 1"
              className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-lg border border-white/[0.07] bg-slate-900/90 text-slate-300 transition hover:bg-slate-800 hover:text-white disabled:opacity-50"
            >
              <RotateCcw className="h-3.5 w-3.5" strokeWidth={1.75} />
            </button>
            <div className="flex items-center gap-0.5 rounded-lg border border-white/[0.07] bg-slate-900/90 p-0.5">
              {SPEED_OPTIONS.map((opt) => (
                <button
                  key={opt}
                  type="button"
                  onClick={() => setSpeed(opt)}
                  className={`cursor-pointer rounded-md px-2 py-0.5 text-[11px] font-medium transition ${
                    speed === opt
                      ? 'border border-white/15 bg-slate-800 text-white shadow-sm'
                      : 'border border-transparent text-slate-400 hover:bg-white/[0.04] hover:text-slate-200'
                  }`}
                >
                  {opt}×
                </button>
              ))}
            </div>
          </div>

          <div className="min-w-[140px] flex-1 px-1">
            <Slider
              id="day-slider"
              min={1}
              max={FORECAST_STEPS}
              step={1}
              value={[dayInt]}
              disabled={!baseline}
              onValueChange={([val]) => {
                setPlaying(false);
                setDayFloat(val);
              }}
              aria-label="Forecast day"
            />
            <div className="mt-1 flex justify-between px-0.5">
              {Array.from({ length: FORECAST_STEPS }, (_, index) => {
                const value = index + 1;
                return (
                  <button
                    key={value}
                    type="button"
                    disabled={!baseline}
                    onClick={() => {
                      setPlaying(false);
                      setDayFloat(value);
                    }}
                    className={`cursor-pointer text-[10px] leading-none transition ${
                      value === dayInt ? 'font-semibold text-cyan-300' : 'text-slate-500 hover:text-slate-200'
                    }`}
                  >
                    {value}
                  </button>
                );
              })}
            </div>
          </div>

          {readout && unit && (
            <div
              className="flex shrink-0 items-center gap-2 rounded-lg border border-white/[0.07] bg-slate-900/90 px-2.5 py-1 text-xs tabular-nums"
              data-domain-mean={readout.mean}
              data-domain-peak={readout.peak}
            >
              <div>
                <span className="text-slate-400">{readout.showDiff ? 'Mean Δ ' : 'Mean '}</span>
                <span className="font-semibold text-slate-100">
                  {formatNumber(readout.mean, readout.showDiff)} {unit}
                </span>
              </div>
              <div className="h-3 w-px bg-white/10" />
              <div>
                <span className="text-slate-400">{readout.showDiff ? 'Peak Δ ' : 'Peak '}</span>
                <span className="font-semibold text-slate-100">
                  {formatNumber(readout.peak, readout.showDiff)} {unit}
                </span>
              </div>
            </div>
          )}
        </div>

        {/* Row 2: Single Unwrapped Control Row (Zero Scrollbar) */}
        <div className="flex flex-nowrap items-center justify-between gap-1.5 border-t border-white/[0.06] pt-1.5">
          {/* Left Segmented Group: Variables */}
          <div className="flex shrink-0 items-center gap-0.5 rounded-lg border border-white/[0.07] bg-slate-900/85 p-0.5">
            {VISIBLE_CHANNELS.map((meta) => {
              const Icon = CHANNEL_ICON[meta.id];
              const active = channel === meta.id;
              const isCascade = meta.id === 'cascade';
              return (
                <button
                  key={meta.id}
                  type="button"
                  data-channel={meta.id}
                  onClick={() => handleSelectChannel(meta.id)}
                  className={`flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-md border px-2 py-1 text-[11px] font-medium transition ${
                    active
                      ? isCascade
                        ? 'border-cyan-400/45 bg-cyan-500/18 text-cyan-200 shadow-[0_0_12px_rgba(34,211,238,0.18)]'
                        : 'border-white/15 bg-slate-800 text-white shadow-sm'
                      : 'border-transparent text-slate-400 hover:bg-white/[0.05] hover:text-slate-200'
                  }`}
                >
                  <Icon
                    className={`h-3.5 w-3.5 shrink-0 ${isCascade ? 'text-cyan-400' : ''}`}
                    strokeWidth={1.75}
                  />
                  <span>{meta.shortLabel}</span>
                </button>
              );
            })}
          </div>

          {/* Center Segmented Group: Scenarios */}
          <div className="flex shrink-0 items-center gap-0.5 rounded-lg border border-white/[0.07] bg-slate-900/85 p-0.5">
            {SHOCKS.map((item) => {
              const waiting =
                item.id !== 'none' &&
                item.id !== 'custom' &&
                !readyShocks.includes(item.id) &&
                status === 'loading';
              const active = shock === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  data-shock={item.id}
                  onClick={() => chooseShock(item.id)}
                  className={`flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-md border px-2 py-1 text-[11px] font-medium transition ${
                    active
                      ? item.id === 'none'
                        ? 'border-white/15 bg-slate-800 text-white shadow-sm'
                        : 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300'
                      : 'border-transparent text-slate-400 hover:bg-white/[0.05] hover:text-slate-200'
                  }`}
                >
                  {item.id === 'custom' && (
                    <Crosshair className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
                  )}
                  <span>
                    {item.label}
                    {waiting ? '...' : ''}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Right Segmented Group: Fixed View Mode Slot */}
          <div
            className={`flex shrink-0 items-center gap-0.5 rounded-lg border border-white/[0.07] bg-slate-900/85 p-0.5 ${
              shock === 'none' ? 'opacity-45' : ''
            }`}
          >
            <button
              type="button"
              disabled={shock === 'none'}
              onClick={() => setDiffMode(false)}
              className={`flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-md border px-2 py-1 text-[11px] font-medium transition disabled:cursor-not-allowed ${
                shock !== 'none' && !diffMode
                  ? 'border-white/15 bg-slate-800 text-white shadow-sm'
                  : 'border-transparent text-slate-400 hover:bg-white/[0.05] hover:text-slate-200'
              }`}
            >
              <Layers className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
              <span>Forecast</span>
            </button>
            <button
              type="button"
              data-diff="1"
              disabled={shock === 'none'}
              onClick={() => setDiffMode(true)}
              className={`flex cursor-pointer items-center gap-1 whitespace-nowrap rounded-md border px-2 py-1 text-[11px] font-medium transition disabled:cursor-not-allowed ${
                shock !== 'none' && diffMode
                  ? 'border-cyan-500/35 bg-cyan-500/15 text-cyan-300'
                  : 'border-transparent text-slate-400 hover:bg-white/[0.05] hover:text-slate-200'
              }`}
            >
              <Activity className="h-3.5 w-3.5 shrink-0" strokeWidth={1.75} />
              <span>Δ Anomaly</span>
            </button>
          </div>
        </div>

        {/* Row 3: Legend, Opacity & Status Bar */}
        <div className="flex items-center justify-between gap-3 border-t border-white/[0.07] pt-1.5 text-[11px]">
          <div className="flex items-center gap-3">
            {legendMeta && legendMeta.legendColors.length > 0 && legendRange && (
              <div className="flex items-center gap-2 tabular-nums">
                <span className="text-slate-400">{formatNumber(legendRange.min)}</span>
                <div
                  className="h-2 w-24 rounded-full border border-white/10"
                  style={{
                    background: `linear-gradient(90deg, ${(readout?.showDiff ? diffLegend : legendMeta.legendColors).join(', ')})`,
                  }}
                />
                <span className="text-slate-400">
                  {formatNumber(legendRange.max, readout?.showDiff)} {unit}
                </span>
              </div>
            )}

            <div className="flex items-center gap-2">
              <Layers className="h-3.5 w-3.5 text-slate-400" strokeWidth={1.75} />
              <span className="text-slate-400">Opacity</span>
              <div className="w-24">
                <Slider
                  min={0}
                  max={1}
                  step={0.02}
                  value={[opacity]}
                  onValueChange={([val]) => handleOpacity(val)}
                  aria-label="Overlay opacity"
                />
              </div>
              <span className="w-8 text-right font-medium text-slate-200 tabular-nums">
                {Math.round(opacity * 100)}%
              </span>
            </div>
          </div>

          <div
            data-forecast-status={status}
            className={`flex items-center gap-1.5 truncate ${
              status === 'error' ? 'text-rose-300' : 'text-slate-400'
            }`}
          >
            <span className="text-slate-300">
              {customSimulating
                ? 'Simulating custom wave...'
                : shockPending
                  ? 'Loading shocked forecast...'
                  : detail}
            </span>
            <span>·</span>
            <span>
              {status === 'live' && inferenceMs !== null ? `${modelName} · ${Math.round(inferenceMs)} ms · ` : ''}
              5 July composite
            </span>
          </div>
        </div>
      </GlassPanel>
    </div>
  );
}
