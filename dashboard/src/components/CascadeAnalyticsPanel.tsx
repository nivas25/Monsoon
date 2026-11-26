import { useMemo } from 'react';
import {
  Boxes,
  Cpu,
  Droplets,
  Flame,
  TrendingDown,
  TrendingUp,
  Wind,
} from 'lucide-react';
import { GlassPanel } from '@/components/ui/glass-panel';
import { interpolateCascadeDay } from '@/engine/gridCascadePhysics';
import type { CascadeDayMetrics, CascadeTowerSelection } from '@/types/climate';

interface CascadeAnalyticsPanelProps {
  baseSeries: CascadeDayMetrics[];
  shockSeries: CascadeDayMetrics[] | null;
  dayFloat: number;
  cellCount: number;
  selectedTower: CascadeTowerSelection | null;
  onResetAllIndia: () => void;
}

function fmt(val: number, decimals = 1): string {
  if (Math.abs(val) >= 1000) return val.toFixed(0);
  return val.toFixed(decimals);
}

function fmtDelta(val: number, suffix = ''): string {
  const sign = val >= 0 ? '+' : '';
  return `${sign}${fmt(val)}${suffix}`;
}

const SVG_W = 310;
const SVG_H = 132;
const PAD_L = 8;
const PAD_R = 8;
const PAD_T = 14;
const PAD_B = 18;
const PLOT_W = SVG_W - PAD_L - PAD_R;
const PLOT_H = SVG_H - PAD_T - PAD_B;

export function CascadeAnalyticsPanel({
  baseSeries,
  shockSeries,
  dayFloat,
  cellCount,
  selectedTower,
  onResetAllIndia,
}: CascadeAnalyticsPanelProps) {
  const activeSeries = shockSeries ?? baseSeries;
  const hasShock = Boolean(shockSeries);

  const current = useMemo(
    () => interpolateCascadeDay(activeSeries, dayFloat),
    [activeSeries, dayFloat],
  );
  const currentBase = useMemo(
    () => (hasShock ? interpolateCascadeDay(baseSeries, dayFloat) : null),
    [baseSeries, dayFloat, hasShock],
  );

  const chart = useMemo(() => {
    const n = activeSeries.length;
    if (n === 0) return null;

    let maxVal = 10;
    for (const d of activeSeries) maxVal = Math.max(maxVal, d.supply, d.demand);
    if (hasShock) {
      for (const d of baseSeries) maxVal = Math.max(maxVal, d.supply, d.demand);
    }
    maxVal *= 1.1;

    const xAt = (idx: number) => PAD_L + (idx / Math.max(1, n - 1)) * PLOT_W;
    const yAt = (v: number) => PAD_T + PLOT_H - (Math.max(0, v) / maxVal) * PLOT_H;

    const linePath = (vals: number[]) =>
      vals.map((v, i) => `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');

    const areaPath = (vals: number[]) => {
      const top = linePath(vals);
      const lastX = xAt(vals.length - 1).toFixed(1);
      const firstX = xAt(0).toFixed(1);
      const baseY = (PAD_T + PLOT_H).toFixed(1);
      return `${top} L${lastX},${baseY} L${firstX},${baseY} Z`;
    };

    const deficitSegments: string[] = [];
    const samples = 54;
    let inDeficit = false;
    let upper: string[] = [];
    let lower: string[] = [];

    for (let s = 0; s <= samples; s++) {
      const t = 1 + (s / samples) * (n - 1);
      const m = interpolateCascadeDay(activeSeries, t);
      const x = PAD_L + (s / samples) * PLOT_W;
      const ySup = yAt(m.supply);
      const yDem = yAt(m.demand);

      if (m.demand > m.supply) {
        if (!inDeficit) {
          inDeficit = true;
          upper = [];
          lower = [];
        }
        upper.push(`${x.toFixed(1)},${yDem.toFixed(1)}`);
        lower.unshift(`${x.toFixed(1)},${ySup.toFixed(1)}`);
      } else if (inDeficit) {
        inDeficit = false;
        deficitSegments.push(`M${upper.join(' L')} L${lower.join(' L')} Z`);
      }
    }
    if (inDeficit && upper.length > 1) {
      deficitSegments.push(`M${upper.join(' L')} L${lower.join(' L')} Z`);
    }

    const playX = PAD_L + ((Math.max(1, Math.min(n, dayFloat)) - 1) / Math.max(1, n - 1)) * PLOT_W;

    return {
      supplyLine: linePath(activeSeries.map((d) => d.supply)),
      supplyArea: areaPath(activeSeries.map((d) => d.supply)),
      demandLine: linePath(activeSeries.map((d) => d.demand)),
      demandArea: areaPath(activeSeries.map((d) => d.demand)),
      baseSupplyLine: hasShock ? linePath(baseSeries.map((d) => d.supply)) : null,
      baseDemandLine: hasShock ? linePath(baseSeries.map((d) => d.demand)) : null,
      deficitPaths: deficitSegments,
      playX,
      maxVal,
    };
  }, [activeSeries, baseSeries, dayFloat, hasShock]);

  const maxComponent = Math.max(
    1,
    current.sHydro,
    current.sWind,
    current.dAgri,
    current.dCooling,
  );

  const supplyDelta = currentBase ? current.supply - currentBase.supply : null;
  const demandDelta = currentBase ? current.demand - currentBase.demand : null;
  const netDelta = currentBase ? current.netBalance - currentBase.netBalance : null;
  const isSurplus = current.netBalance >= 0;

  return (
    <GlassPanel
      variant="elevated"
      className="absolute top-[94px] left-3.5 z-20 flex max-h-[calc(100vh-268px)] w-[346px] flex-col gap-2.5 overflow-y-auto rounded-xl border border-white/[0.12] bg-[#09090b]/88 p-3.5 text-xs text-zinc-100 shadow-[0_16px_48px_rgba(0,0,0,0.7)] backdrop-blur-xl"
    >
      {/* Scope Header */}
      <div className="flex items-center justify-between gap-2 border-b border-white/[0.08] pb-2.5">
        <div className="flex min-w-0 items-center gap-2">
          <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-white/15 bg-white/[0.06] text-white">
            {selectedTower ? <Boxes className="h-3.5 w-3.5" strokeWidth={1.75} /> : <Cpu className="h-3.5 w-3.5" strokeWidth={1.75} />}
          </div>
          <div className="min-w-0">
            <div className="truncate text-[11px] font-semibold uppercase tracking-wider text-white">
              {selectedTower ? selectedTower.place : `All-India Grid · ${cellCount} Cells`}
            </div>
            <div className="truncate text-[10px] text-zinc-400">
              {selectedTower
                ? `${selectedTower.lat.toFixed(1)}°N, ${selectedTower.lon.toFixed(1)}°E · Elev ${Math.round(selectedTower.elevM)}m`
                : 'Monsoon Scissors · Water-Energy Cascade'}
            </div>
          </div>
        </div>

        {selectedTower && (
          <button
            type="button"
            onClick={onResetAllIndia}
            className="shrink-0 cursor-pointer rounded-md border border-white/15 bg-white/[0.07] px-2 py-1 text-[10px] font-medium text-white transition hover:bg-white/[0.14]"
          >
            All India
          </button>
        )}
      </div>

      {/* Top 3 Monochrome KPI Cards */}
      <div className="grid grid-cols-3 gap-1.5">
        <div className="rounded-lg border border-white/[0.08] bg-white/[0.03] p-2">
          <div className="text-[10px] uppercase tracking-wider text-zinc-400">Supply</div>
          <div className="mt-0.5 text-sm font-semibold text-white tabular-nums">
            {fmt(current.supply)} <span className="text-[10px] font-normal text-zinc-400">GWh</span>
          </div>
          {supplyDelta !== null && (
            <div className="mt-0.5 text-[10px] font-medium text-zinc-300 tabular-nums">
              {fmtDelta(supplyDelta)} Δ
            </div>
          )}
        </div>

        <div className="rounded-lg border border-white/[0.08] bg-white/[0.03] p-2">
          <div className="text-[10px] uppercase tracking-wider text-zinc-400">Demand</div>
          <div className="mt-0.5 text-sm font-semibold text-white tabular-nums">
            {fmt(current.demand)} <span className="text-[10px] font-normal text-zinc-400">GWh</span>
          </div>
          {demandDelta !== null && (
            <div className="mt-0.5 text-[10px] font-medium text-zinc-300 tabular-nums">
              {fmtDelta(demandDelta)} Δ
            </div>
          )}
        </div>

        <div className="rounded-lg border border-white/[0.08] bg-white/[0.03] p-2">
          <div className="text-[10px] uppercase tracking-wider text-zinc-400">Water</div>
          <div className="mt-0.5 text-sm font-semibold text-white tabular-nums">
            {fmt(current.waterVolumeBL)} <span className="text-[10px] font-normal text-zinc-400">BL</span>
          </div>
          <div className="mt-0.5 text-[10px] font-medium text-zinc-300 tabular-nums">
            {current.economicImpactCr >= 0 ? '+' : ''}₹{fmt(current.economicImpactCr)} Cr
            {netDelta !== null ? ` (${fmtDelta(netDelta)})` : ''}
          </div>
        </div>
      </div>

      {/* Graph 1: 10-Day Monsoon Scissors Dual-Curve Chart */}
      <div className="rounded-lg border border-white/[0.08] bg-white/[0.02] p-2.5">
        <div className="mb-1.5 flex items-center justify-between">
          <span className="text-[11px] font-medium text-zinc-200">
            10-Day Monsoon Scissors
          </span>
          <div className="flex items-center gap-2.5 text-[10px]">
            <span className="flex items-center gap-1 text-cyan-300">
              <span className="h-1.5 w-1.5 rounded-full bg-cyan-400" /> Supply
            </span>
            <span className="flex items-center gap-1 text-rose-300">
              <span className="h-1.5 w-1.5 rounded-full bg-rose-400" /> Demand
            </span>
            <span className={`flex items-center gap-0.5 font-medium ${isSurplus ? 'text-emerald-300' : 'text-rose-300'}`}>
              {isSurplus ? <TrendingUp className="h-3 w-3" /> : <TrendingDown className="h-3 w-3" />}
              {isSurplus ? 'Surplus' : 'Deficit'}
            </span>
          </div>
        </div>

        {chart && (
          <svg viewBox={`0 0 ${SVG_W} ${SVG_H}`} className="w-full overflow-visible">
            <defs>
              <linearGradient id="cascade-supply-grad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#00F0FF" stopOpacity="0.30" />
                <stop offset="100%" stopColor="#00F0FF" stopOpacity="0.02" />
              </linearGradient>
              <linearGradient id="cascade-demand-grad" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#F43F5E" stopOpacity="0.28" />
                <stop offset="100%" stopColor="#F43F5E" stopOpacity="0.02" />
              </linearGradient>
              <pattern
                id="scissors-hatch"
                width="6"
                height="6"
                patternTransform="rotate(45 0 0)"
                patternUnits="userSpaceOnUse"
              >
                <line x1="0" y1="0" x2="0" y2="6" stroke="#F43F5E" strokeWidth="2" strokeOpacity="0.35" />
              </pattern>
            </defs>

            {[0.25, 0.5, 0.75].map((frac) => {
              const y = PAD_T + frac * PLOT_H;
              return (
                <line
                  key={frac}
                  x1={PAD_L}
                  y1={y}
                  x2={SVG_W - PAD_R}
                  y2={y}
                  stroke="rgba(255,255,255,0.06)"
                  strokeDasharray="2 3"
                />
              );
            })}

            {/* Supply & Demand areas */}
            <path d={chart.supplyArea} fill="url(#cascade-supply-grad)" />
            <path d={chart.demandArea} fill="url(#cascade-demand-grad)" />

            {/* Scissors Deficit Zone hatch */}
            {chart.deficitPaths.map((d, i) => (
              <path key={i} d={d} fill="url(#scissors-hatch)" />
            ))}

            {/* Baseline comparison curves when shocked */}
            {chart.baseSupplyLine && (
              <path
                d={chart.baseSupplyLine}
                fill="none"
                stroke="#00F0FF"
                strokeOpacity="0.4"
                strokeWidth="1.1"
                strokeDasharray="2 3"
              />
            )}
            {chart.baseDemandLine && (
              <path
                d={chart.baseDemandLine}
                fill="none"
                stroke="#F43F5E"
                strokeOpacity="0.4"
                strokeWidth="1.1"
                strokeDasharray="2 3"
              />
            )}

            {/* Main curves: Electric Cyan Supply vs Fiery Rose Demand */}
            <path d={chart.supplyLine} fill="none" stroke="#00F0FF" strokeWidth="2" strokeLinecap="round" />
            <path d={chart.demandLine} fill="none" stroke="#F43F5E" strokeWidth="2" strokeLinecap="round" />

            {/* Vertical playhead */}
            <line
              x1={chart.playX}
              y1={PAD_T - 2}
              x2={chart.playX}
              y2={PAD_T + PLOT_H}
              stroke="#ffffff"
              strokeWidth="1.2"
              strokeOpacity="0.75"
            />
            <circle cx={chart.playX} cy={PAD_T - 2} r="2.5" fill="#00F0FF" />

            {/* Y-axis scale hint */}
            <text x={PAD_L} y={PAD_T + 6} fill="rgba(161,161,170,0.7)" fontSize="8">
              {Math.round(chart.maxVal)} GWh
            </text>

            {/* X-Axis day labels */}
            {[1, 3, 5, 7, 10].map((d) => {
              const x = PAD_L + ((d - 1) / 9) * PLOT_W;
              return (
                <text
                  key={d}
                  x={x}
                  y={SVG_H - 3}
                  textAnchor="middle"
                  fill="rgba(161,161,170,0.85)"
                  fontSize="9"
                >
                  D{d}
                </text>
              );
            })}
          </svg>
        )}
      </div>

      {/* Graph 2: 4-Equation Live Physics Breakdown Bars */}
      <div className="flex flex-col gap-2 rounded-lg border border-white/[0.08] bg-white/[0.02] p-2.5">
        <div className="text-[11px] font-medium text-zinc-200">
          Coupled Physics Breakdown
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between text-[11px]">
            <span className="flex items-center gap-1.5 text-sky-300">
              <Droplets className="h-3.5 w-3.5" strokeWidth={1.75} />
              Mountain Hydro (E = mgh)
            </span>
            <span className="text-white tabular-nums">
              {fmt(current.sHydro)} GWh · <span className="text-zinc-400">{Math.round(current.avgElevM)}m</span>
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-blue-500 to-cyan-400 transition-[width] duration-75"
              style={{ width: `${Math.min(100, (current.sHydro / maxComponent) * 100)}%` }}
            />
          </div>
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between text-[11px]">
            <span className="flex items-center gap-1.5 text-teal-300">
              <Wind className="h-3.5 w-3.5" strokeWidth={1.75} />
              Air-Density Wind (0.5 ρW³)
            </span>
            <span className="text-white tabular-nums">
              {fmt(current.sWind)} GWh · <span className="text-zinc-400">{current.avgRho.toFixed(2)} kg/m³</span>
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-teal-300 transition-[width] duration-75"
              style={{ width: `${Math.min(100, (current.sWind / maxComponent) * 100)}%` }}
            />
          </div>
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between text-[11px]">
            <span className="flex items-center gap-1.5 text-amber-300">
              <TrendingUp className="h-3.5 w-3.5" strokeWidth={1.75} />
              Agri Borewell Pumps (ET0 − tp)
            </span>
            <span className="text-zinc-200 tabular-nums">
              {fmt(current.dAgri)} GWh · <span className="text-zinc-400">{current.avgWaterDeficitMm.toFixed(1)} mm</span>
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-amber-500 to-orange-400 transition-[width] duration-75"
              style={{ width: `${Math.min(100, (current.dAgri / maxComponent) * 100)}%` }}
            />
          </div>
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between text-[11px]">
            <span className="flex items-center gap-1.5 text-rose-300">
              <Flame className="h-3.5 w-3.5" strokeWidth={1.75} />
              Wet-Bulb Cooling (&gt;26.5°C)
            </span>
            <span className="text-zinc-200 tabular-nums">
              {fmt(current.dCooling)} GWh · <span className="text-zinc-400">{current.avgFeelsC.toFixed(1)}°C</span>
            </span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/[0.08]">
            <div
              className="h-full rounded-full bg-gradient-to-r from-orange-500 to-rose-500 transition-[width] duration-75"
              style={{ width: `${Math.min(100, (current.dCooling / maxComponent) * 100)}%` }}
            />
          </div>
        </div>
      </div>
    </GlassPanel>
  );
}
