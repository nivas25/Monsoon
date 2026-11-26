import { Crosshair, Flame, Droplets, Wind, CloudOff, Zap, X } from 'lucide-react';
import { GlassPanel } from '@/components/ui/glass-panel';
import { Slider } from '@/components/ui/slider';
import type { CustomShockParams } from '@/types/climate';

interface CustomShockPopoverProps {
  params: CustomShockParams;
  simulating: boolean;
  onChange: (next: CustomShockParams) => void;
  onLaunch: (params: CustomShockParams) => void;
  onClose: () => void;
}

const CUSTOM_PRESETS: {
  id: string;
  label: string;
  icon: typeof Flame;
  iconClass: string;
  patch: Partial<CustomShockParams>;
}[] = [
  {
    id: 'heat',
    label: 'Heat Dome',
    icon: Flame,
    iconClass: 'text-amber-400',
    patch: { dTempC: 4, dMoistPct: -10, dWindPct: 0, dPressHpa: -4 },
  },
  {
    id: 'moisture',
    label: 'Moisture Surge',
    icon: Droplets,
    iconClass: 'text-cyan-400',
    patch: { dTempC: 3, dMoistPct: 25, dWindPct: 10, dPressHpa: -6 },
  },
  {
    id: 'cyclone',
    label: 'Cyclone Core',
    icon: Wind,
    iconClass: 'text-indigo-400',
    patch: { dTempC: 1, dMoistPct: 20, dWindPct: 50, dPressHpa: -12 },
  },
  {
    id: 'stalled',
    label: 'Stalled Monsoon',
    icon: CloudOff,
    iconClass: 'text-rose-400',
    patch: { dTempC: 1.5, dMoistPct: -20, dWindPct: -50, dPressHpa: 4 },
  },
];

export function CustomShockPopover({
  params,
  simulating,
  onChange,
  onLaunch,
  onClose,
}: CustomShockPopoverProps) {
  return (
    <GlassPanel
      variant="elevated"
      className="absolute bottom-[176px] left-6 z-20 w-[320px] rounded-xl border border-white/[0.08] bg-slate-950/85 p-4 text-xs text-slate-200 shadow-2xl backdrop-blur-xl"
    >
      {/* Header */}
      <div className="mb-3 flex items-center justify-between border-b border-white/[0.08] pb-3">
        <div className="flex items-center gap-1.5">
          <Crosshair className="h-3.5 w-3.5 text-cyan-400" strokeWidth={1.75} />
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Custom Perturbation
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="rounded border border-white/10 bg-slate-900 px-2 py-0.5 text-[11px] text-cyan-300 tabular-nums">
            {params.lat.toFixed(1)}°N, {params.lon.toFixed(1)}°E
          </span>
          <button
            type="button"
            onClick={onClose}
            className="cursor-pointer rounded-md border border-white/10 bg-slate-900/80 p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
            title="Close custom perturbation"
          >
            <X className="h-3.5 w-3.5" strokeWidth={1.75} />
          </button>
        </div>
      </div>

      {/* 2x2 Preset Grid */}
      <div className="mb-3.5 grid grid-cols-2 gap-1.5">
        {CUSTOM_PRESETS.map((preset) => {
          const Icon = preset.icon;
          return (
            <button
              key={preset.id}
              type="button"
              onClick={() => onChange({ ...params, ...preset.patch })}
              className="flex h-7 cursor-pointer items-center gap-1.5 rounded-md border border-white/[0.07] bg-slate-900/80 px-2.5 text-[11px] font-medium text-slate-200 transition hover:bg-slate-800"
            >
              <Icon className={`h-3.5 w-3.5 shrink-0 ${preset.iconClass}`} strokeWidth={1.75} />
              <span className="truncate">{preset.label}</span>
            </button>
          );
        })}
      </div>

      {/* Clean Slider Stack */}
      <div className="grid grid-cols-2 gap-x-3 gap-y-2.5">
        <div className="col-span-2">
          <div className="mb-1 flex items-center justify-between">
            <span className="text-[11px] text-slate-400">Epicenter Radius</span>
            <span className="text-[11px] font-semibold text-slate-200 tabular-nums">
              {params.radiusDeg.toFixed(1)}°
            </span>
          </div>
          <Slider
            min={2}
            max={8}
            step={0.5}
            value={[params.radiusDeg]}
            onValueChange={([val]) => onChange({ ...params, radiusDeg: val })}
          />
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between">
            <span className="text-[11px] text-slate-400">Δ Temp</span>
            <span className="text-[11px] font-semibold text-slate-200 tabular-nums">
              {params.dTempC > 0 ? '+' : ''}{params.dTempC.toFixed(1)}°C
            </span>
          </div>
          <Slider
            min={-8}
            max={8}
            step={0.5}
            value={[params.dTempC]}
            onValueChange={([val]) => onChange({ ...params, dTempC: val })}
          />
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between">
            <span className="text-[11px] text-slate-400">Δ Moisture</span>
            <span className="text-[11px] font-semibold text-slate-200 tabular-nums">
              {params.dMoistPct > 0 ? '+' : ''}{params.dMoistPct}%
            </span>
          </div>
          <Slider
            min={-50}
            max={50}
            step={5}
            value={[params.dMoistPct]}
            onValueChange={([val]) => onChange({ ...params, dMoistPct: val })}
          />
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between">
            <span className="text-[11px] text-slate-400">Δ Wind</span>
            <span className="text-[11px] font-semibold text-slate-200 tabular-nums">
              {params.dWindPct > 0 ? '+' : ''}{params.dWindPct}%
            </span>
          </div>
          <Slider
            min={-80}
            max={100}
            step={10}
            value={[params.dWindPct]}
            onValueChange={([val]) => onChange({ ...params, dWindPct: val })}
          />
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between">
            <span className="text-[11px] text-slate-400">Δ Pressure</span>
            <span className="text-[11px] font-semibold text-slate-200 tabular-nums">
              {params.dPressHpa > 0 ? '+' : ''}{params.dPressHpa} hPa
            </span>
          </div>
          <Slider
            min={-20}
            max={20}
            step={1}
            value={[params.dPressHpa]}
            onValueChange={([val]) => onChange({ ...params, dPressHpa: val })}
          />
        </div>
      </div>

      {/* Footer Action */}
      <div className="pt-3.5">
        <button
          type="button"
          disabled={simulating}
          onClick={() => onLaunch(params)}
          className="flex h-8 w-full cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/15 text-xs font-medium text-cyan-200 transition-all hover:bg-cyan-500/25 disabled:opacity-50"
        >
          <Zap className="h-3.5 w-3.5" strokeWidth={1.75} />
          <span>{simulating ? 'Simulating Wave...' : 'Apply & Animate Wave'}</span>
        </button>
      </div>
    </GlassPanel>
  );
}
