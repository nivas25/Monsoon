import * as React from 'react';
import { cn } from '@/lib/utils';

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: 'cyan' | 'amber' | 'neutral';
}

export function Badge({
  className,
  variant = 'neutral',
  ...props
}: BadgeProps) {
  return (
    <span
      className={cn(
        'inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium tracking-wide',
        variant === 'cyan' &&
          'border-cyan-400/35 bg-cyan-400/15 text-cyan-200',
        variant === 'amber' &&
          'border-amber-400/35 bg-amber-400/15 text-amber-200',
        variant === 'neutral' &&
          'border-white/15 bg-white/5 text-slate-300',
        className
      )}
      {...props}
    />
  );
}
