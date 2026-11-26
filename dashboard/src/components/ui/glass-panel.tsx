import * as React from 'react';
import { cn } from '@/lib/utils';

export interface GlassPanelProps extends React.HTMLAttributes<HTMLDivElement> {
  variant?: 'default' | 'elevated';
}

export const GlassPanel = React.forwardRef<HTMLDivElement, GlassPanelProps>(
  ({ className, variant = 'default', ...props }, ref) => (
    <div
      ref={ref}
      className={cn(
        'rounded-2xl border border-white/[0.11] backdrop-blur-xl shadow-[0_10px_36px_rgba(2,6,18,0.58)] ring-1 ring-inset ring-white/[0.04]',
        variant === 'elevated'
          ? 'bg-[#060b18]/78'
          : 'bg-[#060b18]/62',
        className
      )}
      {...props}
    />
  )
);
GlassPanel.displayName = 'GlassPanel';
