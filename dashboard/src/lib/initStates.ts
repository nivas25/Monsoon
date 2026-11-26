import { INDIA_GRID } from '@/lib/constants';

/**
 * Generates a physically plausible 3-day [3, 6, 32, 36] July composite
 * initial state window sent as input (`init_states`) to POST /simulate.
 * Contains ONLY the 3 starting input days — never any forecast rollout.
 */
export function buildInitialClimateState(): number[][][][] {
  const { historyDays, latCount, lonCount, latMin, lonMin } = INDIA_GRID;

  return Array.from({ length: historyDays }, (_, t) =>
    Array.from({ length: 6 }, (__, c) =>
      Array.from({ length: latCount }, (___, i) => {
        const lat = latMin + i;
        return Array.from({ length: lonCount }, (____, j) => {
          const lon = lonMin + j;
          const wave = Math.sin((lat - 10) * 0.18 + t * 0.25) * Math.cos((lon - 75) * 0.14);

          switch (c) {
            case 0: // t2m (K)
              return 301 - Math.max(0, lat - 26) * 1.4 + wave * 2.2;
            case 1: // tp (mm/day)
              return Math.max(0, 4.5 + wave * 7.5 + (lat < 22 && lon > 74 ? 5.0 : 0));
            case 2: // u10 (m/s)
              return 2.4 + wave * 3.1;
            case 3: // v10 (m/s)
              return 1.2 + Math.sin((lon - 70) * 0.2) * 2.4;
            case 4: // msl (Pa)
              return 100950 + (lat - 20) * 18 - wave * 190;
            case 5: // tcwv (kg/m2)
              return Math.max(4, 44 - Math.max(0, lat - 27) * 2.2 + wave * 6.5);
            default:
              return 0;
          }
        });
      })
    )
  );
}
