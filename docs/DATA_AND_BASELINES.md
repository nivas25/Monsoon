# Data and baselines

Validation years **2020–2021**, 719 windows. Every window has a 3-day history and a 10-day target inside the split. Climatology is fit on **2005–2019 only**. Numbers below are the operational climate used by the model: 3-harmonic series plus a 15-day smoothed 365-bin residual (`C = smoothed day-of-year mean`, rain clipped at 0, `tcwv` at 0.2). Source file: `logs/baselines.json`, produced by `python -m training.baselines`.

## File schema

`data/india_climate_train.nc` (122,831,709 bytes, gitignored, not present at evaluation):

| Variable | Shape | Notes |
| --- | --- | --- |
| `data` | `[6209, 6, 32, 36]` float32 | Daily, channel order `t2m, tp, u10, v10, msl, tcwv` |
| `static` | `[2, 32, 36]` | `0` land-sea mask in `[0, 1]` (mean 0.63). `1` orography metres = geopotential / 9.80665, range about −0.16 to 5284 m, mean 1216 m |
| `time` | `[6209]` | `days since 2005-01-01`, calendar `proleptic_gregorian`. First day that origin, last day 2021-12-31 |
| `lat` | `[32]` | 6.5, 7.5, …, 37.5 ascending |
| `lon` | `[36]` | 65.5, 66.5, …, 100.5 ascending |

`data/stats.json` (internal normalisation only; the API is physical):

| Channel | Mean | Std |
| --- | --- | --- |
| t2m (K) | 292.3568 | 13.4636 |
| tp (mm/day) | 3.6181 | 7.5533 |
| u10 (m/s) | 0.8877 | 2.8990 |
| v10 (m/s) | 0.1913 | 2.4270 |
| msl (Pa) | 101122.08 | 619.020 |
| tcwv (kg/m²) | 30.0335 | 20.4944 |

Both arrays are copied into the checkpoint as buffers. Inference does not open either file.

## Split

| Split | Years | Days | Role |
| --- | --- | --- | --- |
| Train | 2005–2019 | 5,478 | Fit `W` and the residual table. Sample training windows. |
| Validation | 2020–2021 | 731 (2020 is a leap year) | Baselines and model selection. Two full monsoon cycles. |

A legal `t0` (the last input day) runs from `split_start + 2` through `split_end − 10` inclusive, so the history and a 10-day target stay inside the split. That yields **719** validation windows and about 5,466 training windows. Each epoch draws 3,200 of the training windows. `doy` for the API is `sin/cos(2π · tm_yday / 365)`.

The hidden grader (2023–2024) builds its own climatology with `monsoon_r1.stats.climatology`: 366 leap-year slots, 15-day circular smooth. Our 365-bin table is the same estimator indexed by the angle the API actually sends. Baseline RMSE below is therefore the right target for this checkpoint, and it is within a few pascals of a pure day-of-year climate on `msl` (the channel three harmonics miss).

## How the scores are computed

- **Persistence:** repeat `X(t0)` for every lead.
- **Climatology:** `C(doy of the target day)`.
- **RMSE / MAE:** latitude-weighted with `cos(lat)` renormalised to mean 1, same weights as `monsoon_r1.scoring.rmse_lat`.
- **nRMSE:** RMSE / `stats.json` std.
- **Better RMSE:** the smaller of persistence and climatology. Grader skill is `SS = 1 − RMSE_model / RMSE_better`.
- **Rain scores** here use `tp ≥ threshold` (the brief). The official scorer uses strict `tp > 10` for the 15-point CSI term. On continuous millimetres the two counts differ by the exact-10 pixels only.
- **Hit rate (POD)** = hits / (hits + misses). **CSI** = hits / (hits + misses + false alarms). **F1** = 2 hits / (2 hits + misses + false alarms).

## Lead day 1 — persistence is better on every channel

| Channel | Pers RMSE | Pers MAE | Pers nRMSE | Clim RMSE | Clim MAE | Clim nRMSE | Better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t2m (K) | 1.026 | 0.668 | 0.076 | 1.768 | 1.179 | 0.131 | persistence |
| tp (mm/day) | 6.329 | 2.585 | 0.838 | 6.786 | 3.216 | 0.898 | persistence |
| u10 (m/s) | 1.091 | 0.746 | 0.376 | 1.668 | 1.127 | 0.575 | persistence |
| v10 (m/s) | 1.111 | 0.753 | 0.458 | 1.463 | 0.992 | 0.603 | persistence |
| msl (Pa) | 198.22 | 126.48 | 0.320 | 282.49 | 200.13 | 0.456 | persistence |
| tcwv (kg/m²) | 3.748 | 2.552 | 0.183 | 6.470 | 4.606 | 0.316 | persistence |

## Lead day 4 — climatology is better on every channel

This is the hard gate: a model that only repeats yesterday loses to climate by day 4. Beating the **better** reference means beating climate, not persistence.

| Channel | Pers RMSE | Pers MAE | Pers nRMSE | Clim RMSE | Clim MAE | Clim nRMSE | Better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t2m (K) | 1.918 | 1.278 | 0.142 | 1.768 | 1.179 | 0.131 | climatology |
| tp (mm/day) | 9.257 | 4.074 | 1.226 | 6.782 | 3.213 | 0.898 | climatology |
| u10 (m/s) | 2.017 | 1.381 | 0.696 | 1.670 | 1.128 | 0.576 | climatology |
| v10 (m/s) | 1.945 | 1.315 | 0.802 | 1.462 | 0.991 | 0.602 | climatology |
| msl (Pa) | 341.33 | 232.66 | 0.551 | 282.35 | 200.08 | 0.456 | climatology |
| tcwv (kg/m²) | 7.505 | 5.187 | 0.366 | 6.478 | 4.610 | 0.316 | climatology |

Day-4 climate margin the model must clear (RMSE persistence − RMSE climate): t2m 0.150 K, tp 2.475 mm, u10 0.348 m/s, v10 0.483 m/s, msl 59.0 Pa, tcwv 1.027 kg/m².

## Lead day 8 — climatology is better on every channel

| Channel | Pers RMSE | Pers MAE | Pers nRMSE | Clim RMSE | Clim MAE | Clim nRMSE | Better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| t2m (K) | 2.249 | 1.493 | 0.167 | 1.767 | 1.178 | 0.131 | climatology |
| tp (mm/day) | 9.372 | 4.195 | 1.241 | 6.783 | 3.214 | 0.898 | climatology |
| u10 (m/s) | 2.227 | 1.510 | 0.768 | 1.670 | 1.128 | 0.576 | climatology |
| v10 (m/s) | 1.990 | 1.350 | 0.820 | 1.461 | 0.990 | 0.602 | climatology |
| msl (Pa) | 378.63 | 262.23 | 0.612 | 282.07 | 200.35 | 0.456 | climatology |
| tcwv (kg/m²) | 8.343 | 5.816 | 0.407 | 6.486 | 4.614 | 0.316 | climatology |

## Heavy rain

Thresholds on `tp`. Climatology almost never reaches 25 mm/day (the smoothed mean sits near the seasonal rate), so its CSI at 25 mm is about 0.013. Persistence still hits some of yesterday’s heavy cells at day 1 and then forgets them.

| Lead | Threshold | Pers POD | Pers CSI | Pers F1 | Clim POD | Clim CSI | Clim F1 | Better CSI |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ≥ 10 mm | 0.6011 | 0.4294 | 0.6008 | 0.3908 | 0.2671 | 0.4216 | persistence 0.4294 |
| 1 | ≥ 25 mm | 0.4130 | 0.2601 | 0.4128 | 0.0135 | 0.0133 | 0.0262 | persistence 0.2601 |
| 4 | ≥ 10 mm | 0.3582 | 0.2178 | 0.3577 | 0.3914 | 0.2674 | 0.4219 | climatology 0.2674 |
| 4 | ≥ 25 mm | 0.1117 | 0.0591 | 0.1116 | 0.0135 | 0.0133 | 0.0262 | persistence 0.0591 |
| 8 | ≥ 10 mm | 0.3385 | 0.2034 | 0.3381 | 0.3914 | 0.2673 | 0.4219 | climatology 0.2673 |
| 8 | ≥ 25 mm | 0.1173 | 0.0622 | 0.1172 | 0.0135 | 0.0133 | 0.0262 | persistence 0.0622 |

Official 15-point term uses only the 10 mm line, and the reference is the **higher** CSI. Full points want CSI skill ≥ 0.10:

- Day 1: CSI ≥ `0.4294 + 0.10 · (1 − 0.4294) = 0.486`.
- Day 4: CSI ≥ `0.2674 + 0.10 · (1 − 0.2674) = 0.341`.
- Day 8: CSI ≥ `0.2673 + 0.10 · (1 − 0.2673) = 0.341`.

The 25 mm line is reported for the brief and for Stage 2. It is not in the automated 15 points. False-alarm ratios at ≥ 10 mm are about 0.40 (persistence, day 1) and 0.54 (climatology, all leads).

## What this implies for the model

Day-1 t2m persistence RMSE is 1.03 K. A restoring factor near 0.84 and a small advection rate (`κ ≈ 0.20`, cap 2 cells/day) are there so the network does not throw that away. By day 4 the same restoring factor is what beats persistence, and the residual network has to beat the smoothed seasonal mean on top of that. Heavy-rain CSI at day 1 has to clear 0.49 to take the full rain points; the early Modal epochs are already printing day-1 CSI near 0.49 on the 48-window monitor set (see the training log). The full 719-window confirmation is Phase 4.
