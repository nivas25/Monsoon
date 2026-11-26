# V1 + DirectRegimeNet — evaluation of the served system

Evaluated as served. `serve.py` loads `weights/india_film_unet_seed42.pt`, `weights/direct_regime_fold0.pt`, and `weights/fusion_beta_fold0.json`. No weights were changed. One real window through `simulate()` matched the batched fuse to a max absolute difference of 0. The null perturbation matches the unperturbed forecast exactly (`max_abs_diff = 0`).

Numbers below are from `logs/eval_v1_direct.json` and `logs/eval_v1_direct_windows.json`, 719 windows whose inputs and 10-day targets sit in 2020–2021. Torch used 4 threads.

## What this means for the official score

The schema validator passed all six checks (`health`, JSON lists, base64, no perturbation, warm ocean, zeros).

A 10-step call is far under the 5 s limit once the client reaches the server directly:

| Clock | Mean | Max |
| --- | --- | --- |
| Model only, in process, 10 calls | 263 ms | 282 ms |
| Server `inference_ms` on the official client | 280–320 ms | 371 ms |
| Official client to `127.0.0.1`, 8 calls | 0.50 s | 0.57 s |
| `benchmark_cpu.py` HTTP to `127.0.0.1`, 20 calls | 481 ms | 539 ms |
| Official client to `localhost` on this Windows machine | 2.53 s | 2.59 s |

The `localhost` figure is a Windows detour: `uvicorn` is bound to `0.0.0.0`, the client tries `::1` first, and that attempt takes about 2.1 s before it falls back to IPv4. The validator still printed `RESULT: all checks passed`. A Linux judge that connects to `127.0.0.1` pays the 0.5 s number. Working set after those calls was 253 MB, private bytes 387 MB, peak working set 265 MB. The sandbox limit is 6 GB.

The shock score on the eight monsoon dates and the two official shocks is **14.53 / 15**. The null is bitwise, so it does not halve the points. Six of the eight dates score 15/15. Year-day 186 (2020, warm Bay) and year-day 203 (2021, Arabian winds) each miss only the outward-propagation check, which is 13.125/15 if a judge picks that single window. The 14.77 figure is V1 alone on this same suite. V1 misses only the Bay case. Fusion also misses the Arabian case. Both responses stay finite, local on day 1, and inside 5 standard deviations.

Forecast skill on the official contract is an average over **five** hidden windows, not the pooled RMSE of a whole season. Against the grader’s own climate (366-day calendar, 15-day smooth, fit here on 2005–2019 only):

| Lead | Pooled skill | Mean of per-window skill | Windows with negative skill |
| --- | --- | --- | --- |
| Day 1 | 0.181 | 0.129 | 6.4% |
| Day 4 | 0.089 | 0.017 | 38.5% |
| Day 8 | 0.020 | −0.028 | 59.0% |

Two thousand random draws of five windows, scored the way `forecast_points` averages a list of window skills (`SS_REF = 0.12`, `CSI_SS_REF = 0.10`):

| | Mean | 10th | Median | 90th |
| --- | --- | --- | --- | --- |
| RMSE points / 30 | 10.3 | 1.6 | 10.3 | 18.3 |
| CSI points / 15 | 9.9 | 1.9 | 11.0 | 15.0 |
| Forecast points / 45 | 20.3 | 8.2 | 20.5 | 31.7 |

Pooled seasonal RMSE still looks strong because the large-error days dominate it. The mean of the per-window ratios does not. Day 8 is a small pooled win and a per-window loss.

Round 2’s “beat persistence at day 4” gate is in good shape on the seasonal numbers. Day-4 RMSE is below persistence on every channel (for example temperature 1.605 K versus 1.918 K, rain 6.67 mm versus 9.26 mm). 93% of windows have positive mean skill against persistence at day 4. The harder reference that day is the smooth climate, and 18% of windows lose to it.

## Skill against persistence and climatology

Skill is `1 − RMSE / min(RMSE_persistence, RMSE_climatology)`, latitude-weighted, channels `t2m, tp, u10, v10, msl, tcwv`. Persistence holds the last input day fixed. Two climates are reported. The 6-harmonic climate is the one inside the checkpoints. The smooth climate is `monsoon_r1.stats.climatology` on the training years. CSI at 10 mm and 25 mm is identical for `>=` and `>` on this set, so the grader’s strict `tp > 10` does not move these rain scores.

Day 1 is locked to V1 (`beta[0] = 0`). Its skill matches the V1 evaluation to four decimals.

### Pooled, 6-harmonic climate

| Channel | D1 SS | D4 SS | D8 SS | D1 RMSE | Pers | Clim | D4 RMSE | Pers | Clim | D8 RMSE | Pers | Clim |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t2m (K) | 0.074 | 0.097 | 0.029 | 0.950 | 1.026 | 1.777 | 1.605 | 1.918 | 1.777 | 1.724 | 2.249 | 1.776 |
| tp (mm/day) | 0.252 | 0.053 | 0.020 | 4.733 | 6.329 | 7.044 | 6.669 | 9.257 | 7.040 | 6.900 | 9.372 | 7.041 |
| u10 (m/s) | 0.146 | 0.110 | 0.036 | 0.932 | 1.091 | 1.668 | 1.486 | 2.017 | 1.669 | 1.609 | 2.227 | 1.669 |
| v10 (m/s) | 0.190 | 0.083 | 0.021 | 0.899 | 1.111 | 1.467 | 1.344 | 1.945 | 1.466 | 1.435 | 1.990 | 1.465 |
| msl (Pa) | 0.207 | 0.108 | 0.037 | 157.1 | 198.2 | 284.1 | 253.3 | 341.3 | 283.9 | 273.1 | 378.6 | 283.6 |
| tcwv (kg/m²) | 0.218 | 0.140 | 0.039 | 2.931 | 3.748 | 6.454 | 5.556 | 7.505 | 6.461 | 6.217 | 8.343 | 6.470 |
| Mean | **0.181** | **0.098** | **0.030** | | | | | | | | | |

Training-style composite `mean(ss1, ss4, ss8) + 0.25 * mean(CSI skill at 10 mm)` is **0.144**.

### Pooled, 366-day smooth climate

Day-1 skill is unchanged because persistence is the tighter reference that day. From day 4 the smooth rain climate is harder (RMSE about 6.78 mm versus 7.04 mm for the harmonics).

| Channel | D4 SS | D8 SS | D4 clim RMSE | D8 clim RMSE |
| --- | --- | --- | --- | --- |
| t2m (K) | 0.088 | 0.019 | 1.759 | 1.757 |
| tp (mm/day) | 0.016 | **−0.018** | 6.780 | 6.781 |
| u10 (m/s) | 0.107 | 0.034 | 1.665 | 1.665 |
| v10 (m/s) | 0.080 | 0.016 | 1.460 | 1.459 |
| msl (Pa) | 0.100 | 0.029 | 281.5 | 281.3 |
| tcwv (kg/m²) | 0.141 | 0.040 | 6.470 | 6.478 |
| Mean | **0.089** | **0.020** | | |

Day-8 rain is worse than the smooth climate (6.90 mm versus 6.78 mm) and still well ahead of persistence (9.37 mm). Per-window mean skill by channel at day 8 is negative on five of the six channels. Only `tcwv` stays positive (+0.005). Rain is the weakest (−0.074).

Fraction of windows whose channel-mean skill beats each reference:

| Lead | Beats persistence | Beats smooth climate | Every channel beats persistence |
| --- | --- | --- | --- |
| 1 | 95.0% | 99.9% | 46.2% |
| 4 | 93.2% | 82.5% | 52.9% |
| 8 | 90.5% | 57.6% | 49.0% |

## Heavy rain

CSI pools every grid cell of the 719 windows. Thresholds are mm/day.

| Lead | Thr | POD | Precision | CSI | F1 | CSI persistence | CSI 6-harmonic | CSI smooth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 0.742 | 0.636 | 0.521 | 0.685 | 0.429 | 0.168 | 0.268 |
| 1 | 25 | 0.478 | 0.559 | 0.347 | 0.515 | 0.260 | 0.001 | 0.014 |
| 4 | 10 | 0.646 | 0.444 | 0.357 | 0.526 | 0.218 | 0.168 | 0.268 |
| 4 | 25 | 0.205 | 0.333 | 0.145 | 0.254 | 0.059 | 0.001 | 0.014 |
| 8 | 10 | 0.603 | 0.412 | 0.324 | 0.489 | 0.203 | 0.168 | 0.268 |
| 8 | 25 | 0.070 | 0.316 | 0.061 | 0.114 | 0.062 | 0.001 | 0.014 |

At 10 mm the model beats both references at days 1, 4, and 8, including the harder smooth climate (day 8: 0.324 versus 0.268). At 25 mm it leads at days 1 and 4 and loses day 8 to persistence by a small margin (0.0607 versus 0.0622). Day-8 hit rate at 25 mm is 7%.

CSI skill on a single window is noisy. Only some windows contain a 10 mm event, and five windows can easily miss the seasonal rate. That is why the draw table above has a 10th percentile of 1.9 CSI points and a 90th percentile of 15.

## Sharpness

Gradient magnitude of the forecast divided by the same quantity on the truth, averaged over channels. Standard-deviation ratio is next to it.

| Day | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grad | 0.895 | 0.835 | 0.815 | 0.809 | 0.804 | 0.802 | 0.800 | 0.798 | 0.793 | 0.790 |
| Std | 0.958 | 0.930 | 0.921 | 0.920 | 0.916 | 0.917 | 0.916 | 0.916 | 0.911 | 0.907 |

The field gets slightly smoother with lead and does not collapse. Day-8 gradient ratio by channel: t2m 0.966, tp 0.707, u10 0.718, v10 0.690, msl 0.885, tcwv 0.824. Wind and rain lose the most spatial contrast.

The anti-blur rule scores the mean spatial-variance ratio at day 8. The channel means are t2m 1.018, tp 1.044, u10 0.790, v10 0.776, msl 0.918, tcwv 0.934. All sit between 0.40 and 2.50, so the 719-window score is the full **10 / 10**. Rain is uneven across windows: 40% of windows have a rain variance ratio outside that band, and the 10th percentile is 0.21. A five-window average can still clear 0.40 because the seasonal mean is 1.04, and a draw stacked with those dull rain days is the way this point gets cut. Wind is milder (about 11–13% of windows outside the band, 10th percentile about 0.38).

## Official shocks

Eight monsoon year-days in 2020–2021: 152, 168, 186, 203, 221, 238, 256, 273. Each shock is the official delta. Checks are the grader’s four: non-zero, localised (at least 60% of day-1 response energy within 3 cells of the box), outward propagation by days 4–8 without a teleport faster than 8 cells/day, and stable (nothing above 5 channel standard deviations).

| Shock | Non-zero | Local day 1 | Propagates | Stable | No teleport | Near energy day 1 | Spread day 1 → 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Warm Bay | 8/8 | 8/8 | **7/8** | 8/8 | 8/8 | 0.876 | 6.38 → 10.15 |
| Arabian winds | 8/8 | 8/8 | **7/8** | 8/8 | 8/8 | 0.984 | 4.19 → 11.18 |
| Null (zeros vs omitted) | bitwise identical, max abs diff 0 | | | | | | |

Failures: warm Bay on year-day 186, near-fraction 0.66, propagation false. Arabian winds on year-day 203, near-fraction 0.97, propagation false. Nothing exploded. No NaN.

Mean change inside the box, shock minus baseline:

| Shock | Day | t2m (K) | tp (mm) | u10 | v10 | msl (Pa) | tcwv |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bay +3 K, +15% tcwv | 1 | +2.26 | +3.51 | +0.13 | −0.12 | −24 | +7.38 |
| Bay | 4 | +0.81 | +3.18 | +0.53 | +0.34 | −44 | +2.30 |
| Bay | 8 | +0.54 | −0.50 | +0.19 | +0.13 | +0.4 | −0.18 |
| Arabian −40% wind | 1 | −0.00 | +0.33 | −2.09 | −0.45 | +10 | +0.65 |
| Arabian | 4 | −0.05 | +1.03 | −0.51 | −0.15 | +3 | +1.15 |
| Arabian | 8 | −0.07 | +0.72 | −0.04 | −0.01 | −12 | +0.74 |

The Bay keeps about 2.3 K of the 3 K heat on day 1, moistens the column, rains more, and lowers pressure. The pressure drop deepens by day 4 (−44 Pa) while the heated area spreads. By day 8 the rain anomaly inside the box has flipped sign. Wind speed inside the Arabian box drops on all eight dates on day 1 (the imposed cut is visible). The wind anomaly is mostly gone by day 8. Arabian rain does not fall; it rises by a few tenths of a millimetre.

## Custom shocks a later judge might move

Same eight dates. These boxes are not in the 15 points. All eight dates stayed finite and stable (under 5 std) for every box.

| Region | Imposed on day 0 | Local | Propagates | No teleport | Near frac | Spread 1 → 8 |
| --- | --- | --- | --- | --- | --- | --- |
| Central India 18–26°N, 76–86°E | +4 K, −10% tcwv | 6/8 | 7/8 | 7/8 | 0.73 | 6.27 → 9.57 |
| Western Ghats 10–20°N, 73–78°E | +6 mm, +15% tcwv | 8/8 | **4/8** | 8/8 | 0.92 | 3.76 → 10.85 |
| Northeast 24–28°N, 90–97°E | +3 K, +15% tcwv | 8/8 | 7/8 | 7/8 | 0.91 | 3.44 → 14.13 |
| Northwest 24–30°N, 70–76°E | +2 K, −400 Pa | 7/8 | **2/8** | 7/8 | 0.79 | 4.04 → 13.62 |
| South 8–13°N, 76–80°E | +2.5 K, −10% tcwv | **5/8** | **4/8** | **5/8** | 0.65 | 5.00 → 11.33 |

Day-1 response inside the box:

| Region | t2m | tp | u10 | v10 | msl | tcwv |
| --- | --- | --- | --- | --- | --- | --- |
| Central India | +2.87 | +0.50 | +0.19 | +0.04 | −17 | −3.23 |
| Western Ghats | +0.09 | +4.29 | +0.06 | +0.08 | +12 | +5.42 |
| Northeast | +2.21 | +6.28 | +0.00 | −0.03 | −23 | +6.32 |
| Northwest | +1.40 | +0.24 | +0.07 | +0.17 | −303 | +0.99 |
| South | +1.71 | +1.10 | +0.18 | +0.05 | −9 | −2.55 |

Heat and moisture shocks show up on day 1 in the right place: the Bay, the Northeast, and Central India keep most of the temperature and moisture anomaly and lower pressure. The Ghats keep most of the added rain (+4.3 mm of the +6 mm) and stay tightly local, then fail the propagation test on half the dates because the outside energy does not keep growing the way the checker demands. The northwest pressure cut is the weak dynamical case: day 1 holds −303 Pa of the −400 Pa, and by day 8 the inside anomaly is −8 Pa. Propagation passes on 2 of 8 dates. The small south box is the localisation risk. Year-days 186 and 168 put only about half the day-1 energy near the box, and a few dates trip the teleport check.

No custom shock produced NaN, negative rain, or a value outside the clamps.

## Edge cases and physical bounds

Steps 8, 10, and 12 on a real monsoon window, with and without a perturbation:

| Steps | Shape | Null max abs | Warm-Bay max abs | Official validity | Spec clamps |
| --- | --- | --- | --- | --- | --- |
| 8 | 8×6×32×36 | 0 | 74.25 | pass | pass |
| 10 | 10×6×32×36 | 0 | 74.25 | pass | pass |
| 12 | 12×6×32×36 | 0 | 74.25 | pass | pass |

The first 8 days of a 10-day call match the 8-day call exactly. The first 10 days of a 12-day call match the 10-day call exactly. Leads past day 10 reuse the day-10 fusion weight. The official score asks for 10 steps, so that path is not what the judge grades. An extreme perturbation (+400 K, −50 mm, −20 kPa, −30 kg/m²) comes back finite and inside the clamps. A synthetic state of the kind the validator builds also passes.

Across all 719 forecasts, zero windows failed the official validity gate or the tighter clamps (rain 0–450, wind ±45, pressure 92–106 kPa, tcwv 0.15–120, temperature inside −40 to +60 °C with the float32 floor above 233.15). Ranges actually reached: t2m 242.8–312.5 K, tp 0–128.0 mm, u10 −9.5–15.2 m/s, v10 −8.8–17.0 m/s, msl 98.7–104.6 kPa, tcwv 0.15–81.0 kg/m².

## Weak points to expect

- Day-8 skill against the smooth climate is thin in the pooled RMSE (+0.020) and negative as a per-window average (−0.028). Rain at day 8 loses to that climate.
- A five-window skill score will move around. The middle of the draws is about 20 of 45 forecast points, not the mid-30s a pooled season suggests.
- Day-8 CSI at 25 mm is 0.061 against persistence at 0.062. The hit rate is 7%.
- Shock propagation fails on two of sixteen official cases. A judge who lands on year-day 186 or 203 scores 13.125/15. Other regional tests, especially a pressure anomaly over the northwest and a small southern box, fail propagation or localisation more often.
- Rain and wind are the smoothest fields by day 8. About 40% of windows keep less than 40% of the true rain variance that day. The seasonal anti-blur score is still full marks.
- On this Windows machine, `http://localhost:8000` costs about 2.5 s because of the IPv6 fallback. It still passes. The model itself is about 0.3 s.

The test server was shut down after the timing run.
