# Validation and shock report — IndiaFiLM-UNet

## Previous served system (V1 + DirectRegimeNet)

Until the four-checkpoint assembly, `serve.py` loaded V1 (`weights/india_film_unet_seed42.pt`) and DirectRegimeNet fold 0 (`weights/direct_regime_fold0.pt`) and fused them with `weights/fusion_beta_fold0.json`. The full write-up, including the 5-window draw, custom regional shocks, timing, and bounds, is `docs/V1_DIRECT_EVALUATION.md`. Raw numbers are `logs/eval_v1_direct.json` and `logs/eval_v1_direct_windows.json`.

On all 719 windows of 2020–2021 the pooled skill versus the 6-harmonic climate is **0.181 / 0.098 / 0.030**. Versus the grader’s 366-day smooth climate it is **0.181 / 0.089 / 0.020**. The eight-date official shock score is **14.53 / 15**, with a bitwise null. That 14.53 is the fused system. The 14.77 figure is V1 alone, which misses only the Bay year-day 186 propagation check. Fusion also misses Arabian year-day 203 propagation. The schema validator passed. A 10-step call is about 0.3 s inside the process and about 0.5 s through the official client to `127.0.0.1`.

## V1 per-channel bottleneck audit

Source: `logs/eval_film.json`, checkpoint `weights/india_film_unet_seed42.pt`, epoch 13, 719 windows in 2020–2021. Skill is against `min(RMSE_persistence, RMSE_6harmonic)`.

| Channel | ss1 | ss4 | ss8 | What limits the lead |
| --- | --- | --- | --- | --- |
| t2m | 0.074 | 0.048 | **−0.024** | Day 8 is worse than climate (1.819 K vs 1.776 K). Largest single drag on ss8. |
| tp | 0.252 | 0.028 | 0.002 | Strong at day 1, almost no edge by day 8. |
| u10 | 0.146 | 0.099 | 0.023 | Still ahead of climate at day 8. |
| v10 | 0.190 | 0.075 | **−0.001** | Tied with climate at day 8. |
| msl | 0.207 | 0.099 | 0.021 | Still ahead at day 8. |
| tcwv | 0.218 | 0.120 | 0.013 | Best day-4 channel. Thin day-8 edge. |
| Mean | **0.181** | **0.078** | **0.006** | Day 8 is a six-channel tie, not a forecast. |

| Lead | csi10 model / pers / clim | csi25 model / pers / clim |
| --- | --- | --- |
| 1 | 0.521 / 0.429 / 0.168 | 0.347 / 0.260 / 0.001 |
| 4 | 0.350 / 0.218 / 0.168 | 0.142 / 0.059 / 0.001 |
| 8 | 0.316 / 0.203 / 0.168 | 0.054 / 0.062 / 0.001 |

Day-8 rain at 25 mm is the CSI miss: 0.054 versus persistence 0.062.

Sharpness holds. Gradient ratio 0.895 / 0.822 / 0.810 / 0.802 at days 1, 4, 8, and 10. Standard-deviation ratio 0.958 / 0.935 / 0.933 / 0.925. No blur.

Shock score **14.77 / 15** on the two official shocks plus a bitwise null (`max_abs_diff = 0`).

| Shock | Near energy day 1 | Localised | Propagates | Stable | No teleport | Spread day 1 → 8 |
| --- | --- | --- | --- | --- | --- | --- |
| Warm Bay | 0.876 | 8/8 | 7/8 | 8/8 | 8/8 | 6.38 → 10.67 |
| Arabian wind | 0.984 | 8/8 | 8/8 | 8/8 | 8/8 | 4.19 → 11.03 |
| Central India heat | 0.728 | 6/8 | 7/8 | 8/8 | 7/8 | 6.27 → 10.40 |

The only official miss is Bay year-day 186, which fails outward propagation. Cross-variable coupling inside the Bay box on day 1 is +2.26 K, +3.51 mm, −24 Pa, +7.38 kg/m². Day 4 deepens the pressure drop to −64 Pa while the heat leaves the box. That localisation is the property V2 must not give away: day-1 fusion weight stays at 0.

## Gate 1 — V1 plus DirectRegimeNet (coarse fusion)

Checkpoint pair: V1 epoch 13 and DirectRegimeNet epoch-15 EMA. 719 windows, 2020–2021. Beta is fit per lead and channel inside the cap `[0, 0.25, 0.45, 0.70, 0.80, 0.85, 0.90, 0.92, 0.92, 0.92]`, with day 1 locked at 0. Fine alpha was searched and rejected. Numbers are in `logs/eval_fusion.json`.

| System | ss1 | ss4 | ss8 | csi10 (1/4/8) | csi25 (1/4/8) | grad day 8 | shock | null |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V1 | 0.181 | 0.078 | 0.006 | 0.521 / 0.350 / 0.316 | 0.347 / 0.142 / 0.054 | 0.810 | 14.77 | 0 |
| V1 + Direct | 0.181 | 0.098 | 0.030 | 0.521 / 0.357 / 0.324 | 0.347 / 0.145 / 0.061 | 0.798 | 14.53 | 0 |

Day-8 channel skill for the fused field is t2m 0.029, tp 0.020, u10 0.036, v10 0.021, msl 0.037, tcwv 0.039. Temperature is no longer worse than climate. Day-8 CSI at 25 mm is 0.061, up from 0.054 and still just under persistence at 0.062.

Gradient ratio through day 10 is 0.895, 0.835, 0.815, 0.809, 0.804, 0.802, 0.800, 0.798, 0.793, 0.790. Standard-deviation ratio at days 1, 4, 8, and 10 is 0.958, 0.920, 0.916, 0.907. The field is a little smoother than V1 at long lead and stays well above a flat forecast.

The fused shock score uses the same eight dates and both official shocks. Two propagation checks fail: warm Bay on year-day 186, and Arabian wind on year-day 203. Everything else in those four checks passes, and the null difference is 0. Score 14.53 / 15.

## Gate 2 — AR-V2 plus the same direct head

`weights/india_film_unet_v2_fold0.pt` is the epoch-17 EMA. Beta was refit on all 719 windows. Detail is in `logs/eval_gate2.json`.

| System | ss1 | ss4 | ss8 | csi10 (1/4/8) | csi25 (1/4/8) | shock | null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AR-V2 | 0.192 | 0.089 | 0.006 | 0.527 / 0.351 / 0.314 | 0.369 / 0.158 / 0.075 |  |  |
| AR-V2 + Direct | 0.192 | 0.101 | 0.027 | 0.527 / 0.355 / 0.320 | 0.369 / 0.154 / 0.079 | 14.77 | 0 |
| V1 + Direct | 0.181 | 0.098 | 0.030 | 0.521 / 0.357 / 0.324 | 0.347 / 0.145 / 0.061 | 14.53 | 0 |

Day-8 skill and day-4/8 CSI at 10 mm are higher for V1 + Direct. Day-1 skill, 25 mm CSI, and the shock score are higher for AR-V2 + Direct. The autoregressive backbone kept for the ensemble is V1. AR-V2 restored the 14.77 shock score and pushed day-8 CSI at 25 mm to 0.079, above persistence at 0.062, but that did not offset the day-8 skill loss.

Checkpoint: `weights/india_film_unet_seed42.pt`, epoch 13 of seed 42. Full held-out set: 719 windows in 2020–2021, 10-step rollouts. Raw numbers are in `logs/eval_film.json`.

Skill is latitude-weighted RMSE against the better of persistence and the 6-harmonic climate fit on 2005–2019. Precipitation climate is `expm1` of the log1p harmonic. The grader’s own climate is a 366-slot leap-year table with a 15-day smooth, and its rain CSI uses strict `tp > 10`. The numbers below use `tp >= 10` and `tp >= 25`. There is no second seed and no ensemble: day-8 skill on the training monitor stayed negative through stage 2, so seeds 102 and 202 were not trained.

## Forecast skill

Mean skill: day 1 **0.181**, day 4 **0.078**, day 8 **0.006**. Composite used during training, `mean(ss1, ss4, ss8) + 0.25 * mean(CSI skill)`, is **0.128** on these 719 windows.

| Channel | D1 RMSE | Pers | Clim | D1 SS | D4 RMSE | Pers | Clim | D4 SS | D8 RMSE | Pers | Clim | D8 SS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| t2m (K) | 0.950 | 1.026 | 1.777 | 0.074 | 1.692 | 1.918 | 1.777 | 0.048 | 1.819 | 2.249 | 1.776 | −0.024 |
| tp (mm/day) | 4.733 | 6.329 | 7.044 | 0.252 | 6.843 | 9.257 | 7.040 | 0.028 | 7.028 | 9.372 | 7.041 | 0.002 |
| u10 (m/s) | 0.932 | 1.091 | 1.668 | 0.146 | 1.504 | 2.017 | 1.669 | 0.099 | 1.630 | 2.227 | 1.669 | 0.023 |
| v10 (m/s) | 0.899 | 1.111 | 1.467 | 0.190 | 1.356 | 1.945 | 1.466 | 0.075 | 1.467 | 1.990 | 1.465 | −0.001 |
| msl (Pa) | 157.1 | 198.2 | 284.1 | 0.207 | 255.8 | 341.3 | 283.9 | 0.099 | 277.7 | 378.6 | 283.6 | 0.021 |
| tcwv (kg/m²) | 2.931 | 3.748 | 6.454 | 0.218 | 5.688 | 7.505 | 6.461 | 0.120 | 6.385 | 8.343 | 6.470 | 0.013 |

Day 1 beats persistence on every channel. Persistence is the harder reference that day. Day 4 beats the 6-harmonic climate on every channel. Day 8 beats it on tp, u10, msl, and tcwv. Day-8 t2m is 0.043 K worse than climate (RMSE 1.819 vs 1.776). Day-8 v10 is tied. The six-channel day-8 mean is still positive.

Using the published formula on these references, not on the grader’s hidden climate: mean of the three lead skills is 0.088, which is 22.1 of the 30 RMSE points (`SS_REF = 0.12`). CSI skill averages 0.157, above `CSI_SS_REF = 0.10`, which is the full 15 rain points. That estimate is not the official score.

## Heavy rain

| Lead | Thr | POD | Precision | CSI | F1 | CSI pers | CSI clim |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ≥ 10 | 0.742 | 0.636 | 0.521 | 0.685 | 0.429 | 0.168 |
| 1 | ≥ 25 | 0.478 | 0.559 | 0.347 | 0.515 | 0.260 | 0.001 |
| 4 | ≥ 10 | 0.633 | 0.440 | 0.350 | 0.519 | 0.218 | 0.168 |
| 4 | ≥ 25 | 0.214 | 0.296 | 0.142 | 0.248 | 0.059 | 0.001 |
| 8 | ≥ 10 | 0.584 | 0.407 | 0.316 | 0.480 | 0.203 | 0.168 |
| 8 | ≥ 25 | 0.064 | 0.266 | 0.054 | 0.103 | 0.062 | 0.001 |

At ≥ 10 mm/day the model beats both references at days 1, 4, and 8. At ≥ 25 mm/day it beats both at days 1 and 4, and loses to persistence at day 8 (0.054 vs 0.062). The 6-harmonic rain climate scores only 0.168 CSI at 10 mm, weaker than the old residual climate (~0.27), so this rain comparison is the easier of the two climatologies.

## Sharpness, days 1–10

Spatial-gradient magnitude ratio and spatial-std ratio, prediction over truth, averaged over channels. Both stay near 0.9. Nothing flattens.

| Day | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Grad ratio | 0.895 | 0.840 | 0.826 | 0.822 | 0.818 | 0.816 | 0.813 | 0.810 | 0.806 | 0.802 |
| Std ratio | 0.958 | 0.935 | 0.932 | 0.935 | 0.932 | 0.935 | 0.935 | 0.933 | 0.930 | 0.925 |

Day-8 variance ratio is about 0.87, inside the grader’s [0.40, 2.50] band.

## Shocks

Eight monsoon validation dates (year-days 152, 168, 186, 203, 221, 238, 256, 273). Each shock is the difference between a perturbed rollout and the unperturbed rollout. Official checks use `monsoon_r1.scoring.causality_checks`.

Null shock: `max_abs_diff = 0.0` on all eight dates. Bitwise identity holds.

| Shock | Near frac day 1 | Localised | Propagates | Stable | No teleport | Spread day 1 → 8 (cells) |
| --- | --- | --- | --- | --- | --- | --- |
| Warm Bay of Bengal | 0.876 | 8/8 | 7/8 | 8/8 | 8/8 | 6.38 → 10.67 |
| Weaker Arabian winds | 0.984 | 8/8 | 8/8 | 8/8 | 8/8 | 4.19 → 11.03 |
| Central India heatwave | 0.728 | 6/8 | 7/8 | 8/8 | 7/8 | 6.27 → 10.40 |

Scored with the grader’s two official shocks and a passing null, causality is **14.77 / 15**. The only official miss is the Bay case on year-day 186, which failed the outward-propagation check. The heatwave is not part of that 14.77. Alone it would score 11.72 / 15. Year-days 152, 186, and 256 are the imperfect heatwave cases.

Mean response inside the shock box:

| Shock | Day | t2m (K) | tp (mm) | u10 | v10 | msl (Pa) | tcwv |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bay +3 K, +15% tcwv | 1 | +2.26 | +3.51 | +0.13 | −0.12 | −24 | +7.38 |
| Bay | 4 | +0.33 | +4.24 | +0.67 | +0.32 | −64 | +2.31 |
| Bay | 8 | −0.07 | +0.13 | +0.52 | +0.59 | −30 | −0.30 |
| Arabian −40% wind | 1 | −0.00 | +0.33 | −2.09 | −0.45 | +10 | +0.65 |
| Arabian | 4 | +0.09 | +1.14 | −0.50 | −0.20 | +16 | +1.57 |
| Arabian | 8 | +0.07 | +0.82 | −0.06 | −0.08 | −5 | +0.92 |
| Heatwave +4 K, −10% tcwv | 1 | +2.87 | +0.50 | +0.19 | +0.04 | −17 | −3.23 |
| Heatwave | 4 | +0.48 | +0.50 | +0.17 | +0.12 | −54 | +0.00 |
| Heatwave | 8 | −0.05 | −0.64 | −0.10 | +0.02 | −3 | −0.30 |

The Bay shock keeps most of the +3 K on day 1, raises rain inside the box, and deepens a pressure drop through day 4 while the radius grows. The heatwave does the same with a drier column on day 1.

The Arabian wind shock stays in the box on day 1 and the wind anomaly fades by day 8. Rain over the broader land box 8–28°N, 75–88°E falls by 0.16 mm on day 1 and 0.26 mm on day 4. The Western Ghats slice 10–20°N, 73–78°E does not dry: mean rain there changes by +0.16, +0.62, and +0.57 mm on days 1, 4, and 8. Two of the eight dates (year-days 152 and 168) do dry the Ghats. The mean does not.

## Gate

Days 1 and 4 are a clear improvement on both references. Day 8 is a narrow mean win, with temperature still short of climatology and extreme-rain CSI short of persistence. Shocks are local, bounded, and bitwise-null. The checkpoint is the one wired into `serve.py`.

## Phase 0 — V3 baseline audit of the served fusion model

Measured by `python -m training.evaluate --system fusion` on 27 Nov 2026. Raw JSON: `logs/eval_baseline_v3audit.json`. Working weights were copied to `weights/v1_v2_backup/` before any V3 edit. No V2 training container was running.

2020–2021 has 731 calendar days. A forecast needs 2 input days and 10 target days inside the file, so the scored set is **719** windows. Skill is latitude-weighted `1 − RMSE / min(persistence, 6-harmonic climate)`.

| Channel | ss1 | ss4 | ss8 |
| --- | --- | --- | --- |
| t2m | 0.0744 | 0.0971 | 0.0288 |
| tp | 0.2521 | 0.0527 | 0.0199 |
| u10 | 0.1458 | 0.1096 | 0.0363 |
| v10 | 0.1905 | 0.0834 | 0.0206 |
| msl | 0.2075 | 0.1079 | 0.0369 |
| tcwv | 0.2181 | 0.1401 | 0.0392 |
| Mean | **0.1814** | **0.0985** | **0.0303** |

Among u10, v10, and tcwv, only **v10** is below the six-channel mean at day 4 and day 8. The V3 loss therefore uses channel weight 1.15 on v10 and 1.0 on u10 and tcwv. Precipitation keeps its own heavy-rain weights.

| Regime | n | ss1 | ss4 | ss8 |
| --- | --- | --- | --- | --- |
| Monsoon onset (1–20 Jun 2020 and 2021) | 40 | 0.1367 | 0.1142 | 0.0309 |
| Heavy rain (top 40, land max tp > 45 mm) | 40 | 0.2109 | 0.0604 | 0.0128 |
| Heatwave (top 40, Apr–Jun land t2m anomaly) | 40 | 0.1633 | 0.0997 | 0.0256 |
| Cyclone (top 35, domain min msl < 99800 Pa) | 35 | 0.2103 | 0.0710 | 0.0228 |
| Winter disturbance (top 35, Jan–Feb, north of 26.5°N) | 35 | 0.1880 | 0.0801 | 0.0501 |
| Mean of the five regimes | | **0.1818** | **0.0851** | **0.0285** |

Heavy rain is the weak regime at day 4 and day 8.

| Lead | csi10 model / persistence / climate | csi25 model / persistence / climate |
| --- | --- | --- |
| 1 | 0.5211 / 0.4294 / 0.1681 | 0.3471 / 0.2601 / 0.0006 |
| 4 | 0.3568 / 0.2178 / 0.1684 | 0.1454 / 0.0591 / 0.0006 |
| 8 | 0.3240 / 0.2034 / 0.1684 | 0.0607 / 0.0622 / 0.0006 |

Day-8 rain at 25 mm is still just under persistence.

Gradient ratio (mean of the six channels) at days 1, 4, 8, and 10 is **0.895 / 0.809 / 0.798 / 0.790**. Standard-deviation ratio is **0.958 / 0.920 / 0.916 / 0.908**. Day 1 clears 0.85. Days 4, 8, and 10 do not. Per-channel gradient ratio at day 8 is t2m 0.966, tp 0.707, u10 0.718, v10 0.690, msl 0.885, tcwv 0.824.

Official shock score on the eight monsoon dates is **14.5312 / 15**. Null `max_abs_diff` is **0.0**. The central-India heatwave is reported in the same JSON and is not part of the 15-point official score.

## Fold 0 V3 blend

The blend below is `(V1-AR + V3-AR) / 2` fused with DirectRegimeNetV3. It missed the day-8 target of 0.05 and the 0.85 gradient gate. Fold 1 was not trained. Raw JSON: `logs/eval_v3_blend_fold0.json` and `logs/fusion_v3_fit_fold0.json`. The four-checkpoint assembly kept this blend and `serve.py` now serves it.

The saved EMAs are DirectRegimeNetV3 epoch 14 (`weights/direct_v3_fold0.pt`) and IndiaFiLM-UNet-V3 epoch 17 (`weights/ar_v3_fold0.pt`). On the full 719 windows those heads alone score:

| System | ss1 | ss4 | ss8 |
| --- | --- | --- | --- |
| V3 autoregression | 0.1732 | 0.0844 | 0.0053 |
| DirectRegimeNetV3 | 0.1898 | 0.0928 | 0.0172 |
| V1 autoregression | 0.1814 | 0.0781 | 0.0056 |
| V3-AR fused with Direct-V3 | 0.1732 | 0.0923 | 0.0177 |
| (V1-AR + V3-AR) / 2 fused with Direct-V3 | **0.1898** | **0.1035** | **0.0295** |
| Served V1 + DirectRegimeNet | 0.1814 | 0.0985 | 0.0303 |

The blend is the higher of the two V3 fusions. Its per-channel skill:

| Channel | ss1 | ss4 | ss8 |
| --- | --- | --- | --- |
| t2m | 0.0943 | 0.1251 | 0.0413 |
| tp | 0.2679 | 0.0462 | 0.0126 |
| u10 | 0.1513 | 0.1100 | 0.0332 |
| v10 | 0.1935 | 0.0870 | 0.0157 |
| msl | 0.2051 | 0.1131 | 0.0439 |
| tcwv | 0.2265 | 0.1396 | 0.0303 |
| Mean | **0.1898** | **0.1035** | **0.0295** |

Day-1 and day-4 means are above the served fusion. Day-8 is 0.0008 below it. Temperature at day 8 rises from 0.0288 to 0.0413. Precipitation at day 8 falls from 0.0199 to 0.0126.

| Regime | n | ss1 | ss4 | ss8 |
| --- | --- | --- | --- | --- |
| Monsoon onset | 40 | 0.1539 | 0.1235 | 0.0239 |
| Heavy rain | 40 | 0.2249 | 0.0616 | 0.0121 |
| Heatwave | 40 | 0.1720 | 0.0970 | 0.0135 |
| Cyclone | 35 | 0.2229 | 0.0699 | 0.0062 |
| Winter disturbance | 35 | 0.1903 | 0.0864 | 0.0554 |
| Mean of the five regimes | | **0.1928** | **0.0877** | **0.0222** |

The served regime means were 0.1818 / 0.0851 / 0.0285. Cyclone day-8 skill falls from 0.0228 to 0.0062. Winter day-8 rises from 0.0501 to 0.0554.

| Lead | csi10 model / persistence / climate | csi25 model / persistence / climate |
| --- | --- | --- |
| 1 | 0.5258 / 0.4294 / 0.1681 | 0.3615 / 0.2601 / 0.0006 |
| 4 | 0.3593 / 0.2178 / 0.1684 | 0.1557 / 0.0591 / 0.0006 |
| 8 | 0.3186 / 0.2034 / 0.1684 | 0.0607 / 0.0622 / 0.0006 |

Day-8 CSI at 25 mm is unchanged at 0.0607 and still under persistence. Day-8 CSI at 10 mm falls from 0.3240 to 0.3186.

Gradient ratio at days 1, 4, 8, and 10 is **0.892 / 0.806 / 0.795 / 0.788**. Standard-deviation ratio is **0.960 / 0.925 / 0.920 / 0.913**. Day 1 clears 0.85. Days 4, 8, and 10 do not. The fit kept rain and both winds on the autoregressive field wherever that field itself was already under 0.85, so the fusion caps could not manufacture the missing sharpness. Per-channel gradient ratio at day 8 is t2m 0.962, tp 0.686, u10 0.716, v10 0.690, msl 0.884, tcwv 0.829.

Official shock score is **15.0 / 15**. Null `max_abs_diff` is **0.0**. Every official check on the eight monsoon dates passed (nonzero, localized, propagates, stable). That is above the served score of 14.5312 / 15.

An earlier in-process timing of this same blend, before the server swap, was mean 611 ms, median 569 ms, p95 797 ms, max 836 ms, working set 244 MB. The live `/simulate` timing after the swap is in the next section.

Day-8 skill of 0.0295 does not reach 0.05. The gradient gate fails on days 4, 8, and 10.

## Four-checkpoint assembly — now served

No further training. The search used the 719 cached windows. Autoregression is `0.5 * V1-AR + 0.5 * V3-AR`. The direct field is `w * V1-Direct + (1 - w) * V3-Direct`, with beta and alpha held at `weights/fusion_v3_fold0.json`. Gamma multiplies the autoregressive fine residual of `tp`, `u10`, and `v10` from day 4 and is capped at 1.12. Raw JSON: `logs/quad_ship_gate.json`. Table: `weights/fusion_quad_blend.json`.

`w` is the V1-Direct weight. Gamma is 1 in this grid. ss4 + ss8 is highest at `w = 0`.

| w | ss1 | ss4 | ss8 | grad day 4 / 8 / 10 |
| --- | --- | --- | --- | --- |
| 0.0 | 0.1898 | 0.1035 | 0.0295 | 0.806 / 0.795 / 0.788 |
| 0.2 | 0.1898 | 0.1033 | 0.0295 | 0.805 / 0.794 / 0.788 |
| 0.4 | 0.1898 | 0.1029 | 0.0293 | 0.805 / 0.794 / 0.787 |
| 0.5 | 0.1898 | 0.1026 | 0.0290 | 0.805 / 0.794 / 0.787 |
| 0.6 | 0.1898 | 0.1022 | 0.0287 | 0.805 / 0.794 / 0.787 |
| 0.7 | 0.1898 | 0.1018 | 0.0283 | 0.805 / 0.794 / 0.787 |
| 0.8 | 0.1898 | 0.1013 | 0.0279 | 0.805 / 0.794 / 0.787 |
| 1.0 | 0.1898 | 0.1001 | 0.0267 | 0.805 / 0.794 / 0.788 |

At full precision, `w = 0.2` moves ss8 from 0.029496 to 0.029535 and ss4 from 0.103491 to 0.103324. The sum still peaks at `w = 0`. The 0.6 / 0.4 mix scores ss4 0.1022 and ss8 0.0287. Cyclone day-8 skill is 0.0062 at `w = 0` and 0.0085 at `w = 0.6`, against 0.0228 for the previous V1 fusion. Mixing in V1-Direct does not recover that cyclone skill. The served weight is 0, so the V1-Direct forward is skipped. The checkpoint stays loaded.

Gamma at `w = 0`, on `tp`, `u10`, and `v10` from day 4:

| gamma | ss4 | ss8 | grad day 4 / 8 / 10 |
| --- | --- | --- | --- |
| 1.00 | 0.1035 | 0.0295 | 0.806 / 0.795 / 0.788 |
| 1.04 | 0.1030 | 0.0290 | 0.814 / 0.802 / 0.796 |
| 1.08 | 0.1024 | 0.0285 | 0.822 / 0.810 / 0.803 |
| 1.12 | 0.1017 | 0.0279 | 0.830 / 0.818 / 0.811 |

Gamma 1.12 does not clear 0.85. Every value above 1.0 cuts ss4 and ss8. The same pattern holds at `w = 0.6`, where gamma 1.12 reaches 0.830 / 0.818 / 0.811 with ss4 0.1005 and ss8 0.0272. Served gamma is 1.

`serve.py` imports `inference.quad_blend`. `/health` reports `V1+V3 QuadBlend`. The live rollout on eight monsoon dates scored **15.0 / 15**. Null `max_abs_diff` is **0.0** both in that rollout and on `/simulate` (`None` versus an all-zero perturbation). A live field matches the cached fusion to a maximum absolute gap of 0.047, on pressure, with a mean absolute gap near 0.001.

On the running server, 4 CPU threads, 20 warmed 10-step `/simulate` calls: `inference_ms` mean **568.9 ms**, median **560.6 ms**, max **685.6 ms**. The process working set was **267 MB**. One call immediately after the schema validator measured 936 ms while that process was still finishing the validator responses. The warmed sample above stays under 900 ms.

`python -m monsoon_r1.schema_validator http://localhost:8000` returned health OK and OK on all six `/simulate` cases (JSON lists and base64, each with no perturbation, warm ocean, and zeros). Result: all checks passed.

Day-8 skill of 0.0295 does not reach 0.05. Days 4, 8, and 10 stay under a mean gradient ratio of 0.85. Day-8 per-channel gradient ratio is t2m 0.962, tp 0.686, u10 0.716, v10 0.690, msl 0.884, tcwv 0.829.
