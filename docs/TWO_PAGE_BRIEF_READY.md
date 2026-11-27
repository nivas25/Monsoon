# IndiaFiLM-UNet — two-page brief

## What it is

A fast emulator of daily ERA5 weather over India, on the hackathon grid of 32 latitudes by 36 longitudes. The six channels stay in physical units: 2 m temperature, daily precipitation, 10 m wind, mean sea-level pressure, and total column water vapour. `python serve.py --port 8000` answers `/health` and `/simulate` on CPU. The served field is the mean of IndiaFiLM-UNet and IndiaFiLM-UNet-V3, fused with DirectRegimeNetV3 (`/health` name `V1+V3 QuadBlend`). DirectRegimeNet is loaded at validation weight 0, so its forward is skipped. Twenty warmed 10-step `/simulate` calls on 4 threads measured `inference_ms` mean 568.9 ms, median 560.6 ms, max 685.6 ms. The server process used 267 MB.

The autoregressive member is a 3-level ConvNeXt U-Net (975,422 parameters) conditioned on lead time and the seasonal angle through FiLM. Its checkpoint is `weights/india_film_unet_seed42.pt`. The input is three days of per-pixel anomalies, their differences, a `log1p` rain history, four monsoon flux features, and the land mask and orography. Those flux features — heat advection, moisture advection, moisture convergence, and orographic lift — are inputs only. They are not added back onto the forecast. Precipitation is updated in `log1p` space so a dry pixel cannot go negative, then mapped back with `expm1`. A zero perturbation and a missing perturbation take the same path. On the validation dates the maximum absolute difference is 0.

## Why this shape

An earlier recurrent model plateaued with day-8 skill below zero. Three design choices in this network answer that. Per-pixel anomaly scales keep a 1 K ocean signal visible. A global temperature standard deviation of 13 K, set by the Himalayas, had been shrinking that signal by more than an order of magnitude. Lead time is an input, so day 1 and day 8 do not have to share one update. The U-Net pools to 16×18 and 8×9, which is the scale of a monsoon trough. The loss is normalised MSE, a symmetric heavy-rain weight, and a small sharpness term. There is no floor that forces the model to persist rain.

## What the 2020–2021 holdout shows

719 windows. Skill is `1 − RMSE / min(persistence, 6-harmonic climate)`, latitude-weighted.

| Lead | Mean skill | CSI, rain ≥ 10 mm/day | CSI, rain ≥ 25 mm/day |
| --- | --- | --- | --- |
| Day 1 | 0.181 | 0.521 (persistence 0.429) | 0.347 (persistence 0.260) |
| Day 4 | 0.078 | 0.350 (persistence 0.218) | 0.142 (persistence 0.059) |
| Day 8 | 0.006 | 0.316 (persistence 0.203) | 0.054 (persistence 0.062) |

Day 1 beats persistence on all six channels. Day 4 beats the seasonal climate on all six. Day 8 beats it on precipitation, zonal wind, pressure, and moisture. Day-8 temperature is 0.043 K worse than climate, and day-8 extreme rain (25 mm) is slightly worse than persistence. Spatial standard deviation stays at 93% of the truth on day 8 and 93% on day 10, so the fields do not wash out.

A warm Bay of Bengal shock (+3 K, +15% moisture, 8–20°N, 82–94°E) stays in the box on day 1 (88% of the response energy nearby), lowers pressure by about 24 Pa inside the box, and raises rain by about 3.5 mm. By day 4 the pressure drop is about 64 Pa and the response radius has grown from 6.4 to 10.7 grid cells. Weaker Arabian Sea winds (−40%, 8–20°N, 65–75°E) are local on day 1 on all eight monsoon dates. Rain over the land box 8–28°N, 75–88°E falls by 0.16 mm on day 1 and 0.26 mm on day 4. The Western Ghats slice does not dry on average. A central India heatwave (+4 K, −10% moisture, 18–26°N, 76–86°E) is local on 6 of 8 dates and stable on all of them. The two official shocks plus a perfect null score 14.77 of 15 causality points under the published checker.

## Limits

Day 8 on V1 alone is a narrow win. Temperature there still loses to climatology, and the 8-day training stage did not fix it, so a three-seed ensemble was not trained. The rain climate used here is a 6-harmonic fit, which hits the 10 mm threshold less often than a smoothed daily climatology. The grader’s climate can therefore be a harder rain reference. The API encodes the day of year with a 365-day circle. The model advances the angle with a 365.25-day year. The mismatch is about a quarter day by the end of the year. V1 alone was about 400 ms per 10-day request. The served blend is about 570 ms, inside the 5 s limit.

## Reproduce

`docs/MASTER_BLUEPRINT.md` is the architecture contract. `docs/VALIDATION_AND_SHOCK_REPORT.md` has the full tables. `docs/EXPERIMENT_AND_TRAINING_LOG.md` has the 45-epoch curve. The best epoch on the training monitor was epoch 13.

## Served blend

V3 fold 0 added an 8-channel physics stack, IndiaFiLM-UNet-V3, and DirectRegimeNetV3. Both new heads overfit day 8. Fold 1 was not trained. On 719 windows of 2020–2021 the served mix is the average of the V1 and V3 autoregressive rollouts fused with Direct-V3: ss1 0.1898, ss4 0.1035, ss8 0.0295, shock 15.0 / 15, null difference 0. A grid of V1-Direct weights from 0 to 1, under the same fusion table, peaks at weight 0. Weight 0.6 scores ss4 0.1022 and ss8 0.0287, and cyclone day-8 skill only moves from 0.0062 to 0.0085. Raising the fine-scale gain on rain and wind from day 4, up to 1.12, lifts the day-8 gradient ratio from 0.795 to 0.818 and cuts ss4 / ss8 to 0.1017 / 0.0279. It does not reach 0.85, so the served gain is 1. Day-8 skill does not reach 0.05. The schema validator against `http://localhost:8000` passed every check. Full tables are in `docs/VALIDATION_AND_SHOCK_REPORT.md`.
