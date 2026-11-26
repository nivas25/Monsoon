# IndiaFiLM-UNet — Master Blueprint

Track 2, Multiverse of Monsoon. Model name: `IndiaFiLM-UNet`.

This file is the build contract. The public grader in `monsoon_r1` still wins on request shape, units, and the 5-second CPU limit. Where this blueprint and the grader disagree on a number, both behaviors are named below.

## Why MonsoonFlux-GRU was retired

A 52-epoch ConvGRU run reached `score = 0.0767` (`ss1 = 0.094`, `ss4 = 0.061`, `ss8 = -0.010`, frozen `csi10`) and then got worse. Five causes:

1. A forced persistence floor `gamma >= 0.65` on every channel, including daily rain, plus a forced upwind term on `msl` and `tp`, plus a hardcoded `20 * d(t2m)` output term, fought the ERA5 balance.
2. One global standard deviation (`t2m std = 13.46 K`, set by the Himalayas) shrank a real ~1 K ocean anomaly to ~0.07 on the model input.
3. Steps 1, 4, and 8 shared one set of recurrent weights, with no lead-time condition.
4. The flat `32 × 36` ConvGRU never pooled to `16 × 18` or `8 × 9`.
5. Heavy gradient, variance, and asymmetric rain penalties fought RMSE and CSI.

The replacement does not use ConvGRU, `grid_sample`, 2D FFT, or any physics term added onto the state. The four monsoon features are inputs only.

## Grid and wire contract

| Item | Value |
| --- | --- |
| Grid | `32 × 36`, lat `6.5…37.5°N`, lon `65.5…100.5°E`, both ascending |
| Channels | `0 t2m K`, `1 tp mm/day`, `2 u10`, `3 v10`, `4 msl Pa`, `5 tcwv kg/m²` |
| Static | `land_sea_mask`, `orography_m` (stored as `oro_norm = orography_m / 2000`) |
| API | `GET/POST /health`, `POST /simulate` |
| Request | `init_states [3,6,32,36]`, `doy_sincos [2]` of the last input day, `steps`, `perturbation [6,32,36]` or null |
| Response | `{"rollout": [steps,6,32,36], "inference_ms": float}` in physical units |
| Sandbox | 4 CPU cores, 6 GB RAM, no GPU, read-only repo, writes only under `/tmp` |
| Weights | Inside the repo. No NetCDF and no `stats.json` at inference. Buffers live in the `.pt`. |
| Latency | 10 steps strictly under 5.0 s. This machine measures about 200 ms for one model. |
| Bounds | Finite. `tp >= 0`. `233.15 <= t2m <= 333.15`. `tcwv >= 0.15`. Also `tp <= 450`, wind in `[-45, 45]`, `msl` in `[92000, 106000]`, `tcwv <= 120`. |

`float32(233.15)` is `233.1499939`, which the grader rejects (`t2m.min() < 233.15`). The guard clamps temperature with `torch.nextafter(233.15, 333.15)` so the stored value stays at or above the grader's literal.

The API encodes `doy_sincos` with a 365-day year (`monsoon_r1.contract.doy_sincos`). The fit and the one-day advance both use `Δθ = 2π / 365.25`, as specified. The largest calendar mismatch is about a quarter day at the end of the year. Advance uses the angle-addition rotation, not `atan2`.

## Architecture

About 0.98M parameters (`n_parameters()` on the untrained module: 975,422).

### A. Climatology (`model/climatology.py`)

Six harmonics, 13 basis functions `[1, sin θ, cos θ, …, sin 6θ, cos 6θ]`. Higher harmonics use

`sin(kθ) = sin((k-1)θ) cos θ + cos((k-1)θ) sin θ`

`cos(kθ) = cos((k-1)θ) cos θ − sin((k-1)θ) sin θ`

Ridge `1e-3 * I` on the 2005–2019 training days only:

- `clim_weights` `[13, 6, 32, 36]` fit to raw physical data
- `clim_log_tp_weights` `[13, 1, 32, 36]` fit to `log1p(max(tp, 0))`

Per-pixel anomaly std of training residuals, shape `[1, 6, 32, 36]`, floored at `0.15 * stats_std` per channel. `log_tp_anom_std` `[1, 1, 32, 36]` floored at `0.15`.

Buffers in the checkpoint: `stats_mean`, `stats_std`, `anom_std`, `log_tp_anom_std`, `clim_weights`, `clim_log_tp_weights`, `lsm`, `oro_norm`, plus `lat_norm`, `lon_norm`, `dx_m`, `dy_m`.

### B. Input-only monsoon features (`model/physics_features.py`)

From the current state and its anomaly, replicate padding, spherical `cos(lat)`:

1. `adv_t2m = −(u ∂x + v ∂y)` of the t2m anomaly, upwind
2. `adv_tcwv` the same way on the tcwv anomaly
3. `mfc = −∇·(tcwv · wind)` with the full tcwv and a central difference
4. `oro_lift = tcwv * relu(u ∂x oro_norm + v ∂y oro_norm)`

Each feature is multiplied by 86400 and passed through `tanh(feat / scale)` with scales 2, 5, 10, and 8. They are four input channels. They are never added to the state.

### C. U-Net (`model/film_unet.py`)

Condition vector `[B, 5] = [step_norm, sin θ, cos θ, sin 2θ, cos 2θ]` with `step_norm = (min(step, 9) + 1) / 10`. Shared MLP `Linear 5→64 → GELU → Linear 64→64 → GELU`.

`FiLMConvNeXtBlock`: depthwise 5×5 replicate, `GroupNorm(8)`, FiLM `h * (1 + 0.1 γ) + β`, inverted bottleneck `1×1 → GELU → 1×1` with expansion 2, residual `x + LayerScale(0.1) * h`.

Input is 45 channels at `32 × 36`:

- 3 days of anomalies / `anom_std`, clamped to `[-8, 8]` (18)
- 2 anomaly differences / `anom_std`, clamped to `[-8, 8]` (12)
- `log1p(tp)` history / 3.5 (3)
- 4 flux features
- `lsm`, `oro_norm`, `lat_norm`, `lon_norm` (4)
- broadcast `sin θ, cos θ, sin 2θ, cos 2θ` (4)

Encoder: stem `45→64`, two FiLM blocks (`h1`), stride-2 `64→96` to `16×18`, two FiLM (`h2`), stride-2 `96→128` to `8×9`, two FiLM bottleneck. Decoder upsamples with bilinear `align_corners=False` (no transposed conv), concatenates the skip, and runs two FiLM blocks per level. Head: `GroupNorm → GELU → Conv 64→6` initialized at zero.

Lead index `k = min(step, 9)`. Anomalies split by a 4×4 average pool upsampled back to `32×36`.

`γ = sigmoid(raw_γ)`, unconstrained, shape `[10, 6, 1, 1]`. Initial raw values, linear in lead:

- coarse continuous channels: `+1.4` at day 1 to `0` at day 10
- coarse `tp`: `0` to `−1.5`
- fine, all channels: `+0.8` to `−1.2`

Continuous channels `{t2m, u10, v10, msl, tcwv}`:

`x_next = clim_next + γ_coarse * anom_coarse + γ_fine * anom_fine + delta * anom_std`

Precipitation stays in `log1p` until the end:

`log_next = clim_log_next + γ_coarse * log_coarse + γ_fine * log_fine + delta_tp * log_tp_anom_std`

`tp_next = expm1(clamp(log_next, 0, 5.6))`

There is no 0.65 floor.

Shock: if `perturbation` is not None, add that same tensor to all three lags, then clamp `tp >= 0` and `tcwv >= 0.15` on every path, including the null path. A zero perturbation and `None` therefore take the same floating-point operations. `max_abs_diff == 0` is required.

After each step, channel clamps, then `where(isfinite, x, physical_clim_next)`.

### D. Loss (`model/losses.py`)

Lead weights for days 1…8: `[2.0, 1.0, 1.0, 2.5, 1.0, 1.0, 1.0, 2.5]`, renormalized to sum to 1. A shorter rollout uses the leading entries and renormalizes, so a 4-day stage still weights day 1 and day 4 more than days 2 and 3.

- Continuous channels: lead-weighted MSE of `(pred − target) / stats_std`
- Rain: symmetric weights `1 + 1.2*(tp>=10) + 1.5*(tp>=25)` on `((pred−true)/7.5533)^2`, plus `0.25 * MSE(log1p pred, log1p true)`
- Sharpness: `0.03 * L1` of spatial gradients of the normalized fields, plus `0.015 * |spatial std pred − spatial std target|`

No latitude weights inside the loss. Skill scores use latitude weights, matching the grader.

Checkpoint selection score, logged every epoch:

`score = mean(ss1, ss4, ss8) + 0.25 * mean(CSI skill at days 1, 4, 8)`

`ss = 1 − RMSE / min(RMSE_persistence, RMSE_6harmonic)`. CSI skill is `(csi10 − max(pers, clim)) / (1 − that reference)` with threshold `>= 10 mm/day`. The official grader uses strict `> 10`. Both are reported at the final evaluation.

## Training

Temporal split: train 2005–2019, validation 2020–2021. One shuffled pass over every legal `t0` per epoch. `t0` runs from `split_start+2` through `split_end−9`, so an 8-day monitor and a 10-day final eval are in range.

Modal app `india-film-unet`. Volume `monsoon-film-unet-vol` mounted at `/vol`. Data already at `/vol/data/india_climate_train.nc` and `/vol/data/stats.json`. GPU fallback `H100`, `A100-80GB`, `A100-40GB`, `L40S`, `A10G`. Timeout 7200 s. After every epoch the job commits `checkpoints/latest_seed{seed}.pt`, `checkpoints/best_seed{seed}.pt` when the score improves, and `runs/metrics_seed{seed}.jsonl`.

Launch is detached so a local disconnect does not cancel the run:

`python -m modal run --detach training/modal_train.py --seed 42`

Seeds 102 and 202 start only after seed 42 shows `ss1 > 0`, `ss4 > 0`, and `ss8 > 0`. An average of the three checkpoints is used only if it beats the best single model on validation `ss4`, `ss8`, and `csi10`, and stays under 200 ms.

## Phase checklist

- [x] Phase 0 — GRU sources and the local smoke checkpoint removed. This blueprint rewritten for IndiaFiLM-UNet.
- [x] Phase 1 — modules A–D and CPU unit tests passed (shape, gradients, null shock, bounds, 975,422 parameters, 254 ms on this 4-core CPU).
- [x] Phase 2 — seed 42 finished, 45 epochs. Best is epoch 13, score 0.128. Seeds 102 and 202 were not launched because day-8 skill stayed negative in stage 2.
- [x] Phase 3 — full 2020–2021 validation, rain, sharpness, and four shocks are in `docs/VALIDATION_AND_SHOCK_REPORT.md`.
- [x] Phase 4 — `serve.py` serves epoch 13. HTTP 10-step mean 398 ms, max 441 ms, working set 244 MB. Schema validator passed all six checks. Server stopped.
- [x] Phase 5 — README, handoff, two-page brief, and validation report are updated.

## V2 plan (V1 code and weights stay in place)

V1 day-8 skill is 0.006 because temperature and meridional wind have fallen back to climate, and 25 mm rain has fallen behind persistence. The autoregressive rollout also compounds eight times. V2 adds a direct 10-day head and fuses only its coarse part into the autoregressive forecast.

Do not overwrite `weights/india_film_unet_seed42.pt` or `model/film_unet.py`. New modules are `model/direct_regime_net.py`, `model/fusion.py`, and later `model/film_unet_v2.py`. Checkpoints land in `weights/direct_regime_fold0.pt` and `weights/india_film_unet_v2_fold0.pt`. Modal writes under `/vol/v2/`.

### Phase 1 — DirectRegimeNet, then coarse fusion

One forward pass reads the same 45-channel tensor as V1 and emits ten lead days. The backbone is the 3-level ConvNeXt U-Net (64 / 96 / 128) plus two pre-norm transformer layers on the 72 tokens at 8×9 (`embed 128`, `4 heads`, MLP ratio 2, learnable position table `[1, 72, 128]`). The last convolution maps 64 → 60 channels and starts at zero, so the initial forecast is the 6-harmonic climate.

For lead `k = 1..10`, continuous channels are `clim_k + delta_k * anom_std`. Rain is `expm1` of the log climate plus `delta_tp * log_tp_anom_std`, clamped to `[0, 5.6]` before the exp. Leads past 10 reuse the day-10 anomaly damped by `0.85` per extra day toward that day’s climate. The same three-lag shock add and the same clamps as V1 keep a zero perturbation bitwise-identical to no perturbation.

Loss, all ten leads at once, weights `[1.5, 1.0, 1.0, 2.5, 1.2, 1.2, 1.5, 3.0, 1.5, 1.5]`:

- normalised MSE on the global standard deviation
- symmetric rain weights `1 + 1·(tp≥10) + 1.5·(tp≥25)` and `0.25` log1p MSE
- `0.12` soft-CSI at 10 mm (`temp 2.5`) and `0.12` at 25 mm (`temp 5`)
- `0.02` spatial-gradient L1

Train fold 0 for 45 epochs, batch 64, AdamW cosine `1e-3 → 1e-5`, weight decay `2e-4`, gradient clip 1, EMA decay 0.995. Best EMA is `weights/direct_regime_fold0.pt`.

Fusion keeps every fine-scale residual from the autoregressive rollout:

`x = ar_fine + (1 − β) · ar_coarse + β · direct_coarse`

`β[0, :] = 0`, so day 1 is purely autoregressive. Later days may use at most `[0, 0.25, 0.45, 0.70, 0.80, 0.85, 0.90, 0.92, 0.92, 0.92]`. A fine-scale mix on rain and wind at days 6–10 is allowed only if day-8 gradient ratio stays at least 0.85 and the shock score stays at least 14.3 / 15. Hard clamps run again after the mix.

Gate 1 passed on the 719-window set. Coarse fusion of V1 with the epoch-15 direct EMA scores ss1 0.181, ss4 0.098, ss8 0.030, with CSI at least as high as V1, day-8 gradient ratio 0.798, shock 14.53 / 15, null difference 0. Fine alpha was rejected because the day-8 gradient ratio fell below 0.85. Detail is in `docs/VALIDATION_AND_SHOCK_REPORT.md`.

### Later phases

Phase 2 adds `IndiaFiLMUNetV2` in a new file: attention at 8×9 gated by `min(1, step/3)` so day 1 has no attention, plus a `Z_init` memory of the three input anomalies with a closed day-1 gate. Phase 3 trains folds 1 and 2 only after fold 0 beats V1. The served model changes only after that gate.

## V3 fold 0 (measured 2026-11-27)

New files, V1 weights and `model/fusion.py` left in place: `model/film_unet_v3.py` (IndiaFiLM-UNet-V3, 1,327,368 parameters, 49-channel input, day-1 attention and `Z_init` gates closed), `model/direct_regime_net.py` class `DirectRegimeNetV3` (1,092,404 parameters), `model/fusion_v3.py`, `model/losses.py` class `MetricAlignedV3Loss`. `model/physics_features.py` returns the original 4 channels when `include_v3_features` is false and 8 when it is true. V1 call sites pass false.

Fold 0 trained on Modal app `ap-GcnUP0AOAAY1J12OSWUZUN`. Both runs overfit day 8: the saved direct EMA is epoch 14 (monitor ss8 0.022) and the saved autoregressive EMA is epoch 17 (monitor ss8 0.008). On 719 windows the best fusion is the mean of the V1 and V3 autoregressive fields, then scale-separated fusion with Direct-V3: ss1 0.190, ss4 0.104, ss8 0.0295, shock 15.0 / 15, null difference 0, 4-thread mean latency 611 ms. Day-8 skill is below the served fusion (0.0303) and below the 0.05 target. Gradient ratio at days 4, 8, and 10 stays under 0.85 because rain and wind in the autoregressive fields are already under that line. Fold 1 was not started. The four-checkpoint assembly later pointed `serve.py` at this blend (`inference/quad_blend.py`, validation weight 0 on V1-Direct, sharpness gain 1). Tables are in `docs/VALIDATION_AND_SHOCK_REPORT.md`.

## File map

```
model/grid.py              constants
model/climatology.py       harmonics, anomaly std, physical climate
model/physics_features.py  four input features
model/film_unet.py         IndiaFiLMUNet
model/losses.py            IndiaFiLMLoss
training/dataset.py        NetCDF split and window dataset
training/train.py          45-epoch curriculum
training/metrics.py        lat-weighted ss, CSI, gradient ratio
training/modal_train.py    volume, commit, GPU fallback
tests/test_film_unet.py    CPU gate
serve.py                   wired in phase 4
```

Inference imports only `model`. It does not import `training`, `netCDF4`, or `monsoon_r1`.
