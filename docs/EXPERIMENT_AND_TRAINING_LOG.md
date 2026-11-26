# Experiment and training log

Chronological. The MonsoonFlux-GRU sections below are history. The production model is IndiaFiLM-UNet. Do not resume the GRU app.

## IndiaFiLM-UNet pivot (2026-11-26)

Retired MonsoonFlux-GRU after the 52-epoch plateau at score 0.0767 (`ss1=0.094`, `ss4=0.061`, `ss8=-0.010`). Causes and the replacement are in `docs/MASTER_BLUEPRINT.md`. Deleted `model/monsoon_gru.py`, `model/physics_flux.py`, `training/shocks.py`, `training/unit_tests.py`, and the local smoke file `weights/monsoon_flux_gru_best.pt`.

Volume `monsoon-film-unet-vol` holds `data/india_climate_train.nc` and `data/stats.json`. Mounted at `/vol` during training.

### Gate 1 — CPU unit tests

Command: `python tests/test_film_unet.py` with `PYTHONPATH` set to the repo. Result: `latency_ms 254.0 params 975422` then `unit tests passed`.

| Test | Result |
| --- | --- |
| Shapes | Rollouts for 10 and 14 steps are `[1, steps, 6, 32, 36]`, finite, `tp >= 0`, `t2m` in `[233.15, 333.15]`, `tcwv >= 0.15`. |
| Extreme inputs | A NaN cell plus out-of-range wind, pressure, rain, and moisture stays finite and inside the hard bounds. |
| Null shock | `max abs(rollout(None) - rollout(zeros)) == 0.0` on a 10-step run. |
| Gradients | Head and both gamma tensors receive a gradient on the first backward. After one SGD step, 20+ FiLM / U-Net tensors receive a finite nonzero gradient. The constant climate in this test keeps the physical clamps off. |
| Parameters | 975,422 (gate 0.9M–1.5M). |
| Latency | 254 ms mean of 5 warmed 10-step rollouts, 4 threads. Sandbox limit is 5000 ms. The 80 ms aspiration is not met on this 4-core CPU; the specified 10-block U-Net is unchanged. A clean process measures about 250–280 ms. |

One real CPU training step (`smoke_one_batch`) on 2005–2019 anchors: loss 0.2557, finite prediction, `tp_min = 0`, head gradient 52.8.

The first detached seed-42 attempt (`ap-XjDfTL0t83IABtqRzbdjL8`) loaded the volume (`train_t0 5466`, `val_t0 719`, mean per-pixel `t2m` anomaly std `2.196 K`) and then crashed on batch 64: `lat_norm` and `lon_norm` stayed at batch 1 inside `torch.cat`. Unit tests and the smoke step both used batch 1, so they missed it. Both grids are now expanded to the batch. A batch-4 rollout passes. That app exited on the traceback (three attempts). It is not a checkpoint.

### Seed 42, relaunch `ap-KKL6mhLVTbeNMXGd7NAOQ7`

Stage 1 (4-day rollout) through epoch 10. Validation is 256 windows. Scores below are against the better of persistence and the 6-harmonic climate. The retired GRU's best monitor score was 0.0767 (`ss1 0.094`, `ss4 0.061`, `ss8 -0.010`).

| Epoch | Loss | ss1 | ss4 | ss8 | csi10 d1/d4/d8 | grad d1/d4/d8 | score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.828 | 0.084 | 0.016 | -0.015 | 0.481 / 0.332 / 0.316 | 0.92 / 0.81 / 0.78 | 0.059 |
| 2 | 1.664 | 0.099 | 0.041 | 0.001 | 0.491 / 0.340 / 0.308 | 0.90 / 0.79 / 0.76 | 0.079 |
| 4 | 1.558 | 0.127 | 0.052 | -0.003 | 0.504 / 0.349 / 0.317 | 0.90 / 0.79 / 0.78 | 0.095 |
| 7 | 1.441 | 0.145 | 0.072 | 0.007 | 0.516 / 0.359 / 0.316 | 0.89 / 0.81 / 0.79 | 0.114 |
| 9 | 1.352 | 0.160 | 0.075 | 0.011 | 0.516 / 0.355 / 0.317 | 0.89 / 0.81 / 0.79 | 0.120 |
| 10 | 1.301 | 0.170 | 0.080 | -0.000 | 0.522 / 0.355 / 0.305 | 0.89 / 0.79 / 0.78 | 0.121 |

Day-1 and day-4 skill are ahead of the GRU checkpoint. Day-8 skill is still about zero. Stage 1 does not backpropagate leads 5–8, so that is expected until epoch 16. Gradient ratios near 0.8 mean the fields are not collapsing to a flat average. Seeds 102 and 202 stay parked until stage 2 holds `ss8` clearly above zero for two epochs in a row.

Epoch 15 closed stage 1 at loss 1.040, `ss1 0.183`, `ss4 0.081`, `ss8 0.003`, `csi10 0.525/0.350/0.302`, score 0.126. Stage 2 (8-day loss) started at epoch 16. The loss jumped to 1.326 because the average now includes days 5–8, then fell every epoch to 0.759 at epoch 45. `ss1` settled at 0.187 and `ss4` at 0.076. `ss8` stayed negative, ending at −0.031. CSI at 10 mm/day ended at 0.523 / 0.339 / 0.288. Gradient ratios stayed near 0.89 / 0.83 / 0.83.

### Gate 2 — seed 42 finished

App `ap-KKL6mhLVTbeNMXGd7NAOQ7` completed 45 epochs, exit 0. Best composite on the 256-window monitor is **0.1278 at epoch 13** (`ss1 0.182`, `ss4 0.078`, `ss8 0.006`, `csi10 0.526/0.354/0.314`). Epoch 45 score was 0.112. Downloaded `weights/india_film_unet_seed42.pt` (4.4 MB) from `/vol/checkpoints/best_seed42.pt`. The file contains the state dict and the climatology buffers. A 10-step CPU rollout from it is finite. The per-epoch curve is `logs/metrics_seed42.jsonl`.

Seeds 102 and 202 were not launched. The rule was two stage-2 epochs in a row with day-8 skill clearly above zero. Day-8 skill was negative for the whole 8-day stage. Full 2020–2021 numbers are in the validation report, not in this 256-window monitor.

### Gate 3 — full validation

`python -m training.evaluate` on all 719 windows, epoch-13 weights: `ss1 0.181`, `ss4 0.078`, `ss8 0.006`, score 0.128, null `max_abs_diff 0.0`. Detail is in `docs/VALIDATION_AND_SHOCK_REPORT.md`.

## V2 Phase 0 and Phase 1 start

V1 per-channel audit is the table at the top of `docs/VALIDATION_AND_SHOCK_REPORT.md`. Day-8 temperature skill is −0.024 and day-8 25 mm CSI is 0.054 against persistence 0.062. Shock score stays 14.77 / 15 with a bitwise null. V1 weights were not overwritten.

DirectRegimeNet unit test: 1,159,612 parameters, 10-step and 14-step shapes, null difference 0, attention receives a gradient after the zero head moves. Training is fold 0, 45 epochs, EMA 0.995, checkpoints under `/vol/v2/direct/`.

App `ap-ATJhUDrmyGgracdt83lA6C` (`india-direct-regime`) finished 45 epochs. The first launch `ap-ZkqGuBvEckMdxzRB47OYAa` died on a lead-weight broadcast in the rain term and was not reused. Loss fell from 2.355 at epoch 1 to 1.039 at epoch 45, while the 256-window score peaked at epoch 15 (0.1082, `ss1 0.104`, `ss4 0.087`, `ss8 0.022`) and then declined. Epoch 45 on that monitor was `ss1 0.106`, `ss4 0.070`, `ss8 −0.010`, score 0.085. The saved EMA is epoch 15. Remote `best_fold0.pt` matches `weights/direct_regime_fold0.pt` (score 0.108161). The metrics file is `logs/metrics_direct_fold0.jsonl`.

### Gate 1 — V1 autoregression plus the epoch-15 direct head

Full 719-window fusion, coarse mix only. Day-1 beta is 0. Fine alpha on rain and wind at days 6–10 lowered the day-8 gradient ratio to 0.795, under 0.85, so it was discarded. `weights/fusion_beta_fold0.json` stores the coarse weights.

| System | ss1 | ss4 | ss8 | csi10 d1/d4/d8 | csi25 d1/d4/d8 | score |
| --- | --- | --- | --- | --- | --- | --- |
| V1 AR | 0.181 | 0.078 | 0.006 | 0.521 / 0.350 / 0.316 | 0.347 / 0.142 / 0.054 | 0.128 |
| Direct alone | 0.102 | 0.088 | 0.021 | 0.512 / 0.350 / 0.315 | 0.348 / 0.145 / 0.089 | 0.108 |
| V1 + Direct coarse | 0.181 | 0.098 | 0.030 | 0.521 / 0.357 / 0.324 | 0.347 / 0.145 / 0.061 | 0.144 |

Day-8 per-channel skill moved from V1 `−0.024, 0.002, 0.023, −0.001, 0.021, 0.013` to `0.029, 0.020, 0.036, 0.021, 0.037, 0.039` (t2m, tp, u10, v10, msl, tcwv). Gradient ratio days 1–10: 0.895, 0.835, 0.815, 0.809, 0.804, 0.802, 0.800, 0.798, 0.793, 0.790. Standard-deviation ratio days 1, 4, 8, 10: 0.958, 0.920, 0.916, 0.907.

Shock score on eight monsoon dates times the two official shocks is **14.53 / 15**. Null `max_abs_diff` is 0. The misses are outward propagation on warm-Bay year-day 186 (the same miss as V1) and Arabian-wind year-day 203. Gate 1 passes: ss4 and ss8 are above 0.078 and 0.006, CSI is at least as high as V1, sharpness stays near 0.8, shock is above 14.3, null is 0.

Phase 2 app `ap-gKS7XUDhAesZfGLdwXhDkm` finished 50 epochs. The 256-window score peaked at epoch 17 (0.1348, `ss1 0.193`, `ss4 0.086`, `ss8 0.007`) and the saved EMA is that epoch. Epoch 50 was `ss1 0.200`, `ss4 0.081`, `ss8 −0.032`, score 0.117. `weights/india_film_unet_v2_fold0.pt` is the epoch-17 EMA. Metrics are in `logs/metrics_ar_v2_fold0.jsonl`.

### Gate 2 — AR-V2 alone and AR-V2 plus Direct

Full 719-window refit of beta. V1 weights were not used as the autoregressive input. Phase 1 (V1 + Direct) is the bar.

| System | ss1 | ss4 | ss8 | csi10 d1/d4/d8 | csi25 d1/d4/d8 | shock | null |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AR-V2 alone | 0.192 | 0.089 | 0.006 | 0.527 / 0.351 / 0.314 | 0.369 / 0.158 / 0.075 |  |  |
| AR-V2 + Direct | 0.192 | 0.101 | 0.027 | 0.527 / 0.355 / 0.320 | 0.369 / 0.154 / 0.079 | 14.77 | 0 |
| V1 + Direct | 0.181 | 0.098 | 0.030 | 0.521 / 0.357 / 0.324 | 0.347 / 0.145 / 0.061 | 14.53 | 0 |

AR-V2 + Direct wins day-1 skill, day-4 skill, 25 mm CSI, and the shock score (back to 14.77). It loses day-8 skill (0.027 versus 0.030) and 10 mm CSI at days 4 and 8. The rule for that split is to keep the V1 autoregressive backbone. `weights/india_film_unet_v2_fold0.pt` stays on disk and is not the served backbone. Gradient ratio for the V2 fusion on days 1–10 is 0.897 down to 0.786.

Phase 3 trains folds 1 and 2 of V1 and of DirectRegimeNet only, each with its own climate fit, under `/vol/v2/folds/`. Fold 0 files are not overwritten.

### Gate 4 — server

`python -m monsoon_r1.schema_validator http://127.0.0.1:8000` printed `RESULT: all checks passed`. Six cases (JSON lists and base64; no shock, warm ocean, zeros), each about 0.40 s. Twenty HTTP 10-step calls: mean 397.9 ms, p50 394.2, p95 418.5, max 441.4. In-process mean 258.2 ms. Server working set 244 MB, committed 363 MB. The server was stopped after the check.

Temperature clamp uses `nextafter(233.15, +inf)` because `float32(233.15)` is 233.1499939 and the grader's float64 check rejects it.

## V3 fold 0 (2026-11-27)

App `ap-GcnUP0AOAAY1J12OSWUZUN` (`india-film-unet-v3`) on volume `monsoon-film-unet-vol`, path `/vol/v3/`. GPU list `H100, A100-80GB, A100-40GB, L40S, A10G`. One writer at a time. Commit after every epoch. The first launch (`ap-R2QM7D0rZmebGjnIqFkJtP`) died before epoch 1: the north-India mask was shape `(32,)` and could not broadcast onto the land mask. The vectorized mask is `(32, 1)` against `(32, 36)`. The relaunch is the run below.

Train 2005–2019 (5,466 days), val 2020–2021 (719 legal windows). Climate and `anom_std` are fit on the training years only. Extreme-regime sample weight 1.7 covers 1,874 of 5,466 days (fraction 0.343). The training monitor scores 256 windows. Saved `state_dict` is the EMA (decay 0.995) with the best mean of ss1, ss4, and ss8.

DirectRegimeNetV3, 1,092,404 parameters, 50 epochs, batch 64, AdamW `1e-3 → 1e-5`, weight decay `2e-4`, clip 1.0. `weights/direct_v3_fold0.pt` is epoch 14 (score 0.1394, ss1 0.190, ss4 0.091, ss8 0.022). Day-8 skill on that monitor peaked at epoch 6 (0.030) and was −0.006 at epoch 50. A local load of this file is finite and a zero perturbation matches a missing perturbation (`max abs diff 0`).

IndiaFiLM-UNet-V3, 1,327,368 parameters, 55 epochs. Stage 1 is epochs 1–15, 4-day rollout, AdamW `1e-3 → 4e-4`, clip 1.0. Stage 2 is epochs 16–55, 8-day rollout, AdamW `2.5e-4 → 1e-5`, clip 0.5. EMA is not reset between stages. `weights/ar_v3_fold0.pt` is epoch 17 (score 0.1261, ss1 0.172, ss4 0.083, ss8 0.008). That is one epoch into the 8-day stage. Day-8 skill then fell every epoch and was −0.027 at epoch 55. Train loss was still falling (2.25 → 1.14), so the extra epochs fit the weighted training sample and did not generalize to day 8.

Neither saved EMA reaches the day-8 target of 0.05. Fold 1 is not launched off this result. At the end of this training run, `serve.py` still served V1 + DirectRegimeNet. The quad blend replaced that server afterward.

The 719-window rollouts used for the fit were a local cache and are not part of the submission. Scale-separated fusion (`training/fit_fusion_v3.py`) keeps a channel on the autoregressive field when no mix holds that channel's gradient ratio at 0.85. Rain and both winds are already under 0.85 in the autoregressive fields from day 2 onward, so those channels stay autoregressive. Tables: `weights/fusion_v3_fold0_arv3.json`, `weights/fusion_v3_fold0_blend.json`, and `weights/fusion_v3_fold0.json` (the blend, which won the composite score 0.1488 against 0.1336).

| System | ss1 | ss4 | ss8 | csi10 d1/d4/d8 | csi25 d1/d4/d8 |
| --- | --- | --- | --- | --- | --- |
| V3 AR, epoch 17 | 0.173 | 0.084 | 0.005 | 0.522 / 0.356 / 0.309 | 0.361 / 0.158 / 0.074 |
| Direct-V3, epoch 14 | 0.190 | 0.093 | 0.017 | 0.516 / 0.352 / 0.315 | 0.363 / 0.140 / 0.092 |
| V3-AR + Direct-V3 | 0.173 | 0.092 | 0.018 | 0.522 / 0.356 / 0.309 | 0.361 / 0.158 / 0.074 |
| (V1-AR + V3-AR) / 2 + Direct-V3 | 0.190 | 0.103 | 0.030 | 0.526 / 0.359 / 0.319 | 0.362 / 0.156 / 0.061 |
| Served V1 + Direct | 0.181 | 0.098 | 0.030 | 0.521 / 0.357 / 0.324 | 0.347 / 0.145 / 0.061 |

The blend's official shock score is 15.0 / 15 with null difference 0. Gradient ratio at days 1, 4, 8, 10 is 0.892 / 0.806 / 0.795 / 0.788. In-process 10-step latency on 4 threads: mean 611 ms, p95 797 ms, max 836 ms, working set 244 MB. Day-8 skill and the 0.85 gradient gate both miss. The later four-checkpoint assembly kept this blend, wired it into `serve.py`, and re-ran the schema validator. See `docs/VALIDATION_AND_SHOCK_REPORT.md`.

## Historical MonsoonFlux-GRU log

The notes under this heading describe the retired model. `weights/monsoon_flux_gru_best.pt` was the CPU smoke checkpoint and has been deleted. The epoch-37 GRU weights, if still needed, are only on the old volume `monsoon-flux-ckpt`.

## Environment

- Local: Windows, Python 3.11.8, torch 2.9.0+cpu, numpy 1.26.4, netCDF4 1.7.5. No NVIDIA GPU. Numpy must stay on 1.26.4 (a later 2.x install breaks the local pyarrow stack). Training code reads the NetCDF with netCDF4, not xarray.
- Modal: CLI via `python -m modal` (the `modal` executable is not on PATH). Workspace `nivas3347r`. Image: Debian slim Python 3.11, `numpy==1.26.4`, `netCDF4==1.7.2`, `torch==2.4.1+cu124`. GPU `A10G`, timeout 4 h, one retry. App `monsoon-flux-gru`.
- Seeds: `random`, NumPy, and `torch` all set to 42. CUDA seed set when a GPU is present.

## Fixes applied before the first real run

These are the reasons the code looks the way the blueprint describes.

1. **Residual bin off by one.** Indexing the table with `(yday − 1) % 365` does not match `atan2` recovery of `sin(2π yday/365)`. Fit and eval now both use `round(recovered_doy) mod 365`. Year-day 365 falls in bin 0.
2. **Global-mean moisture flux teleports shocks.** Subtracting the spatial mean of `tcwv · u` paints a local bay anomaly onto every cell. Convergence is computed on the moisture **anomaly** only. Confirmed by the west-edge unit test (below).
3. **Exact-zero residual heads block the backbone.** With `ctx_head`, `loc_head`, and `FullResMultiScaleBlock.out` at exact zero, `dL/d(hidden) = 0` and only the scalar biases (`γ`, `η`, `τ`, gains) trained. Re-init those matrices `Normal(0, 1e-3)`, biases of `κ` and `G` left at the designed values. Gradient test then sees more than 40 parameter tensors.
4. **Rain loss scale.** Physical `tp` L1 is about 8× the normalised Charbonnier because `σ_tp ≈ 7.55`. `L_tp` and `L_peak` are divided by `σ_tp`.
5. **`losses.py` import.** `MonsoonLoss(nn.Module)` raised `NameError` on the first smoke because only `F` was imported. `import torch.nn as nn` added.
6. **Unit-test axis.** The first west-shock assertion sliced latitude and reported an energy fraction of 0.186. Per-channel energy was already 99% in western longitude columns. The test now sums channels first and slices `e[:, :10]` (lon).

## Phase 2 unit tests

Command: `python -m training.unit_tests` from the repo root. Result: `latency_ms 135.5 params 661425` then `unit tests passed`.

| Test | Assertion | Result |
| --- | --- | --- |
| Advection direction | A 2 cell/day eastward wind moves a point mass to larger lon index (`sum` on columns 8:14 > 0.85, columns `< 8` < 0.05, east edge ≈ 0). Zero wind is `torch.equal` to the input. | pass |
| Shapes and null shock | Rollout `[1, 4, 6, 32, 36]`. `perturbation=None` and zeros are `torch.equal` (max abs diff 0). Finite. `tp ≥ 0`, `t2m` inside `[233.15, 333.15]`, `tcwv > 0`. | pass |
| West-edge shock | `+3 K` and `+6 kg/m²` on lon columns 0:6. Day-1 response energy in columns 0:10 is > 0.90 of the total. Columns 24: are < 0.01. Mean `msl` delta inside the box < −10 Pa. | pass |
| Gradients | 2-step unperturbed t2m plus a shocked twin (`+2 K` over central India) on `tp` and `tcwv`. More than 40 parameters receive a finite non-zero gradient. | pass |
| Latency | 5 × 10-step forwards after one warmup, CPU. Mean 135.5 ms. Gate in the test is `< 400 ms`. JSON serialisation of 69,120 floats is extra and is measured in Phase 5. | pass |

## CPU smoke (not the model we ship)

`python -m training.train --smoke`. One epoch, two batches, `K = 2`, four validation windows, shock twin forced on step 0.

```
epoch 01 k=2 lr=1.00e-03 loss=1.2812 ss1=0.058 ss4=-0.075 ss8=-0.081
         csi10=0.368/0.336/0.309 score=-0.0405
```

Finite loss, finite skill, checkpoint written. This only proves the graph runs. The 48-window Modal monitor is the first real signal.

## Phase 3 — Modal A10G curriculum

Launch: `python -m modal run training/modal_train.py`.

Image build (observed):

- `numpy==1.26.4` + `netCDF4==1.7.2` in 11 s.
- `torch==2.4.1+cu124` and the CUDA 12.4 wheels in 61 s. This is the CUDA wheel, not the CPU wheel.
- Mounts created for `data/india_climate_train.nc`, `data/stats.json`, and the `model` and `training` packages. The NetCDF is gitignored; `add_local_file` on the absolute path is what uploaded it.

Remote call: `run_training(..., device="cuda")` with the defaults in `training/train.py`.

| Knob | Value |
| --- | --- |
| Epochs | 70 |
| Samples / epoch | 3200 |
| Batch | 8 |
| Steps / epoch | 400 |
| Val windows | 48, evenly spaced over 2020–2021, rollout of 8 days |
| Selection | `mean SS(1,4,8) + 0.35 · mean CSI skill(1,4,8)` |
| Shock twins | From epoch 5, every 5th step, `K = 3`, two extra forwards |
| Optim | AdamW, wd `1e-4`, clip 1.0, fp32 |
| Stage 1 | Epochs 1–20, `K = 2`, lr `1e-3` |
| Stage 2 | Epochs 21–45, `K = 5`, lr `5e-4` |
| Stage 3 | Epochs 46–70, `K = 10`, cosine lr `5e-4 → 5e-5` |

`ss*` and `csi10` in the log are on the **48-window monitor**, not the 719-window table. They are noisy. The checkpoint keeps the best score.

### Epochs so far (live)

| Epoch | K | lr | Train loss | SS1 | SS4 | SS8 | CSI10 (d1/d4/d8) | Score | Saved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 01 | 2 | 1e-3 | 1.2538 | 0.073 | 0.004 | −0.037 | 0.489 / 0.344 / 0.299 | 0.0367 | yes |
| 02 | 2 | 1e-3 | 1.1825 | 0.074 | −0.021 | −0.080 | 0.491 / 0.346 / 0.292 | 0.0143 | |
| 03 | 2 | 1e-3 | 1.1434 | 0.109 | −0.004 | −0.082 | 0.490 / 0.347 / 0.288 | 0.0304 | |
| 04 | 2 | 1e-3 | 1.1605 | 0.108 | −0.019 | −0.103 | 0.492 / 0.344 / 0.288 | 0.0180 | |
| 05 | 2 | 1e-3 | 1.1434 | 0.112 | −0.015 | −0.089 | 0.494 / 0.341 / 0.288 | 0.0249 | |

Reading at epoch 5, still inside stage 1 (`K = 2`):

- Train loss fell from 1.25 to 1.14 and stayed finite. Shock regularisation turns on at this epoch.
- Day-1 SS is 0.11, close to the 0.12 full-score reference, on a model that has not yet been asked to roll out 4 days during training.
- Day-1 CSI10 is 0.49, which is above the 0.486 full-score line from `docs/DATA_AND_BASELINES.md`. This is the 48-window set. Phase 4 repeats it on all 719 windows.
- Day-4 SS is still about zero and day-8 SS is negative. That is the expected stage-1 shape: the monitor scores an 8-day rollout while the optimiser only unrolls 2 days. Stages 2 and 3 exist to move SS4 and SS8.

The first A10G container was **preempted at epoch 15** (`Container terminated due to preemption`). Modal retried once and started again at epoch 1, because `/tmp` on the dead container held the only checkpoint. That retry was stopped so the job could be relaunched with a durable volume.

Through epoch 15 of that attempt, day-1 CSI10 stayed near 0.50 and SS1 near 0.11. SS4 and SS8 drifted more negative, so the best saved score remained epoch 1 (0.037). That is the stage-1 pattern: the optimiser only unrolls 2 days while the monitor scores 8. Stage 2 (`K = 5`, epoch 21) is what has to pull SS4 back up.

### Relaunch

`training/modal_train.py` now mounts the Modal volume `monsoon-flux-ckpt` at `/checkpoints`, writes `monsoon_flux_gru_latest.pt` (weights + Adam state + epoch) after every epoch, writes the best inference checkpoint beside it, and `commit()`s the volume. `retries=3`. A preemption resumes at `epoch + 1` instead of epoch 1.

Shock probe on the smoke checkpoint (physics prior, almost no learned residual), `logs/eval_shocks.json` plus a seasonal sweep:

| Case | Day-1 near fraction | Propagates | Stable | Teleport | Notes |
| --- | --- | --- | --- | --- | --- |
| Null vs zeros | max abs diff 0 | — | — | — | Bitwise match |
| Warm Bay of Bengal, yday 362 | 1.000 | yes | yes | 0 | Day-1 box: t2m +2.4 K, msl −104 Pa, tp +0.17 mm, tcwv +4.1 |
| Central India custom | 1.000 | yes | yes | 0 | t2m +2.1 K, msl −176 Pa, tp +0.07 |
| Arabian −40% wind, monsoon ydays 160/200/240 | ≈ 1.0 | yes | yes | 0 | Outside-energy fraction grows to 0.11–0.33 by days 4–8. Ghats `tp` falls on 5 of 6 monsoon windows (about −0.07 to −1.3 mm at day 4). |
| Arabian −40% wind, yday 362 (NE monsoon, wind into the west boundary) | 1.0 | no | yes | 0 | Anomaly damps in place. Outside fraction stays under 0.004. |

The winter Arabian miss is a calm offshore flow dying inside the 3-cell halo, not a wrap-around. Monsoon westerlies carry the same shock east. Re-check on the trained weights in Phase 4. If a winter window is graded, the missing quarter is the propagation check only (localised and stable already pass).

### Client DNS drop at epoch 57

Stage 2 lifted the monitor score from 0.037 (epoch 1) to **0.0767 at epoch 37** (SS1 0.094, SS4 0.061, SS8 −0.010, CSI10 0.498/0.370/0.289). Stage 3 (`K = 10`) held SS4 near 0.04 and pulled SS8 from about −0.20 up to about −0.01 to −0.03. The best checkpoint on the volume is still epoch 37.

At epoch 57 the local Modal client lost DNS (`getaddrinfo` failed) and its heartbeat died. Modal then cancelled the remote input because the client had disconnected. The volume commit for epoch 57 is intact. The relaunch uses `modal run --detach`, resumes from `monsoon_flux_gru_latest.pt`, and continues through epoch 100 with the learning rate held at `5e-5` after epoch 70. Day-8 skill is the remaining gap: the monitor is still a few percent worse than climatology there.

### Schema validator and CPU latency (smoke weights)

`python serve.py --port 8000`, then `python -m monsoon_r1.schema_validator http://127.0.0.1:8000`: **all checks passed**. JSON lists and base64, no perturbation, warm ocean, and zeros. Wall clock per call 0.36–0.48 s.

Twenty live `POST /simulate` calls, 4 threads: mean **341 ms**, p50 320 ms, p95 392 ms, max 453 ms. Under the 5 s limit. The 250 ms aspiration is the JSON nested-list cost on top of ~135 ms of compute. Server was stopped after the check. Repeat both once the trained checkpoint replaces the smoke file.
