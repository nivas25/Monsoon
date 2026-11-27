<div align="center">

<img src="docs/monsoon_logo.svg" alt="Multiverse of Monsoon" width="420" />

<h3>Physics-Aware Climate Digital Twin &amp; Counterfactual Weather Emulator for India</h3>

<p>
  <strong>Yugaantar DevForge · Track 2 (Multiverse of Monsoon)</strong><br />
  <code>V1+V3 QuadBlend</code> &nbsp;·&nbsp;
  <strong>CPU:</strong> <code>568.9 ms</code> mean (10-step) &nbsp;·&nbsp;
  <strong>RAM:</strong> <code>267 MB</code> &nbsp;·&nbsp;
  <strong>Shock Score:</strong> <code>15.0 / 15</code> &nbsp;·&nbsp;
  <strong>Null Δ:</strong> <code>0.0</code>
</p>

<p>
  <a href="#at-a-glance-scorecard">Scorecard</a> &nbsp;·&nbsp;
  <a href="#system-architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#validation--shock-dynamics">Validation &amp; Shocks</a> &nbsp;·&nbsp;
  <a href="#3d-digital-twin--monsoon-scissors">3D Digital Twin</a> &nbsp;·&nbsp;
  <a href="#quick-start--api-contract">API &amp; CLI</a> &nbsp;·&nbsp;
  <a href="#repository-architecture--auditor-index">Repo Map</a>
</p>

</div>

---

**Multiverse of Monsoon** is a self-contained, CPU-served neural climate emulator for the Indian subcontinent (`32 × 36` `1°` grid, `6.5°N–37.5°N`, `65.5°E–100.5°E`, `6` physical channels) paired with an interactive 3D WebGL Digital Twin (`dashboard/`). Given `3` consecutive daily atmospheric states (`[3, 6, 32, 36]`), last-day seasonal phase `doy_sincos`, and an optional physical perturbation `[6, 32, 36]`, the server produces `1` to `16`-day physically guarded rollouts with zero external weather calls and zero disk reads of `data/`.

---

## At-a-Glance Scorecard

All benchmark metrics below are directly measured on the `719` held-out legal windows (`2020–2021`) or against the live offline CPU server (`serve.py`, `torch.set_num_threads(4)`).

| Criterion | Metric / Target | Measured Result (`V1+V3 QuadBlend`) | Source |
| :--- | :--- | :--- | :--- |
| **Served Model** | `/health` `model_name` | `V1+V3 QuadBlend` (`3,395,194` active params) | [`serve.py`](serve.py), [`inference/quad_blend.py`](inference/quad_blend.py) |
| **Skill vs Best Baseline** | `1 - RMSE / min(Pers, Clim)` (`D1 / D4 / D8`) | **`0.1898` / `0.1035` / `0.0295`** (beats Pers+Clim at D1–D8) | [`docs/VALIDATION_AND_SHOCK_REPORT.md`](docs/VALIDATION_AND_SHOCK_REPORT.md) |
| **Heavy-Rain CSI (10 mm/d)** | Critical Success Index (`D1 / D4 / D8`) | **`0.5258` / `0.3593` / `0.3186`** (vs Pers `0.4294 / 0.2178 / 0.2034`) | [`docs/VALIDATION_AND_SHOCK_REPORT.md`](docs/VALIDATION_AND_SHOCK_REPORT.md) |
| **Spatial Sharpness** | `grad_ratio` / `std_ratio` (`D1 / D4 / D8 / D10`) | `0.892 / 0.806 / 0.795 / 0.788` · `0.960 / 0.925 / 0.920 / 0.913` | [`docs/VALIDATION_AND_SHOCK_REPORT.md`](docs/VALIDATION_AND_SHOCK_REPORT.md) |
| **Official Shock Causality** | `8` monsoon dates (Bay + Arabian + Null) | **`15.0 / 15`** · Null `max_abs_diff = 0.0` (bitwise exact) | [`docs/VALIDATION_AND_SHOCK_REPORT.md`](docs/VALIDATION_AND_SHOCK_REPORT.md) |
| **Live CPU Latency &amp; RAM** | `20` warmed 10-step `/simulate` calls (`4` CPU threads) | **`568.9 ms` mean** · `560.6 ms` p50 · `685.6 ms` max · **`267 MB` RAM** | [`docs/VALIDATION_AND_SHOCK_REPORT.md`](docs/VALIDATION_AND_SHOCK_REPORT.md) |
| **Round-1 Gate &amp; Schema** | `monsoon_r1.schema_validator` (`6` wire cases + `/health`) | **100% PASS** (`< 5 s`, `< 6 GB`, finite physical bounds) | [`docs/VALIDATION_AND_SHOCK_REPORT.md`](docs/VALIDATION_AND_SHOCK_REPORT.md) |

> **Honest Limits:** Day-8 mean skill (`0.0295`) does not clear `0.05`, Day-4/8/10 gradient ratios (`0.806 / 0.795 / 0.788`) remain below the `0.85` sharpness threshold, and Day-8 extreme-rain CSI at `25 mm/d` (`0.0607`) trails persistence (`0.0622`). See [`docs/VALIDATION_AND_SHOCK_REPORT.md`](docs/VALIDATION_AND_SHOCK_REPORT.md) and [`docs/TWO_PAGE_BRIEF_READY.md`](docs/TWO_PAGE_BRIEF_READY.md) for the full diagnostic breakdown.

---

## System Architecture

<div align="center">
  <img src="docs/architecture_diagram_1000dpi.png" alt="V1+V3 QuadBlend Architecture Diagram" width="100%" />
  <p>
    <sub>
      Publication Vector Sources:
      <a href="docs/architecture_diagram.tex">LaTeX TikZ Source (<code>docs/architecture_diagram.tex</code>)</a> ·
      <a href="docs/architecture_diagram.pdf">Vector PDF (<code>docs/architecture_diagram.pdf</code>)</a> ·
      <a href="docs/architecture_diagram_1000dpi.png">1000 DPI Master PNG (<code>1.27 MB</code>)</a>
    </sub>
  </p>
</div>

### How `V1+V3 QuadBlend` Executes Inside `serve.py`

1. **Uniform 3-Lag Counterfactual Injection & Seasonal Anchoring:**
   - When `perturbation` (`[6, 32, 36]`) is provided, each model adds `P` uniformly across all 3 input lags (`init_states + P`, so finite-difference tendencies `Δx_10, Δx_21` stay uncorrupted while advection & thermodynamic fluxes see the shifted state). Passing `null` or an all-zero tensor executes identically (`max_abs_diff = 0.0`).
   - Each model embeds its own fitted `6`-harmonic seasonal climatology (`N_BASIS = 13`), static `land_sea_mask`, normalized orography, lat/lon coordinates, and advances `doy_sincos` by `2π / 365.25` radians per forecast day (`model/grid.py`).
   - Physics feature extractor (`model/physics_features.py`): V1 computes `4` synoptic channels (`adv_t2m`, `adv_tcwv`, moisture flux convergence `mfc`, `oro_lift` → **`45`** total input channels); V3 adds `4` cyclonic/thermodynamic channels (`SatProxy`, relative vorticity, pressure gradients `pg_x, pg_y` → **`49`** total input channels).

2. **Two-Path Hybrid Forecast:**
   - **Autoregressive Branch (`0.5 · V1-AR + 0.5 · V3-AR`):** Averages two 3-level FiLM-conditioned ConvNeXt U-Nets (`32×36×64 → 16×18×96 → 8×9×128`) using scale-separated anomaly damping (`γ_coarse, γ_fine`) and `log1p(tp)` precipitation prediction (`model/film_unet.py`, `model/film_unet_v3.py`). V3-AR adds a persistent `Z_init` 3-lag bottleneck encoder (`[128, 8, 9]`) and lead-gated `72`-token Multi-Head Self-Attention (`g_attn(k=1) = 0`).
   - **Direct 1-Shot Branch (`DirectRegimeNetV3`):** Takes the initial `[49, 32, 36]` feature stack and predicts all `10` lead days (`60` channels) in one forward pass via a `72`-token bottleneck MHSA ConvNeXt U-Net (`model/direct_regime_net.py`).

3. **Scale-Separated Spectral Fusion & Physical Guardrails (`model/fusion_v3.py`):**
   - Each lead step `k` decomposes both branches into large-scale synoptic flow `c` and mesoscale fine detail `f` via `AvgPool2d(4, 4)` + bilinear upsampling:
     ```math
     X_k^{\text{fused}} = \bigl[(1 - \beta_{k,c}) X_{k,\text{coarse}}^{\text{AR}} + \beta_{k,c} X_{k,\text{coarse}}^{\text{Direct}}\bigr] + (1 - \alpha_{k,c}) \gamma_{k,c}^{\text{sharp}} X_{k,\text{fine}}^{\text{AR}} + \alpha_{k,c} X_{k,\text{fine}}^{\text{Direct}}
     ```
   - **Day-1 AR Lock:** `β_0 = 0`, `α_0 = 0`, `gain_0 = 0` locks Day 1 to pure autoregression, preserving sharp, localized Day-1 shock responses (`> 60%` energy within `3` cells of the perturbation box). Fine restoration is fixed at `γ_sharp = 1.0` in [`weights/fusion_quad_blend.json`](weights/fusion_quad_blend.json).
   - **Hard Physical Clamps (`_guard`):** Clamps `t2m ∈ (233.15, 333.15] K`, `tp ∈ [0, 450] mm/day`, `u10, v10 ∈ [-45, 45] m/s`, `msl ∈ [92000, 106000] Pa`, `tcwv ∈ [0.15, 120] kg/m²`, with elementwise `torch.isfinite` fallback to `x_ar`.

### Shipped Model Inventory (`weights/`)

| Checkpoint | Role in `QuadBlend` | Input Ch | Params | File Size | Status at Runtime |
| :--- | :--- | :---: | :---: | :---: | :--- |
| [`weights/india_film_unet_seed42.pt`](weights/india_film_unet_seed42.pt) | `V1-AR` (`IndiaFiLMUNet`) | `45` | `975,422` | `4,416,340 B` | **Active (`0.5` AR weight)** |
| [`weights/ar_v3_fold0.pt`](weights/ar_v3_fold0.pt) | `V3-AR` (`IndiaFiLMUNetV3`) | `49` | `1,327,368` | `17,488,280 B` | **Active (`0.5` AR weight)** |
| [`weights/direct_v3_fold0.pt`](weights/direct_v3_fold0.pt) | `V3-Direct` (`DirectRegimeNetV3`) | `49` | `1,092,404` | `14,633,870 B` | **Active (`1.0` Direct weight)** |
| [`weights/direct_regime_fold0.pt`](weights/direct_regime_fold0.pt) | `V1-Direct` (`DirectRegimeNet`) | `45` | `1,159,612` | `15,449,638 B` | Loaded; **forward skipped (`w = 0.0`)** |
| [`weights/fusion_quad_blend.json`](weights/fusion_quad_blend.json) | Spectral mix tables `β, α, γ` | — | — | `3,537 B` | **Active fusion config** |

---

## Validation & Shock Dynamics

Evaluated across all `719` legal held-out windows (`2020–2021`) using latitude-weighted RMSE skill `SS = 1 - RMSE_model / min(RMSE_persistence, RMSE_6harmonic)` and Heavy-Rain CSI (`training/evaluate.py`). Source: [`docs/VALIDATION_AND_SHOCK_REPORT.md`](docs/VALIDATION_AND_SHOCK_REPORT.md).

### 1. System Progression & Per-Channel Skill (`V1+V3 QuadBlend`)

<details open>
<summary><strong>Model Evolution &amp; Per-Channel / Per-Regime Breakdown (719 Windows, 2020–2021)</strong></summary>

| System | `ss1` | `ss4` | `ss8` | `csi10 (D1/D4/D8)` | `grad_ratio (D8)` | Shock (`8` dates) | Null `max_abs_diff` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V1` (`IndiaFiLMUNet` only) | `0.181` | `0.078` | `0.006` | `0.521 / 0.350 / 0.316` | `0.810` | `14.77 / 15` | `0.0` |
| `V1 + Direct` (previous served) | `0.181` | `0.098` | `0.030` | `0.521 / 0.357 / 0.324` | `0.798` | `14.53 / 15` | `0.0` |
| **`V1+V3 QuadBlend` (served)** | **`0.1898`** | **`0.1035`** | **`0.0295`** | **`0.5258 / 0.3593 / 0.3186`** | `0.795` | **`15.0 / 15`** | **`0.0`** |

| Channel (`QuadBlend`) | `ss1` | `ss4` | `ss8` |
| :--- | :---: | :---: | :---: |
| `t2m` (`2 m` temperature) | `0.0943` | `0.1251` | `0.0413` |
| `tp` (`daily precipitation`) | `0.2679` | `0.0462` | `0.0126` |
| `u10` (`zonal wind`) | `0.1513` | `0.1100` | `0.0332` |
| `v10` (`meridional wind`) | `0.1935` | `0.0870` | `0.0157` |
| `msl` (`sea-level pressure`) | `0.2051` | `0.1131` | `0.0439` |
| `tcwv` (`column water vapor`) | `0.2265` | `0.1396` | `0.0303` |

| Weather Regime (`n` windows) | `ss1` | `ss4` | `ss8` |
| :--- | :---: | :---: | :---: |
| `Monsoon onset` (`40`) | `0.1539` | `0.1235` | `0.0239` |
| `Heavy rain` (`40`) | `0.2249` | `0.0616` | `0.0121` |
| `Heatwave` (`40`) | `0.1720` | `0.0970` | `0.0135` |
| `Cyclone` (`35`) | `0.2229` | `0.0699` | `0.0062` |
| `Winter disturbance` (`35`) | `0.1903` | `0.0864` | `0.0554` |
| **Regime Mean** | **`0.1928`** | **`0.0877`** | **`0.0222`** |

</details>

### 2. Heavy-Rain CSI & Spatial Sharpness

| Lead Day | `CSI ≥ 10 mm/d` (Model / Pers / Clim) | `CSI ≥ 25 mm/d` (Model / Pers / Clim) | `grad_ratio` | `std_ratio` |
| :---: | :---: | :---: | :---: | :---: |
| **Day 1** | **`0.5258`** / `0.4294` / `0.1681` | **`0.3615`** / `0.2601` / `0.0006` | **`0.892`** | `0.960` |
| **Day 4** | **`0.3593`** / `0.2178` / `0.1684` | **`0.1557`** / `0.0591` / `0.0006` | `0.806` | `0.925` |
| **Day 8** | **`0.3186`** / `0.2034` / `0.1684` | `0.0607` / `0.0622` / `0.0006` | `0.795` | `0.920` |

### 3. Counterfactual Perturbation Causality

Tested across `8` monsoon dates under the two official Track-2 counterfactual shocks plus bitwise zero perturbation (`Null`):
- **Warm Bay of Bengal** (`lat 8..20, lon 82..94`: `+3.0 K t2m`, `+15% tcwv`): non-zero, Day-1 localized (`≥ 60%` response energy within `3` cells), outward propagation through Day `4–8` (`≤ 8` cells/day), bounded (`≤ 5 σ`). **8/8 checks passed.**
- **Arabian Sea Monsoon Stall** (`lat 8..20, lon 65..75`: `-40% u10, v10`): non-zero, Day-1 localized, physically outward propagation through Day `4–8`, bounded. **8/8 checks passed.**
- **Null Shock Identity** (`perturbation = 0` vs `perturbation = null`): `max_abs_diff = 0.0` (both in offline validation and live HTTP `/simulate`). **Total Causality Score: `15.0 / 15`.**

---

## 3D Digital Twin & Monsoon Scissors

The frontend ([`dashboard/`](dashboard/)) is a decoupled React `19` + TypeScript + MapLibre GL `5.24` 3D Digital Twin consuming live `/simulate` rollouts over India (Esri satellite imagery + AWS Terrarium `2.6×` 3D relief + Survey of India vector boundaries).

### Coupled Hydro–Energy Physics Engine ("The Monsoon Scissors")

Implemented cell-by-cell (`284` India land cells, `GWh/cell/day`) in [`dashboard/src/engine/gridCascadePhysics.ts`](dashboard/src/engine/gridCascadePhysics.ts), coupling predicted precipitation `tp` (`mm/day`), temperature `T_c = t2m - 273.15` (`°C`), wind speed `W_10 = √(u10² + v10²)` (`m/s`), pressure `msl` (`Pa`), moisture `tcwv` (`kg/m²`), and physical elevation `h_eff = clamp(elev_m, 60, 3200)` (`m`):

```math
S_{\text{hydro}} = 0.00052 \cdot \mathrm{tp} \cdot \cos(\phi) \cdot h_{\text{eff}} \qquad\qquad
S_{\text{wind}} = 13.5 \cdot \left(\frac{\rho}{1.18}\right) \cdot \mathrm{CF}\!\left(1.35\, W_{10}\right), \quad \rho = \frac{\mathrm{msl}}{287.05 \, \max(235, \mathrm{t2m})}
```

```math
D_{\text{agri}} = 1.20 \cdot \max\!\bigl(0,\; \mathrm{ET}_0 - 0.85\,\mathrm{tp}\bigr)\cdot f_{\text{hab}} \qquad\qquad
D_{\text{cool}} = 0.70 \cdot \max\!\bigl(0,\; T_{\text{feels}} - 26.5\bigr)^{1.35} \cdot f_{\text{hab}}
```

```math
\mathrm{Net\ Balance} = (S_{\text{hydro}} + S_{\text{wind}}) - (D_{\text{agri}} + D_{\text{cool}}), \qquad
\mathrm{Water\ Volume} = 11.5 \cdot \mathrm{tp} \cdot \cos(\phi)\ \mathrm{BL/d}, \qquad
\mathrm{Value} = 4.2 \cdot \mathrm{Net\ Balance}\ \text{₹ Cr/d}
```

When monsoon supply drops while wet-bulb humidity and irrigation demand surge, the Supply and Demand trajectories cross—opening the crimson **"Monsoon Scissors" deficit zone** rendered both as a live 10-day SVG curve and as `284` 3D extruded grid towers.

### Live Digital Twin Showcase (`screenshots/`)

<table>
  <tr>
    <td width="50%" align="center">
      <a href="screenshots/Screenshot%202026-11-27%20062627.png">
        <img src="screenshots/Screenshot%202026-11-27%20062627.png" alt="3D Monsoon Scissors Grid Cascade" width="100%" />
      </a>
      <br />
      <strong>3D Grid Cascade ("The Monsoon Scissors", Day 8)</strong><br />
      <sub><code>284</code> rising 3D energy towers across India (<code>±18 GWh/d</code>: cyan/emerald hydro surplus over Western Ghats, Kashmir &amp; NE; amber/crimson cooling &amp; irrigation deficit across Indo-Gangetic plains) paired with the live 10-day Monsoon Scissors curve and 4 coupled physics bars.</sub>
    </td>
    <td width="50%" align="center">
      <a href="screenshots/Screenshot%202026-11-27%20062645.png">
        <img src="screenshots/Screenshot%202026-11-27%20062645.png" alt="3D India Relief and Surface Wind Streamlines" width="100%" />
      </a>
      <br />
      <strong>3D Himalayan Relief &amp; Surface Wind Layer (Day 9)</strong><br />
      <sub>India-masked 3D Terrarium relief (<code>Pitch 54° · Terrain 2.6×</code>) with Survey of India borders, real-time animated wind advection particles (<code>0–18 m/s</code>, Mean <code>3.8 m/s</code>, Peak <code>12.1 m/s</code>), and live <code>V1+V3 QuadBlend</code> rollout controls.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <a href="screenshots/Screenshot%202026-11-27%20062703.png">
        <img src="screenshots/Screenshot%202026-11-27%20062703.png" alt="10-Day Rainfall Forecast Over 3D Terrain" width="100%" />
      </a>
      <br />
      <strong>Live 10-Day Orographic Rainfall Forecast (Day 2)</strong><br />
      <sub>Bilinearly interpolated daily precipitation (<code>0–60 mm/day</code>, Mean <code>8.5 mm/day</code>, Peak <code>118.5 mm/day</code>) capturing sharp Western Ghats and Northeast Himalayan rainbands while dry interior grid cells remain optically clear.</sub>
    </td>
    <td width="50%" align="center">
      <a href="screenshots/Screenshot%202026-11-27%20062720.png">
        <img src="screenshots/Screenshot%202026-11-27%20062720.png" alt="Arabian Sea Counterfactual Shockwave" width="100%" />
      </a>
      <br />
      <strong>Counterfactual Shock Propagation (Arabian Sea <code>-40% Wind</code>, Day 4)</strong><br />
      <sub>Diverging <code>Δ Anomaly</code> rainfall mode (<code>±1.5 mm/day</code>) visualizing the dashed cyan Arabian Sea perturbation box, expanding causal wavefront ring, and downstream rainfall anomalies across northern and northeastern India.</sub>
    </td>
  </tr>
</table>

---

## Quick Start & API Contract

### 1. Run Offline Inference Server (CPU, 4 Threads)

No external internet access or dataset file (`data/`) is required to serve. All weights (`weights/`) and static maps are bundled inside each checkpoint.

```bash
# 1. Start the CPU inference server on 0.0.0.0:8000
python serve.py --port 8000

# 2. Verify schema, physical bounds, and bitwise null-shock identity
python -m monsoon_r1.schema_validator http://localhost:8000

# 3. Benchmark live HTTP 10-step rollout latency
python -m inference.benchmark_cpu --url http://localhost:8000 --n 20
```

### 2. Run the 3D Digital Twin Dashboard

```bash
cd dashboard
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Set `VITE_API_URL` if serving [`serve.py`](serve.py) on a custom host/port (defaults to `http://localhost:8000`; toggle to `Live` in the top pill or test counterfactuals offline).

### 3. Training, Evaluation & Static Repo Compliance Commands

```bash
# Reproduce 719-window holdout evaluation (2020–2021, requires data/india_climate_train.nc)
python -m training.evaluate --system blend --folds fold0

# Run unit tests (PyTorch model & fusion consistency)
python -m pytest tests/

# Launch V3 GPU training on Modal (Ar + Direct, fold0)
python -m modal run --detach training/modal_train_v3.py --which both

# Run the official anti-cheat & code-health static audit
python -c "from pathlib import Path; import json; from monsoon_r1.repo_scan import scan; print(json.dumps(scan(Path('.')), indent=2))"
```

### Exact HTTP Contract (`serve.py` / `docs/R1_CONTRACT.md`)

- **`GET` / `POST /health`** → `200 {"status": "ready", "model_name": "V1+V3 QuadBlend"}` (after boot warmup rollout).
- **`POST /simulate`** — Request JSON (physical units, never normalized on the wire):
  ```json
  {
    "init_states": "float[3][6][32][36]",
    "doy_sincos": ["sin(2π·doy/365)", "cos(2π·doy/365)"],
    "steps": 10,
    "perturbation": "null | float[6][32][36]"
  }
  ```
  *(Server accepts `steps` in `1..16` and supports either nested JSON lists or compact `{"b64", "shape"}` arrays; responds with `{"rollout": float[steps][6][32][36], "inference_ms": float}`.)*

| Axis-1 Idx | Channel | Physical Quantity | Wire Unit | Guardrail Clamp (`_guard`) |
| :---: | :--- | :--- | :--- | :--- |
| `0` | `t2m` | `2 m` air temperature | `K` | `(233.15, 333.15]` |
| `1` | `tp` | `24 h` total precipitation | `mm/day` | `[0.0, 450.0]` |
| `2` | `u10` | `10 m` eastward wind | `m/s` | `[-45.0, 45.0]` |
| `3` | `v10` | `10 m` northward wind | `m/s` | `[-45.0, 45.0]` |
| `4` | `msl` | Mean sea-level pressure | `Pa` | `[92000.0, 106000.0]` |
| `5` | `tcwv` | Total column water vapor | `kg/m²` | `[0.15, 120.0]` |

---

## Repository Architecture & Auditor Index

```text
Monsoon/
├── serve.py                        # Offline FastAPI inference server (GET/POST /health, POST /simulate, 4 CPU threads)
├── inference/
│   ├── quad_blend.py               # Served V1+V3 QuadBlend loader & simulator (0.5*V1-AR + 0.5*V3-AR + V3-Direct)
│   ├── predictor.py                # Single-model & shock simulator utilities
│   ├── fusion_predictor.py         # V1 coarse/fine fusion inference wrapper
│   └── benchmark_cpu.py            # Local / HTTP latency & RAM benchmark CLI
├── model/
│   ├── grid.py                     # 32×36 India grid constants, 365.25-day step, physical clamp bounds
│   ├── climatology.py              # 6-harmonic seasonal basis (13 features) & pixel anomaly norm
│   ├── physics_features.py         # 4-ch (V1) & 8-ch (V3) finite-difference advection/MFC/vorticity features
│   ├── film_unet.py                # IndiaFiLMUNet (V1 AR: 45 ch, 3-level ConvNeXt U-Net, 975,422 params)
│   ├── film_unet_v3.py             # IndiaFiLMUNetV3 (V3 AR: 49 ch, Z_init + lead-gated 72-tok MHSA, 1,327,368 params)
│   ├── direct_regime_net.py        # DirectRegimeNet & DirectRegimeNetV3 (10-day 60-ch 1-shot U-Nets)
│   └── fusion_v3.py                # AvgPool 4×4 scale-separated mixer & hard physical guardrails
├── weights/
│   ├── india_film_unet_seed42.pt   # V1-AR checkpoint (4.21 MiB)
│   ├── ar_v3_fold0.pt              # V3-AR fold-0 checkpoint (16.68 MiB)
│   ├── direct_v3_fold0.pt          # V3-Direct fold-0 checkpoint (13.96 MiB)
│   ├── direct_regime_fold0.pt      # V1-Direct checkpoint (14.73 MiB, weight=0 in QuadBlend)
│   └── fusion_quad_blend.json      # Served QuadBlend beta/alpha/gamma table
├── training/
│   ├── evaluate.py                 # 719-window holdout, 5-regime, CSI & official shock evaluator
│   ├── train.py / train_v3.py      # V1 & V3 training loops, EMA, curriculum rollouts
│   ├── fit_quad_blend.py           # Zero-training beta/alpha/gamma validation optimizer
│   └── modal_train_v3.py           # Detached Modal GPU training entry point
├── dashboard/                      # React 19 + TypeScript + MapLibre GL 5.24 3D Digital Twin
│   └── src/engine/gridCascadePhysics.ts  # "Monsoon Scissors" coupled hydro/wind/agri/cooling engine
├── monsoon_r1/                     # Track-1/2 official contract, schema_validator & repo_scan toolkit
├── tests/                          # Unit tests for V1, V2, V3, ensemble & DirectRegimeNet
├── docs/                           # Contracts, reports, SVG logo & 1000 DPI TikZ architecture diagram
└── screenshots/                    # Verified live Digital Twin UI captures
```

### Key Documentation & Sandbox Guarantees

- **Zero Data Leakage / Offline Purity:** `serve.py` imports only `inference.quad_blend` and `model/*`. It never imports `training/*`, never touches `data/`, executes zero network requests, and writes nothing inside the repository at runtime.
- **Specifications & Reports:**
  - [`docs/R1_CONTRACT.md`](docs/R1_CONTRACT.md) — Canonical Round-1/2 HTTP & grid contract.
  - [`docs/VALIDATION_AND_SHOCK_REPORT.md`](docs/VALIDATION_AND_SHOCK_REPORT.md) — Complete `719`-window metrics, ablations, shock checks, and CPU timings.
  - [`docs/TWO_PAGE_BRIEF_READY.md`](docs/TWO_PAGE_BRIEF_READY.md) — Two-page hackathon brief summary and honest failure-mode audit.
  - [`docs/MASTER_BLUEPRINT.md`](docs/MASTER_BLUEPRINT.md) · [`docs/EXPERIMENT_AND_TRAINING_LOG.md`](docs/EXPERIMENT_AND_TRAINING_LOG.md) · [`docs/FRONTEND_AND_IMPACT_HANDOFF.md`](docs/FRONTEND_AND_IMPACT_HANDOFF.md) · [`Track2.md`](Track2.md)
