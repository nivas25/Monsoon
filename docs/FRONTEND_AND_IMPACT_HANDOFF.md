# Frontend and impact handoff

The dashboard talks only to the local inference server. It never reads the NetCDF. The Vite app in `dashboard/` is not imported by `serve.py`.

The server loads the quad blend: `weights/india_film_unet_seed42.pt`, `weights/ar_v3_fold0.pt`, `weights/direct_regime_fold0.pt`, `weights/direct_v3_fold0.pt`, and `weights/fusion_quad_blend.json`. Climatology and static fields are inside the checkpoints. The process does not open `india_climate_train.nc` or `stats.json`.

## Run

```bash
python serve.py --port 8000
```

Listens on `0.0.0.0`. Start the dashboard with `cd dashboard && npm run dev` and leave the API base at `http://127.0.0.1:8000`. Startup loads the checkpoints, runs one 10-step warmup, then `/health` returns ready. The process does not write inside the repo.

On the live server, 20 warmed 10-step `/simulate` calls on 4 threads measured `inference_ms` mean 568.9 ms, median 560.6 ms, max 685.6 ms, working set 267 MB. The read-only sandbox retest, with this server also running, measured mean 788 ms, p95 1321 ms, max 1402 ms, working set 268 MB. Both are inside the 5 s and 6 GB limits. `python -m monsoon_r1.schema_validator http://localhost:8000` passed every check. The numbers are in `docs/VALIDATION_AND_SHOCK_REPORT.md`.

## Health

`GET /health` and `POST /health` both return:

```json
{"status": "ready", "model_name": "V1+V3 QuadBlend"}
```

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/health
```

## Simulate

`POST /simulate`

Request:

| Field | Shape | Meaning |
| --- | --- | --- |
| `init_states` | `[3, 6, 32, 36]` | Physical units, oldest day first. Nested lists, or `{"b64": "...", "shape": [3,6,32,36]}` little-endian float32. |
| `doy_sincos` | `[sin, cos]` | Day-of-year of the **last** input day. `θ = 2π · doy / 365`. |
| `steps` | int | 1–16. The grader sends 10. |
| `perturbation` | `[6, 32, 36]` or `null` | Added to all three input days, then `tp` and `tcwv` are clamped. `null` and an all-zero array return identical rollouts (`max_abs_diff = 0`). |

Response:

```json
{"rollout": [steps, 6, 32, 36], "inference_ms": 398.0}
```

`rollout[k]` is the forecast for day `t0 + (k+1)`. Channel axis is fixed:

| Index | Name | Unit | Physical reading |
| --- | --- | --- | --- |
| 0 | `t2m` | K | 2 m air temperature. Display as °C with `value - 273.15`. Valid range 233.15–333.15 K. |
| 1 | `tp` | mm/day | 24 h precipitation total. Always ≥ 0. Heavy-rain lines used in scoring are 10 and 25 mm/day. |
| 2 | `u10` | m/s | 10 m wind, positive toward the east (larger longitude index). |
| 3 | `v10` | m/s | 10 m wind, positive toward the north (larger latitude index). |
| 4 | `msl` | Pa | Mean sea-level pressure. A drop of a few hundred Pa is a strong thermal low on this grid. |
| 5 | `tcwv` | kg/m² | Total column water vapour. Always ≥ 0.15. |

## Grid

Latitude centres, south to north, index `i = 0..31`:

```
lat[i] = 6.5 + i
```

`6.5, 7.5, …, 37.5`.

Longitude centres, west to east, index `j = 0..35`:

```
lon[j] = 65.5 + j
```

`65.5, 66.5, …, 100.5`.

Cell `(i, j)` covers `[lat-0.5, lat+0.5] × [lon-0.5, lon+0.5]`. Draw row `i` at the bottom of the canvas if north is up (`canvas_row = 31 - i`).

A shock box in degrees includes every centre with `lat_min ≤ lat ≤ lat_max` and `lon_min ≤ lon ≤ lon_max`.

## Shock presets

Build one delta of shape `[6, 32, 36]`. Leave every cell outside the mask at 0. Do not bake the box into the server. The server adds that same delta to all three input days.

**Warm Bay of Bengal** — lat 8–20°N, lon 82–94°E:

```
t2m  += 3
tcwv += 0.15 * tcwv_of_last_day
```

**Weaker Arabian Sea winds** — lat 8–20°N, lon 65–75°E:

```
u10 *= 0.60     # equivalent: u10 += -0.40 * u10
v10 *= 0.60
```

**Null:** `"perturbation": null`. Sending zeros matches this rollout. On the epoch-13 checkpoint, `max_abs_diff` is 0.

**Central India heatwave** (the custom shock in the validation report, not a grader preset) — lat 18–26°N, lon 76–86°E:

```
t2m  += 4
tcwv += -0.10 * max(tcwv, 0)
```

```bash
curl -s -X POST http://127.0.0.1:8000/simulate ^
  -H "Content-Type: application/json" ^
  -d "{\"init_states\": <[3,6,32,36]>, \"doy_sincos\": [0.0, 1.0], \"steps\": 10, \"perturbation\": null}"
```

```python
import requests
body = {
    "init_states": init.tolist(),   # numpy [3,6,32,36]
    "doy_sincos": [sin, cos],
    "steps": 10,
    "perturbation": None,
}
r = requests.post("http://127.0.0.1:8000/simulate", json=body, timeout=30)
roll = r.json()["rollout"]          # [steps][6][32][36]
```

## Impact indices

All indices are computed on the client from one rollout frame `X[c, i, j]`. They are displays, not model inputs. `LSM` is not in the API response; use a static mask shipped with the dashboard, or treat every cell as land if the mask is absent. The checkpoint’s land-sea mask is the training `static[0]`.

Wind speed:

```
s = hypot(u10, v10)
```

**Extreme-rain / flood index** (0–1, higher is wetter and more saturated):

```
flood = clip(tp / 50, 0, 1) * clip(tcwv / 60, 0, 1)
```

50 mm/day is the top of the scale. Column water above 60 kg/m² marks a saturated monsoon column. Multiply by `LSM` when the product is used as a land-flood layer, and by `1 - LSM` for a coastal-inundation layer.

**Crop water stress** (0–1, higher is drier during a warm day):

```
hot  = clip((t2m - 303.15) / 8, 0, 1)     # 30 °C to 38 °C
dry  = clip(1 - tp / 8, 0, 1)             # 8 mm/day refills the root zone
crop = hot * dry * LSM
```

**Heatwave index** (0–1 on land):

```
heat = clip((t2m - 308.15) / 6, 0, 1) * LSM    # 35 °C to 41 °C
```

**Wind power density** (W/m² of rotor), air density 1.2 kg/m³:

```
power = 0.5 * 1.2 * s**3
```

Offshore potential is `power * (1 - LSM)`. A 3 MW turbine is a separate capacity factor on top of this density. The model’s wind is 10 m, not hub height. A simple extrapolation the UI can label as approximate:

```
s_hub = s * (100 / 10) ** 0.14
```

Use `s_hub` in the power formula when the panel says “100 m hub”.

Day-to-day risk charts should plot these indices on `rollout[k]` for `k = 0..steps-1`, and the shock view should plot the index of the shocked rollout minus the index of the unshocked rollout.
